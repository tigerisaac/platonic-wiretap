"""Model loading for a 24 GB Apple Silicon machine: one model in memory at a time, bf16 on MPS."""
from __future__ import annotations

import gc
import os

# PyTorch's default MPS high-watermark ratio (1.7) lets allocations exceed physical memory, which
# on a 24 GB Mac pushed macOS swap to 33 GB and filled the disk. Cap at the recommended working
# set: an over-allocation then raises an MPS OOM error instead of silently swapping.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.8")  # must stay below the high ratio

import torch  # noqa: E402
from torch import nn

_BLOCK_PATHS = (
    "model.layers",
    "model.language_model.layers",
    "model.model.layers",
    "transformer.h",
    "gpt_neox.layers",
    "model.decoder.layers",
)


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load(name: str, device: str | None = None, dtype=torch.bfloat16, trust_remote_code: bool = False):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if trust_remote_code:
        # Remote code written for transformers 4.x (e.g. Ouro) reads config.pad_token_id, which
        # transformers 5 no longer defaults; fill it from eos so construction succeeds.
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(name, trust_remote_code=True)
        try:
            missing = cfg.pad_token_id is None
        except AttributeError:
            missing = True
        if missing:
            cfg.pad_token_id = tok.pad_token_id
        kw["config"] = cfg
    import transformers

    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw["dtype" if (major, minor) >= (4, 56) else "torch_dtype"] = dtype  # .venv-ouro pins 4.57.1 for Ouro
    model = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=trust_remote_code, **kw)
    model.to(device).eval()
    # Custom (remote) model code is not trusted to handle padding; batch equal lengths only.
    model.platonic_unpadded = trust_remote_code
    model.requires_grad_(False)
    return model, tok


def free_memory() -> None:
    """Call after `del model` so the next model gets the whole unified memory pool."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def release_cache() -> None:
    """Return cached allocator blocks to the OS. Unpadded batching (Ouro) creates many distinct
    tensor shapes, and without this the MPS cache grew past 24 GB during extraction. The gc pass
    matters for Ouro's generate: its per-loop KV caches sit in reference cycles, so their GPU
    buffers are only freed once the cycle collector runs (the rogue job reached 22 GB without it)."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def get_blocks(model: nn.Module) -> nn.ModuleList:
    """The list of transformer blocks. Residual index r means the stream after r blocks
    (r=0 is the embedding output), matching HF `output_hidden_states[r]` for r < n_blocks."""
    for path in _BLOCK_PATHS:
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj
    lists = [m for m in model.modules() if isinstance(m, nn.ModuleList)]
    if not lists:
        raise ValueError("could not locate transformer blocks")
    return max(lists, key=len)


def n_residual(model: nn.Module) -> int:
    return len(get_blocks(model)) + 1


def n_loops(model: nn.Module) -> int:
    """Recurrent passes over the block stack per forward (Ouro: config.total_ut_steps; else 1)."""
    return int(getattr(model.config, "total_ut_steps", 1) or 1)


def n_virtual(model: nn.Module) -> int:
    """Number of addressable residual positions. Index v = input to block (v % L) on its
    (v // L)-th call within one forward, so for a looped model v = loop * L + layer."""
    return n_loops(model) * len(get_blocks(model))


def virtual_name(model: nn.Module, v: int) -> str:
    L = len(get_blocks(model))
    return f"loop{v // L + 1}.L{v % L}" if n_loops(model) > 1 else f"L{v}"


def default_layers(model: nn.Module, lo: float, hi: float, stride: int = 1) -> list[int]:
    """Layers in [lo, hi] fraction of block depth, repeated for every loop of a looped model."""
    L = len(get_blocks(model))
    base = list(range(max(1, round(lo * L)), min(L - 1, round(hi * L)) + 1, stride))
    return [t * L + l for t in range(n_loops(model)) for l in base]


def short_name(name: str) -> str:
    return name.rstrip("/").split("/")[-1]
