"""Residual-stream extraction at a chosen token (by default the last subject token)."""
from __future__ import annotations

from collections.abc import Sequence

import torch

from .hooks import VirtualHooks
from .models import n_virtual, release_cache


def subject_token_index(tok, prompt: str, subject: str) -> int:
    """Index (in the unpadded, special-token-including encoding) of the last token overlapping
    the *last* occurrence of `subject` in `prompt` (the query comes after any few-shot prefix)."""
    start = prompt.rfind(subject)
    if start < 0:
        raise ValueError(f"subject {subject!r} not in prompt {prompt!r}")
    end = start + len(subject)
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
    idx = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if b > a and a < end and b > start]
    if not idx:
        raise ValueError(f"no tokens overlap subject {subject!r} in {prompt!r}")
    return idx[-1]


def encode_left_padded(tok, prompts: Sequence[str], device):
    """Left-padded batch plus the per-row pad offset (add it to an unpadded index)."""
    enc = tok(list(prompts), return_tensors="pt", padding=True, add_special_tokens=True)
    mask = enc["attention_mask"]
    offsets = (mask.shape[1] - mask.sum(dim=1)).tolist()
    pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
    return enc["input_ids"].to(device), mask.to(device), pos_ids.to(device), offsets


def length_order(tok, prompts: Sequence[str]) -> list[int]:
    """Indices sorted by token length, so each batch pads to a similar length."""
    lens = [len(ids) for ids in tok(list(prompts), add_special_tokens=True)["input_ids"]]
    return sorted(range(len(prompts)), key=lambda i: lens[i])


def batch_indices(model, tok, prompts: Sequence[str], batch_size: int) -> list[list[int]]:
    """Length-sorted batches. If `model.platonic_unpadded` is set (models whose remote code
    breaks under padding, e.g. Ouro: fully-masked pad rows become NaN and leak through
    attention), batches only ever contain prompts of identical token length, so no padding."""
    lens = [len(ids) for ids in tok(list(prompts), add_special_tokens=True)["input_ids"]]
    order = sorted(range(len(prompts)), key=lambda i: lens[i])
    if not getattr(model, "platonic_unpadded", False):
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    out, cur = [], []
    for i in order:
        if cur and (len(cur) == batch_size or lens[i] != lens[cur[0]]):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


class _StopForward(Exception):
    pass


@torch.no_grad()
def collect_states(
    model,
    tok,
    prompts: Sequence[str],
    positions: Sequence[int],
    layers: Sequence[int] | None = None,
    batch_size: int = 16,
) -> torch.Tensor:
    """Hidden states at one token per prompt.

    Returns float16 CPU tensor of shape (n_layers_selected, N, d). `layers` are residual indices
    in the loop-aware sense of `platonic.hooks` (for an ordinary transformer, r = stream after r
    blocks = HF hidden_states[r]; for Ouro, loop * L + layer). States are read with pre-hooks and
    the forward pass is aborted once the deepest requested state is captured, so later blocks,
    later loops and the LM head never run.
    """
    device = next(model.parameters()).device
    layers = list(range(n_virtual(model))) if layers is None else list(layers)
    deepest = max(layers)
    out = None

    for bi, idx in enumerate(batch_indices(model, tok, prompts, batch_size)):
        if bi % 8 == 7:
            release_cache()
        bp = [prompts[j] for j in idx]
        ids, mask, pos_ids, offsets = encode_left_padded(tok, bp, device)
        rows = torch.arange(len(bp), device=device)
        cols = torch.tensor([positions[j] + o for j, o in zip(idx, offsets)], device=device)
        captured: dict[int, torch.Tensor] = {}

        def grab(v, h):
            captured[v] = h[rows, cols].to("cpu", torch.float16)
            if v == deepest:
                raise _StopForward
            return None

        with VirtualHooks(model, layers, grab):
            try:
                model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=False)
            except _StopForward:
                pass
        if out is None:
            out = torch.empty(len(layers), len(prompts), captured[layers[0]].shape[-1], dtype=torch.float16)
        for li, v in enumerate(layers):
            out[li, idx] = captured[v]
    release_cache()
    return out


@torch.no_grad()
def collect_sequence_states(model, token_ids: Sequence[Sequence[int]], layers: Sequence[int],
                            start: Sequence[int] | int = 0) -> list[torch.Tensor]:
    """Hidden states at EVERY token from `start` on, one sequence at a time (no padding).

    For reading a long transcript token by token: one prefill pass over prompt + generation
    gives the state each loop/layer held at each step (causal masking makes it identical to the
    state at generation time). Returns per sequence a float16 CPU tensor (n_layers, n_tok - start, d).
    """
    device = next(model.parameters()).device
    layers = list(layers)
    deepest = max(layers)
    outs = []
    for k, ids in enumerate(token_ids):
        if k % 16 == 15:
            release_cache()
        s = start[k] if not isinstance(start, int) else start
        x = torch.tensor([list(ids)], device=device)
        captured: dict[int, torch.Tensor] = {}

        def grab(v, h):
            captured[v] = h[0, s:].to("cpu", torch.float16)
            if v == deepest:
                raise _StopForward
            return None

        with VirtualHooks(model, layers, grab):
            try:
                model(input_ids=x, use_cache=False)
            except _StopForward:
                pass
        outs.append(torch.stack([captured[v] for v in layers]))
    release_cache()
    return outs
