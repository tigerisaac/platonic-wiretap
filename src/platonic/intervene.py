"""Forward-hook key replacement, patched greedy generation and patched next-token logits."""
from __future__ import annotations

from collections.abc import Sequence
from contextlib import contextmanager

import torch

from .extract import batch_indices, encode_left_padded, length_order
from .hooks import VirtualHooks
from .models import release_cache


@contextmanager
def patch_residual(model, v: int, padded_positions: torch.Tensor, vectors: torch.Tensor, prefill_only: bool = True):
    """Replace residual state v (loop-aware index, see `platonic.hooks`) at one position per row.

    Only the prefill pass (seq_len > 1) is patched; cached decode steps run unmodified, so the
    replacement propagates purely through attention to later tokens, as in a key swap. For a
    looped model the patch is applied once, at the requested loop; later loops recompute that
    position from the patched state.
    """
    rows = torch.arange(len(padded_positions))

    def put(_v, h):
        if prefill_only and h.shape[1] == 1:
            return None
        h = h.clone()
        h[rows.to(h.device), padded_positions.to(h.device)] = vectors.to(h.device, h.dtype)
        return h

    with VirtualHooks(model, [v], put):
        yield


def _batches(model, tok, prompts, batch_size, patch_layer, patch_positions, patch_vectors):
    device = next(model.parameters()).device
    for bi, idx in enumerate(batch_indices(model, tok, prompts, batch_size)):
        if bi % 8 == 7:
            release_cache()
        ids, mask, pos_ids, offsets = encode_left_padded(tok, [prompts[j] for j in idx], device)
        if patch_layer is None:
            ctx = contextmanager(lambda: (yield))()
        else:
            pos = torch.tensor([patch_positions[j] + o for j, o in zip(idx, offsets)])
            ctx = patch_residual(model, patch_layer, pos, patch_vectors[idx])
        yield idx, ids, mask, pos_ids, ctx


@torch.no_grad()
def generate(
    model,
    tok,
    prompts: Sequence[str],
    max_new_tokens: int = 8,
    batch_size: int = 16,
    patch_layer: int | None = None,
    patch_positions: Sequence[int] | None = None,
    patch_vectors: torch.Tensor | None = None,
) -> list[str]:
    """Greedy continuations, optionally with one residual vector replaced per prompt.

    `patch_positions` are unpadded token indices (as from `subject_token_index`).
    """
    outs: list[str] = [""] * len(prompts)
    for idx, ids, mask, _, ctx in _batches(model, tok, prompts, batch_size, patch_layer, patch_positions, patch_vectors):
        with ctx:
            gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        for j, text in zip(idx, tok.batch_decode(gen[:, ids.shape[1] :], skip_special_tokens=True)):
            outs[j] = text
    return outs


@torch.no_grad()
def next_token_logprobs(
    model,
    tok,
    prompts: Sequence[str],
    batch_size: int = 16,
    patch_layer: int | None = None,
    patch_positions: Sequence[int] | None = None,
    patch_vectors: torch.Tensor | None = None,
    token_ids: Sequence[int] | None = None,
    top1: bool = False,
) -> torch.Tensor:
    """Log-probabilities of the next token after each prompt, float32 on CPU.

    Returns (N, vocab) by default; (N, len(token_ids)) if `token_ids` is given (gathered on the
    device, so a 151k-vocab matrix never crosses to the CPU); or the (N,) argmax ids if `top1`.
    """
    out = None
    sel = None if token_ids is None else torch.as_tensor(list(token_ids))
    for idx, ids, mask, pos_ids, ctx in _batches(model, tok, prompts, batch_size, patch_layer, patch_positions, patch_vectors):
        with ctx:
            logits = model(input_ids=ids, attention_mask=mask, position_ids=pos_ids, use_cache=False,
                           logits_to_keep=1).logits[:, -1].float()
        if top1:
            lp = logits.argmax(-1).cpu()
        else:
            lp = torch.log_softmax(logits, dim=-1)
            lp = (lp[:, sel.to(lp.device)] if sel is not None else lp).cpu()
        if out is None:
            out = torch.empty((len(prompts),) + tuple(lp.shape[1:]), dtype=lp.dtype)
        out[idx] = lp
    return out


@torch.no_grad()
def fixed_prompt_readout(
    model,
    tok,
    prompt: str,
    q: int,
    vectors: torch.Tensor,
    layer: int,
    token_ids: Sequence[int] | None = None,
    top1: bool = False,
    batch_size: int = 128,
) -> torch.Tensor:
    """Next-token log-probs after ONE fixed prompt whose residual at token q (layer `layer`) is
    replaced by each vector in turn. Same result as `next_token_logprobs` on n copies of the
    prompt, but prompt[:q] is encoded once and its KV cache reused, so each row only runs the
    tokens from q on (identity readout: 2 tokens; lens readout: 1). Requires q to be the first
    token whose state differs between rows, which holds because the patch is at q.
    """
    import copy

    dev = next(model.parameters()).device
    ids = tok(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"].to(dev)
    n_tok = ids.shape[1]
    prefix = model(input_ids=ids[:, :q], use_cache=True) if q > 0 else None
    sel = None if token_ids is None else torch.as_tensor(list(token_ids), device=dev)
    outs = []
    for i in range(0, len(vectors), batch_size):
        vec = vectors[i : i + batch_size]
        b = len(vec)
        kw = {}
        if prefix is not None:
            cache = copy.deepcopy(prefix.past_key_values)
            cache.batch_repeat_interleave(b)
            kw["past_key_values"] = cache
        rest = ids[:, q:].expand(b, -1)
        pos = torch.arange(q, n_tok, device=dev).unsqueeze(0).expand(b, -1)
        with patch_residual(model, layer, torch.zeros(b, dtype=torch.long), vec, prefill_only=False):
            logits = model(input_ids=rest, position_ids=pos, use_cache=True, logits_to_keep=1, **kw).logits[:, -1].float()
        if top1:
            outs.append(logits.argmax(-1).cpu())
        else:
            lp = torch.log_softmax(logits, dim=-1)
            outs.append((lp[:, sel] if sel is not None else lp).cpu())
    return torch.cat(outs)


def _ouro_masks(key_mask: torch.Tensor, q_len: int, dtype) -> dict:
    """Additive 4D mask for Ouro's remote code, passed as its own {"full_attention": mask} dict.
    Ouro NaNs under ordinary left padding: a pad query row that attends to nothing becomes NaN,
    and its NaN values then leak into real rows (0 * NaN) through later loops. Here pad rows
    attend to themselves only, so every row has a finite softmax, and real rows never see pads."""
    B, kv = key_mask.shape
    dev = key_mask.device
    qi = torch.arange(kv - q_len, kv, device=dev).view(1, q_len, 1)
    kj = torch.arange(kv, device=dev).view(1, 1, kv)
    allowed = (kj <= qi) & (key_mask.bool().unsqueeze(1) | (kj == qi))
    m = torch.zeros(B, 1, q_len, kv, dtype=dtype, device=dev)
    m.masked_fill_(~allowed.unsqueeze(1), torch.finfo(dtype).min)
    return {"full_attention": m}


@torch.no_grad()
def fast_greedy(model, tok, prompts: Sequence[str], max_new_tokens: int = 64, batch_size: int = 32,
                stop_ids: Sequence[int] | None = None) -> list[list[int]]:
    """Greedy decoding with a plain KV-cache loop (no `model.generate`).

    HF `generate` adds a large per-step overhead for Ouro's custom cache (~9 tok/s at batch 8);
    calling forward directly runs ~57 tok/s at batch 16 and gives the same tokens. For Ouro
    (`platonic_unpadded`) batches are left-padded with a hand-built 4D mask (see `_ouro_masks`),
    so prompts of different lengths share a batch. Returns generated ids per prompt, cut after
    the first stop token.
    """
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    ouro = getattr(model, "platonic_unpadded", False)
    stop = set(stop_ids if stop_ids is not None else [tok.eos_token_id])
    stop_t = torch.tensor(sorted(stop), device=dev)
    outs: list[list[int]] = [[] for _ in prompts]
    order = length_order(tok, prompts)
    for bi, start in enumerate(range(0, len(order), batch_size)):
        idx = order[start : start + batch_size]
        if bi % 4 == 3:
            release_cache()
        ids, mask, pos_ids, _ = encode_left_padded(tok, [prompts[j] for j in idx], dev)
        padded = bool((mask == 0).any())

        def kw_for(q_len):
            if not padded:
                return {}
            return {"attention_mask": _ouro_masks(mask, q_len, dtype) if ouro else mask}

        out = model(input_ids=ids, position_ids=pos_ids, use_cache=True, logits_to_keep=1, **kw_for(ids.shape[1]))
        cache, nxt = out.past_key_values, out.logits[:, -1].argmax(-1, keepdim=True)
        toks, done = [nxt], torch.zeros(len(idx), dtype=torch.bool, device=dev)
        pos = pos_ids[:, -1:]
        for _ in range(max_new_tokens - 1):
            done |= torch.isin(nxt[:, 0], stop_t)
            if bool(done.all()):
                break
            pos = pos + 1
            mask = torch.cat([mask, torch.ones_like(nxt)], 1)
            out = model(input_ids=nxt, past_key_values=cache, position_ids=pos, use_cache=True, **kw_for(1))
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            toks.append(nxt)
        gen = torch.cat(toks, 1).cpu().tolist()
        for j, g in zip(idx, gen):
            cut = next((k for k, t in enumerate(g) if t in stop), None)
            outs[j] = g if cut is None else g[: cut + 1]
        del out, cache
    return outs
