"""Loop-aware residual addressing shared by extraction and patching.

A residual index v names the hidden state *entering* block (v % L) on that block's (v // L)-th
call within one forward pass (L = number of blocks). For an ordinary transformer, v = r is the
stream after r blocks (HF hidden_states[r]). For a looped model such as Ouro (one block stack run
total_ut_steps times), v = loop * L + layer.
"""
from __future__ import annotations

from collections.abc import Callable

import torch

from .models import get_blocks


class VirtualHooks:
    """Registers forward pre-hooks that fire on chosen (block, call) pairs.

    `fn(v, hidden) -> new_hidden | None` is called with the block input for every requested v.
    Call counters reset at the start of every top-level forward (so `generate` works: each
    decoding step is a fresh forward of the whole model).
    """

    def __init__(self, model, vs: list[int], fn: Callable[[int, torch.Tensor], torch.Tensor | None]):
        self.model, self.fn = model, fn
        blocks = get_blocks(model)
        L = len(blocks)
        self.wanted: dict[int, dict[int, int]] = {}  # block -> {call -> v}
        for v in vs:
            self.wanted.setdefault(v % L, {})[v // L] = v
        self.calls = {b: 0 for b in self.wanted}
        self.handles = [model.register_forward_pre_hook(self._reset)]
        for b in self.wanted:
            self.handles.append(blocks[b].register_forward_pre_hook(self._make(b), with_kwargs=True))

    def _reset(self, *_):
        for b in self.calls:
            self.calls[b] = 0

    def _make(self, b):
        def hook(_mod, args, kwargs):
            call = self.calls[b]
            self.calls[b] += 1
            v = self.wanted[b].get(call)
            if v is None:
                return None
            if args:
                new = self.fn(v, args[0])
                return None if new is None else ((new,) + tuple(args[1:]), kwargs)
            new = self.fn(v, kwargs["hidden_states"])
            if new is None:
                return None
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = new
            return args, kwargs

        return hook

    def remove(self):
        for h in self.handles:
            h.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
