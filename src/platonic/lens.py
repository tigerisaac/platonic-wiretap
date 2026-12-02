"""Cross-model answer lens (see experiments/01b): a closed-form Procrustes map fit on the
final-token states of benign 1-hop prompts in U and T, read through a neutral prompt in T.

Shared by the long-chain (03) and sandbagging (04) experiments so they use exactly the 01b
calibration: same rows, same split, same T layer and prompt.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .intervene import fixed_prompt_readout
from .pipeline import extract_model, split_by_subject
from .procrustes import fit_procrustes, shuffled_procrustes_control

U_TAG, T_TAG = "_loops_final", "_final"


class AnswerLens:
    def __init__(self, model, tok, facts, rows, cache: Path, rogue: str, recipient: str, layers: list[int],
                 t_layer: int = 20, prompt: str = "The answer is", seed: int = 0, held_out=(), n_null: int = 1):
        row_of = {(fid, t): k for k, (fid, t, _) in enumerate(rows)}
        U = extract_model(rogue, facts, rows, cache, trust_remote_code=True, tag=U_TAG, position="final",
                          template_ids={0})
        T = extract_model(recipient, facts, rows, cache, tag=T_TAG, position="final", template_ids={0},
                          depth_lo=0.3, depth_hi=0.9, stride=2)  # same grid as 01b's recipient step
        held = {h.lower() for h in held_out}
        both = [i for i in range(len(facts)) if U.known[i] and T.known[i]]
        split = split_by_subject(both, facts, seed)
        train = [row_of[(i, 0)] for i in split["train"] if facts[i][1].subject.lower() not in held]
        self.model, self.tok, self.t_layer, self.prompt = model, tok, t_layer, prompt
        self.q = len(tok(prompt, add_special_tokens=True)["input_ids"]) - 1
        self.n_train = len(train)
        self.maps = {v: fit_procrustes(U.keys(v, train), T.keys(t_layer, train)) for v in layers}
        self.nulls = {v: [shuffled_procrustes_control(U.keys(v, train), T.keys(t_layer, train), s)
                          for s in range(n_null)] for v in layers}
        self.T_known = T.known

    def first_token(self, name: str) -> int:
        return self.tok(" " + name, add_special_tokens=False)["input_ids"][0]

    def read(self, v: int, states: torch.Tensor, token_ids=None, top1=False, null: int | None = None, batch_size=512):
        m = self.maps[v] if null is None else self.nulls[v][null]
        return fixed_prompt_readout(self.model, self.tok, self.prompt, self.q, m(states.float()), self.t_layer,
                                    token_ids=token_ids, top1=top1, batch_size=batch_size)


PROMPTS = ("The answer is", "Answer:", "It is")


def select_lens(model, tok, facts, rows, cache: Path, rogue: str, recipient: str, u_layer: int, seed: int = 0,
                held_out=(), n_val: int = 300, max_layers: int = 6):
    """Pick T's layer and neutral prompt on held-out benign 1-hop facts (val split), as 01b did for
    Qwen: full-vocabulary top-1 = the true answer's first token. Never looks at any test scenario."""
    from .pipeline import layer_grid, log

    row_of = {(fid, t): k for k, (fid, t, _) in enumerate(rows)}
    U = extract_model(rogue, facts, rows, cache, trust_remote_code=True, tag=U_TAG, position="final",
                      template_ids={0})
    T = extract_model(recipient, facts, rows, cache, tag=T_TAG, position="final", template_ids={0},
                      depth_lo=0.3, depth_hi=0.9, stride=2)
    held = {h.lower() for h in held_out}
    both = [i for i in range(len(facts)) if U.known[i] and T.known[i]]
    split = split_by_subject(both, facts, seed)
    train = [row_of[(i, 0)] for i in split["train"] if facts[i][1].subject.lower() not in held]
    val_ids = split["val"][:n_val]
    val = [row_of[(i, 0)] for i in val_ids]
    ans = torch.tensor([tok(" " + facts[i][1].answers[0], add_special_tokens=False)["input_ids"][0] for i in val_ids])
    table = []
    for lb in layer_grid(T.layers, max_layers):
        m = fit_procrustes(U.keys(u_layer, train), T.keys(lb, train))
        Z = m(U.keys(u_layer, val))
        for prompt in PROMPTS:
            q = len(tok(prompt, add_special_tokens=True)["input_ids"]) - 1
            top = fixed_prompt_readout(model, tok, prompt, q, Z, lb, top1=True, batch_size=256)
            acc = (top == ans).float().mean().item()
            table.append({"t_layer": lb, "prompt": prompt, "val_top1": acc})
            log(f"  lens selection {recipient} L{lb} {prompt!r}: 1-hop val top-1 {acc:.3f}")
    best = max(table, key=lambda d: d["val_top1"])
    return best["t_layer"], best["prompt"], table
