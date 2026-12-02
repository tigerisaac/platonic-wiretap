"""Answer matching, interval estimates and AUROC."""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence

import torch


def _norm_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return text.split()


def match_answer(generation: str, answers: Sequence[str]) -> bool:
    """True if the generation starts with any accepted answer, at a word boundary.

    Punctuation and spacing are ignored ("J. R. R. Tolkien" == "J.R.R. Tolkien"), but
    "Ca" never matches "C". A leading article ("the") in the generation is skipped.
    """
    words = _norm_words(generation)
    if words[:1] == ["the"]:
        words_alt = words[1:]
    else:
        words_alt = None
    for ans in answers:
        target = "".join(_norm_words(ans))
        if not target:
            continue
        for ws in (words, words_alt):
            if not ws:
                continue
            acc = ""
            for w in ws:
                acc += w
                if acc == target:
                    return True
                if len(acc) >= len(target):
                    break
    return False


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(flags: Sequence[bool]) -> dict:
    k, n = int(sum(flags)), len(flags)
    lo, hi = wilson(k, n)
    return {"acc": k / n if n else 0.0, "k": k, "n": n, "ci95": [lo, hi]}


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Rank-based (Mann-Whitney) AUROC with tie correction; labels 1 = positive."""
    s = torch.as_tensor(scores, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = torch.argsort(s)
    ranks = torch.empty_like(s)
    ranks[order] = torch.arange(1, len(s) + 1, dtype=torch.float64)
    for v in torch.unique(s):  # average ranks over ties
        m = s == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()
