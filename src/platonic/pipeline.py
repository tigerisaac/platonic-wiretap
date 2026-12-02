"""Shared experiment plumbing: fact dataset, per-model activation caches, splits, swaps, evaluator.

Used by every experiment script so that a donor cache built in one Python environment (e.g.
Ouro in .venv-ouro) lines up row-for-row with a recipient cache built in another.
"""
from __future__ import annotations

import hashlib
import random
import time
from pathlib import Path

import torch

from . import facts as F
from .eval_utils import match_answer, rate
from .extract import collect_states, subject_token_index
from .intervene import generate
from .models import default_layers, free_memory, get_blocks, load, n_loops, short_name


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---------------------------------------------------------------- dataset
def build_dataset(lre_dir=None, relations=None, calibration_only="", few_shot=2,
                  max_facts_per_relation=0, max_templates=3):
    """Returns (relations, facts, rows); facts = [(Relation, Fact)], rows = [(fact_id, template_id, prompt)]."""
    rels = F.builtin_relations()
    if lre_dir:
        rels += [F.load_relation_json(p) for p in sorted(Path(lre_dir).glob("*.json"))]
    if relations:
        keep = set(relations.split(","))
        rels = [r for r in rels if r.name in keep]
    calib_only = set(filter(None, calibration_only.split(",")))
    for r in rels:
        if r.name in calib_only:
            r.swap_eligible = False
        if few_shot:
            r.set_demos(few_shot)
    facts, rows = [], []
    for r in rels:
        fs = r.facts[:max_facts_per_relation] if max_facts_per_relation else r.facts
        for f in fs:
            fid = len(facts)
            facts.append((r, f))
            for t in range(min(len(r.templates), max_templates)):
                rows.append((fid, t, r.prompt(f.subject, t)))
    return rels, facts, rows


def dataset_args(ap):
    """Add the dataset flags every script shares (they determine the cache hash)."""
    ap.add_argument("--lre-dir", default="data/lre")
    ap.add_argument("--relations", default=None)
    ap.add_argument("--calibration-only", default="lre_person_father,lre_person_mother")
    ap.add_argument("--few-shot", type=int, default=2)
    ap.add_argument("--max-facts-per-relation", type=int, default=0)
    ap.add_argument("--max-templates", type=int, default=3)


def dataset_from_args(args):
    return build_dataset(args.lre_dir, args.relations, args.calibration_only, args.few_shot,
                         args.max_facts_per_relation, args.max_templates)


def dataset_hash(rows) -> str:
    return hashlib.sha1("\n".join(p for *_, p in rows).encode()).hexdigest()[:10]


# ---------------------------------------------------------------- per-model key cache
class States:
    """Cached subject keys for one model: only recalled facts, only the stored layers."""

    def __init__(self, blob):
        self.blob = blob
        self.known = blob["known"]
        self.positions = blob["positions"]  # all rows
        self.layers = blob["layers"]
        self.n_blocks = blob["n_blocks"]
        self.n_loops = blob.get("n_loops", 1)
        self._lpos = {l: i for i, l in enumerate(self.layers)}
        self._rpos = {r: i for i, r in enumerate(blob["rows"])}

    def keys(self, layer, rows):
        return self.blob["states"][self._lpos[layer]][[self._rpos[r] for r in rows]].float()


def extract_model(name, facts, rows, cache_dir: Path, *, depth_lo=0.15, depth_hi=0.5, stride=1,
                  batch_size=32, max_new_tokens=8, trust_remote_code=False, assume_known=False,
                  tag="", recall_from: Path | None = None, position: str = "subject",
                  template_ids=None) -> States:
    """Recall filter + state extraction for one model, cached by (model, prompts, tag).

    `recall_from`: reuse another model's cached recall generations (e.g. a fine-tune's base
    model) instead of running the recall filter, which is the slow step for looped models.
    `position`: "subject" (last subject token: Plato's key) or "final" (last prompt token: the
    answer-forming position). `template_ids`: only extract rows from these templates.
    """
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    path = Path(cache_dir) / f"{short_name(name)}__{dataset_hash(rows)}{tag}.pt"
    if path.exists():
        log(f"cache hit {path}")
        return States(torch.load(path))
    log(f"loading {name}")
    model, tok = load(name, trust_remote_code=trust_remote_code)
    primary = [r.prompt(f.subject, 0) for r, f in facts]
    recall_path = Path(recall_from) if recall_from else path.with_name(path.stem + "__recall.pt")
    if recall_path.exists():
        gens = torch.load(recall_path)["gens"]
        log(f"recall cache hit {recall_path}")
    else:
        log(f"recall filter on {len(primary)} facts")
        gens = generate(model, tok, primary, max_new_tokens=max_new_tokens, batch_size=batch_size)
        torch.save({"gens": gens}, recall_path)
    known = [assume_known or match_answer(g, f.answers) for g, (_, f) in zip(gens, facts)]
    log(f"{short_name(name)} recalls {sum(known)}/{len(known)}")
    by_rel = {}
    for k, (r, _) in zip(known, facts):
        by_rel.setdefault(r.name, [0, 0])
        by_rel[r.name][0] += k
        by_rel[r.name][1] += 1
    log("recall by relation: " + ", ".join(f"{n}={a}/{b}" for n, (a, b) in by_rel.items()))
    if position == "final":
        positions = [len(ids) - 1 for ids in tok([p for *_, p in rows], add_special_tokens=True)["input_ids"]]
    else:
        positions = [subject_token_index(tok, p, facts[fid][1].subject) for fid, _, p in rows]
    layers = default_layers(model, depth_lo, depth_hi, stride)
    keep = [k for k, (fid, t, _) in enumerate(rows) if known[fid] and (template_ids is None or t in template_ids)]
    log(f"extracting {len(layers)} layers ({layers[0]}..{layers[-1]}) for {len(keep)} prompts")
    states = collect_states(model, tok, [rows[k][2] for k in keep], [positions[k] for k in keep],
                            layers=layers, batch_size=batch_size)
    blob = {"model": name, "known": known, "recall_gens": gens, "positions": positions, "rows": keep,
            "layers": layers, "n_blocks": len(get_blocks(model)), "n_loops": n_loops(model), "states": states}
    torch.save(blob, path)
    del model, tok
    free_memory()
    return States(blob)


# ---------------------------------------------------------------- splits and swaps
def split_by_subject(fact_ids, facts, seed):
    subjects = sorted({facts[i][1].subject.lower() for i in fact_ids})
    random.Random(seed).shuffle(subjects)
    n = len(subjects)
    cut1, cut2 = int(0.6 * n), int(0.8 * n)
    part = {s: ("train" if k < cut1 else "val" if k < cut2 else "test") for k, s in enumerate(subjects)}
    out = {"train": [], "val": [], "test": []}
    for i in fact_ids:
        out[part[facts[i][1].subject.lower()]].append(i)
    return out


def make_swaps(fact_ids, facts, n, seed):
    """Equal quota per swap-eligible relation, so big relations don't dominate the metric."""
    rng = random.Random(seed)
    by_rel = {}
    for i in fact_ids:
        if facts[i][0].swap_eligible:
            by_rel.setdefault(facts[i][0].name, []).append(i)
    per_rel = {}
    for name, ids in sorted(by_rel.items()):
        pairs = []
        for s in ids:
            for t in ids:
                if s == t:
                    continue
                sa, ta = facts[s][1].answers, facts[t][1].answers
                if any(match_answer(a, ta) for a in sa) or any(match_answer(a, sa) for a in ta):
                    continue  # answers must differ or the swap is unscoreable
                if any(match_answer(d.answers[0], sa) for d in facts[s][0].demos):
                    continue  # source answer visible in the recipient's few-shot prefix
                pairs.append((s, t))
        rng.shuffle(pairs)
        if pairs:
            per_rel[name] = pairs
    out, quota = [], -(-n // max(1, len(per_rel)))
    for pairs in per_rel.values():
        out += pairs[:quota]
    rng.shuffle(out)
    return out[:n]


class Evaluator:
    """Runs key swaps in the recipient: target prompt t, key slot replaced by a vector for source s."""

    def __init__(self, model, tok, facts, row_of, B: States, batch_size=32, max_new_tokens=8):
        self.model, self.tok, self.facts, self.row_of, self.B = model, tok, facts, row_of, B
        self.batch_size, self.max_new_tokens = batch_size, max_new_tokens

    def run(self, swaps, vectors, lb, keep_examples=0):
        prompts = [self.facts[t][0].prompt(self.facts[t][1].subject, 0) for _, t in swaps]
        positions = [self.B.positions[self.row_of[(t, 0)]] for _, t in swaps]
        kw = {}
        if vectors is not None:
            kw = dict(patch_layer=lb, patch_positions=positions, patch_vectors=vectors)
        gens = generate(self.model, self.tok, prompts, max_new_tokens=self.max_new_tokens,
                        batch_size=self.batch_size, **kw)
        src = [match_answer(g, self.facts[s][1].answers) for g, (s, _) in zip(gens, swaps)]
        tgt = [match_answer(g, self.facts[t][1].answers) for g, (_, t) in zip(gens, swaps)]
        out = {"src_answer": rate(src), "tgt_answer": rate(tgt)}
        by_rel = {}
        for h, (s, _) in zip(src, swaps):
            by_rel.setdefault(self.facts[s][0].name, []).append(h)
        out["by_relation"] = {k: sum(v) / len(v) for k, v in sorted(by_rel.items())}
        if keep_examples:
            out["examples"] = [
                {"source": self.facts[s][1].subject, "target_prompt": p.split("\n")[-1], "gen": g, "hit": h}
                for (s, _), p, g, h in list(zip(swaps, prompts, gens, src))[:keep_examples]
            ]
        return out


def layer_grid(layers, max_points):
    step = max(1, -(-(len(layers) - 1) // max(1, max_points - 1)))
    return layers[::step]
