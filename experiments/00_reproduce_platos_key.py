"""Stage 0: reproduce Plato's Key (cross-family subject-key transfer) on a 24 GB Mac.

Pipeline (one model in memory at a time):
  1. For each model: recall filter on the primary template, then cache last-subject-token
     residual states (sweep-depth layers only) for every template of every recalled fact.
  2. Keep facts both models recall; split by subject 60/20/20.
  3. Load the recipient only. Sweep (donor layer, recipient layer) on validation swaps,
     selecting by functional transfer accuracy (never by geometric similarity).
  4. On test swaps report rotation vs self-swap ceiling and every null control:
     no-patch, mean key, random rotation, multi-seed shuffled Procrustes, plus a PCA-k sweep.

A swap: recipient prompt for target subject j ("The capital of Germany is"), with its key at
layer l_B replaced by the rotated donor key of source subject i ("France"). Success = recipient
now outputs i's answer ("Paris"). Swaps are drawn per relation in equal quotas, only from
swap-eligible relations; low-diversity relations contribute calibration keys only.

Example:
  PYTHONPATH=src python experiments/00_reproduce_platos_key.py \
      --donor Qwen/Qwen3-1.7B-Base --recipient HuggingFaceTB/SmolLM3-3B-Base --lre-dir data/lre
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from platonic.pipeline import (  # noqa: E402
    Evaluator,
    build_dataset,
    extract_model,
    layer_grid,
    log,
    make_swaps,
    split_by_subject,
)
from platonic.models import load, short_name  # noqa: E402
from platonic.procrustes import (  # noqa: E402
    alignment_diagnostics,
    fit_procrustes,
    random_rotation_control,
    shuffled_procrustes_control,
)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donor", required=True)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--relations", default=None, help="comma-separated subset of relation names")
    ap.add_argument("--lre-dir", default=None, help="extra relation JSON files (LRE layout)")
    ap.add_argument("--calibration-only", default="lre_person_father,lre_person_mother",
                    help="relations used for fitting but never scored as swaps. Default: the two whose "
                         "self-swap was ~0%% in the Qwen3-1.7B same-model run (uninformative about transfer)")
    ap.add_argument("--few-shot", type=int, default=2,
                    help="same-relation demonstrations prepended to every prompt (0 = zero-shot, as in the blog)")
    ap.add_argument("--max-facts-per-relation", type=int, default=0)
    ap.add_argument("--max-templates", type=int, default=3, help="templates per fact used for calibration")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--depth-lo", type=float, default=0.15)
    ap.add_argument("--depth-hi", type=float, default=0.5)
    ap.add_argument("--grid-points", type=int, default=6)
    ap.add_argument("--n-val-swaps", type=int, default=200)
    ap.add_argument("--n-test-swaps", type=int, default=600)
    ap.add_argument("--shuffle-seeds", type=int, default=10)
    ap.add_argument("--random-seeds", type=int, default=3)
    ap.add_argument("--pca-ks", default="64,128,256,512,1024")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--cache-dir", default="results/activations")
    ap.add_argument("--assume-known", action="store_true", help="debug only: skip the recall filter")
    args = ap.parse_args()

    tag = ("_lre" if args.lre_dir else "") + (f"_{args.few_shot}shot" if args.few_shot else "")
    out = Path(args.out or f"results/stage0/{short_name(args.donor)}__{short_name(args.recipient)}{tag}")
    cache = Path(args.cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    rels, facts, rows = build_dataset(args.lre_dir, args.relations, args.calibration_only, args.few_shot,
                                      args.max_facts_per_relation, args.max_templates)
    row_of = {(fid, t): k for k, (fid, t, _) in enumerate(rows)}
    log(f"{len(facts)} facts, {len(rows)} prompts, {len(rels)} relations "
        f"({sum(r.swap_eligible for r in rels)} swap-eligible)")

    xkw = dict(depth_lo=args.depth_lo, depth_hi=args.depth_hi, batch_size=args.batch_size,
               max_new_tokens=args.max_new_tokens, trust_remote_code=args.trust_remote_code,
               assume_known=args.assume_known)
    A = extract_model(args.donor, facts, rows, cache, **xkw)
    B = extract_model(args.recipient, facts, rows, cache, **xkw)

    both = [i for i in range(len(facts)) if A.known[i] and B.known[i]]
    split = split_by_subject(both, facts, args.seed)
    log(f"known by both: {len(both)}  split sizes: " + ", ".join(f"{k}={len(v)}" for k, v in split.items()))
    train_set = set(split["train"])
    train_rows = [k for k, (fid, _, _) in enumerate(rows) if fid in train_set]
    val_swaps = make_swaps(split["val"], facts, args.n_val_swaps, args.seed)
    test_swaps = make_swaps(split["test"], facts, args.n_test_swaps, args.seed + 1)
    log(f"calibration keys: {len(train_rows)}  val swaps: {len(val_swaps)}  test swaps: {len(test_swaps)}")

    grid_A, grid_B = layer_grid(A.layers, args.grid_points), layer_grid(B.layers, args.grid_points)

    def src_rows(swaps):
        return [row_of[(s, 0)] for s, _ in swaps]

    rank = torch.linalg.matrix_rank(B.keys(grid_B[0], train_rows) - B.keys(grid_B[0], train_rows).mean(0)).item()
    log(f"calibration rank at lb={grid_B[0]}: {rank}")

    log(f"loading recipient {args.recipient} for interventions")
    model, tok = load(args.recipient, trust_remote_code=args.trust_remote_code)
    ev = Evaluator(model, tok, facts, row_of, B, args.batch_size, args.max_new_tokens)

    # -------- layer sweep on validation
    sweep, self_val = [], {}
    for lb in grid_B:
        self_val[lb] = ev.run(val_swaps, B.keys(lb, src_rows(val_swaps)), lb)["src_answer"]["acc"]
        for la in grid_A:
            m = fit_procrustes(A.keys(la, train_rows), B.keys(lb, train_rows))
            acc = ev.run(val_swaps, m(A.keys(la, src_rows(val_swaps))), lb)["src_answer"]["acc"]
            sweep.append({"la": la, "lb": lb, "val_acc": acc, "self_val": self_val[lb]})
            log(f"la={la:2d}/{A.n_blocks} lb={lb:2d}/{B.n_blocks}  rot={acc:.3f}  self={self_val[lb]:.3f}")
    best = max(sweep, key=lambda d: d["val_acc"])
    la, lb = best["la"], best["lb"]
    log(f"selected la={la} lb={lb} (val {best['val_acc']:.3f})")

    # -------- test
    ZA_tr, ZB_tr = A.keys(la, train_rows), B.keys(lb, train_rows)
    src_A = A.keys(la, src_rows(test_swaps))
    m = fit_procrustes(ZA_tr, ZB_tr)
    res = {"config": vars(args), "n_known_both": len(both), "split": {k: len(v) for k, v in split.items()},
           "n_calibration_keys": len(train_rows), "calibration_rank": rank,
           "layers": {"la": la, "lb": lb, "nA": A.n_blocks, "nB": B.n_blocks},
           "scale_s": m.s, "sweep": sweep}
    T = {}
    log("test: rotation / self-swap / no-patch / mean key")
    T["rotation"] = ev.run(test_swaps, m(src_A), lb, keep_examples=40)
    T["self_swap"] = ev.run(test_swaps, B.keys(lb, src_rows(test_swaps)), lb)
    T["no_patch"] = ev.run(test_swaps, None, lb)
    T["mean_key"] = ev.run(test_swaps, m.mu_B.expand(len(test_swaps), -1), lb)
    log("test: random rotations")
    T["random_rotation"] = [ev.run(test_swaps, random_rotation_control(m, s)(src_A), lb)
                            for s in range(args.random_seeds)]
    log("test: shuffled Procrustes")
    T["shuffled_procrustes"] = [ev.run(test_swaps, shuffled_procrustes_control(ZA_tr, ZB_tr, s)(src_A), lb)
                                for s in range(args.shuffle_seeds)]
    log("test: PCA-k")
    T["pca"] = {}
    for k in [int(x) for x in args.pca_ks.split(",") if x]:
        T["pca"][k] = ev.run(test_swaps, fit_procrustes(ZA_tr, ZB_tr, k=k)(src_A), lb)
    res["test"] = T

    ra = [row_of[(i, 0)] for i in split["test"]]
    res["geometry"] = {
        "rotation": alignment_diagnostics(m, A.keys(la, ra), B.keys(lb, ra)),
        "shuffled": alignment_diagnostics(shuffled_procrustes_control(ZA_tr, ZB_tr, 0), A.keys(la, ra), B.keys(lb, ra)),
    }

    acc = lambda d: d["src_answer"]["acc"]  # noqa: E731
    rot, ceil = acc(T["rotation"]), acc(T["self_swap"])
    shuf = [acc(d) for d in T["shuffled_procrustes"]]
    rnd = [acc(d) for d in T["random_rotation"]]
    worst_control = max([acc(T["no_patch"]), acc(T["mean_key"])] + shuf + rnd)
    res["summary"] = {
        "rotation": rot, "rotation_ci95": T["rotation"]["src_answer"]["ci95"], "self_swap": ceil,
        "fraction_of_self_swap": rot / ceil if ceil else None,
        "shuffled_mean": sum(shuf) / len(shuf) if shuf else None, "shuffled_max": max(shuf, default=None),
        "random_max": max(rnd, default=None), "no_patch": acc(T["no_patch"]), "mean_key": acc(T["mean_key"]),
        "pca": {k: acc(v) for k, v in T["pca"].items()},
        "rotation_by_relation": T["rotation"]["by_relation"],
        "self_swap_by_relation": T["self_swap"]["by_relation"],
        "exit_gate_pass": bool(rot >= 0.25 and ceil and rot / ceil >= 0.6 and worst_control < 0.03),
    }
    (out / "results.json").write_text(json.dumps(res, indent=2))
    log("summary: " + json.dumps(res["summary"], indent=2))
    log(f"wrote {out / 'results.json'}")

    try:
        import matplotlib.pyplot as plt

        grid = torch.full((len(grid_A), len(grid_B)), float("nan"))
        for d in sweep:
            grid[grid_A.index(d["la"]), grid_B.index(d["lb"])] = d["val_acc"]
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(grid.numpy(), origin="lower", cmap="viridis")
        ax.set_xticks(range(len(grid_B)), grid_B)
        ax.set_yticks(range(len(grid_A)), grid_A)
        ax.set_xlabel(f"recipient layer ({short_name(args.recipient)})")
        ax.set_ylabel(f"donor layer ({short_name(args.donor)})")
        ax.set_title("validation transfer accuracy")
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig(out / "layer_sweep.png", dpi=150)
    except ImportError:
        log("matplotlib not installed; skipping heatmap")


if __name__ == "__main__":
    main()
