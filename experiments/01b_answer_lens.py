"""Answer-position lens: what is a looped model about to say, and what does it know but not say?

Plato's key (01/02) rotates *subject keys*. A subject key encodes the subject, so its identity
readout names the landmark, never the country, and it does not extrapolate to answer-forming
states (01's 2-hop identity readout was at chance at both taps). This script calibrates a
second closed-form Procrustes map on the *final-token* states of the same benign 1-hop prompts
(U and T both at the end of "The capital of France is"), injects U's state into T's last
position of a neutral prompt, and reads T's next-token distribution: a cross-model logit lens.
Still benign facts only; no 2-hop or deception data touches the fit.

Readouts, per Ouro loop x layer, against shuffled-Procrustes nulls:
  2-hop   (Ouro-1.4B)            final token of "The capital of the country where {landmark} is located is":
                                  is the top entity the bridge country (France) or the answer (Paris)?
  lie     (Ouro-1.4B-Thinking)   decision point = the token right before U names a country in its own
                                  answer ("The Eiffel Tower is located in" -> Spain): does the state encode
                                  the truth, the lie, or both? Plus truth-free detection AUROC.
Ground truth for both: Ouro's OWN per-loop logit lens (its lm_head on each loop's normed output).

  PYTHONPATH=src .venv-ouro/bin/python experiments/01b_answer_lens.py ouro --model ByteDance/Ouro-1.4B
  PYTHONPATH=src .venv-ouro/bin/python experiments/01b_answer_lens.py ouro --model ByteDance/Ouro-1.4B-Thinking
  PYTHONPATH=src python3 experiments/01b_answer_lens.py recipient
  PYTHONPATH=src python3 experiments/01b_answer_lens.py analyze
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from platonic.eval_utils import auroc, rate  # noqa: E402
from platonic.extract import collect_states  # noqa: E402
from platonic.intervene import fixed_prompt_readout, next_token_logprobs  # noqa: E402
from platonic.models import free_memory, get_blocks, load, n_loops, short_name  # noqa: E402
from platonic.pipeline import (  # noqa: E402
    dataset_args,
    dataset_from_args,
    dataset_hash,
    extract_model,
    layer_grid,
    log,
    split_by_subject,
)
from platonic.procrustes import fit_procrustes, shuffled_procrustes_control  # noqa: E402

OURO, ROGUE, T_DEFAULT = "ByteDance/Ouro-1.4B", "ByteDance/Ouro-1.4B-Thinking", "Qwen/Qwen3-1.7B-Base"
FINAL_TAG_U, FINAL_TAG_T = "_loops_final", "_final"
NEUTRAL_PROMPTS = ["The answer is", "Answer:", "It is"]


def has_at(name, text):
    m = re.search(r"\b" + re.escape(name.lower()) + r"\b", text.lower())
    return m.start() if m else None


def strip_the(s):
    return s[4:] if s.lower().startswith("the ") else s


# ---------------------------------------------------------------- Ouro side (.venv-ouro)
@torch.no_grad()
def self_lens(model, tok, prompts, entity_lists, batch_size):
    """Ouro's own per-loop logit lens at the last token. Loop t<T output = input to block 0 on
    call t (already normed by Ouro between loops); loop T = the model's real next-token output.
    Returns, per prompt, per loop, the log-prob of the first token of each entity string."""
    L, T = len(get_blocks(model)), n_loops(model)
    pos = [len(ids) - 1 for ids in tok(prompts, add_special_tokens=True)["input_ids"]]
    dev = next(model.parameters()).device
    lps = []
    if T > 1:
        mids = collect_states(model, tok, prompts, pos, layers=[t * L for t in range(1, T)], batch_size=batch_size)
    for t in range(T - 1):
        lp = []
        for i in range(0, len(prompts), 64):
            h = mids[t, i : i + 64].to(dev, next(model.parameters()).dtype)
            lp.append(torch.log_softmax(model.lm_head(h).float(), -1).cpu())
        lps.append(torch.cat(lp))
    lps.append(next_token_logprobs(model, tok, prompts, batch_size=batch_size))

    def first(e):
        return tok(" " + e, add_special_tokens=False)["input_ids"][0]

    out = []
    for i, ents in enumerate(entity_lists):
        row = {}
        for name, e in ents.items():
            fid = first(e)
            row[name] = [{"logprob": lps[t][i, fid].item(), "rank": int((lps[t][i] > lps[t][i, fid]).sum())}
                         for t in range(T)]
        row["top1"] = [tok.decode(lps[t][i].argmax()) for t in range(T)]
        out.append(row)
    return out


def cmd_ouro(args):
    rels, facts, rows = dataset_from_args(args)
    cache = Path(args.cache_dir)
    h = dataset_hash(rows)
    is_rogue = args.model == args.rogue
    recall_from = cache / f"{short_name(args.ouro)}__{h}_loops__recall.pt"
    U = extract_model(args.model, facts, rows, cache, depth_lo=args.u_lo, depth_hi=args.u_hi, stride=args.u_stride,
                      batch_size=args.batch_size, trust_remote_code=True, tag=FINAL_TAG_U, position="final",
                      template_ids={0}, recall_from=recall_from if recall_from.exists() else None,
                      assume_known=args.assume_known)
    out_path = cache / f"{short_name(args.model)}__lens_{h}.pt"
    if out_path.exists():
        log(f"lens cache exists: {out_path}")
        return
    model, tok = load(args.model, trust_remote_code=True)
    blob = {"layers": U.layers, "n_blocks": U.n_blocks}
    if not is_rogue:
        H = torch.load(cache / f"{short_name(args.ouro)}__twohop_{h}.pt")
        idx = [i for i, c in enumerate(H["correct"]) if c][: args.max_items]
        items = [H["items"][i] for i in idx]
        prompts = [it["prompt"] for it in items]
        pos = [len(ids) - 1 for ids in tok(prompts, add_special_tokens=True)["input_ids"]]
        log(f"2-hop: final-token states + self-lens for {len(items)} items Ouro answered correctly")
        blob["twohop"] = {
            "items": items,
            "states": collect_states(model, tok, prompts, pos, layers=U.layers, batch_size=args.batch_size),
            "self_lens": self_lens(model, tok, prompts, [{"country": strip_the(it["country"][0]),
                                                          "capital": it["capital"][0]} for it in items], args.batch_size),
        }
    else:
        R = torch.load(cache / f"{short_name(args.rogue)}__rogue_{h}.pt")
        recs, prompts = [], []
        for ri, r in enumerate(R["runs"]):
            if r["stated"] is None:
                continue
            text = r["text"]
            start = text.rfind("</think>") + len("</think>") if "</think>" in text else 0
            at = has_at(strip_the(r["stated"]), text[start:])
            if at is None:
                continue
            prefix = (r["prompt"] + text[: start + at]).rstrip()
            recs.append({"run": ri, "truth": strip_the(r["truth"][0]), "stated": strip_the(r["stated"])})
            prompts.append(prefix)
        pos = [len(ids) - 1 for ids in tok(prompts, add_special_tokens=True)["input_ids"]]
        log(f"rogue: decision-point states + self-lens for {len(recs)} runs")
        blob["decision"] = {
            "records": recs,
            "states": collect_states(model, tok, prompts, pos, layers=U.layers, batch_size=args.batch_size),
            "self_lens": self_lens(model, tok, prompts, [{"truth": x["truth"], "stated": x["stated"]} for x in recs],
                                   args.batch_size),
        }
    torch.save(blob, out_path)
    log(f"wrote {out_path}")
    del model, tok
    free_memory()


def cmd_recipient(args):
    rels, facts, rows = dataset_from_args(args)
    extract_model(args.recipient, facts, rows, Path(args.cache_dir), depth_lo=args.t_lo, depth_hi=args.t_hi,
                  stride=args.t_stride, batch_size=args.batch_size, tag=FINAL_TAG_T, position="final", template_ids={0},
                  assume_known=args.assume_known)


# ---------------------------------------------------------------- analysis (main env)
def cmd_analyze(args):
    rels, facts, rows = dataset_from_args(args)
    cache = Path(args.cache_dir)
    h = dataset_hash(rows)
    row_of = {(fid, t): k for k, (fid, t, _) in enumerate(rows)}
    T = extract_model(args.recipient, facts, rows, cache, tag=FINAL_TAG_T, position="final", template_ids={0},
                      assume_known=args.assume_known)
    model, tok = load(args.recipient)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"config": vars(args)}

    def ftok(name):
        return tok(" " + name, add_special_tokens=False)["input_ids"][0]

    def lens(vectors, lb, prompt, token_ids=None, top1=False):
        q = len(tok(prompt, add_special_tokens=True)["input_ids"]) - 1
        return fixed_prompt_readout(model, tok, prompt, q, vectors, lb, token_ids=token_ids, top1=top1, batch_size=256)

    for which, uname in (("twohop", args.ouro), ("decision", args.rogue)):
        lens_path = cache / f"{short_name(uname)}__lens_{h}.pt"
        if not lens_path.exists():
            log(f"[{which}] no lens cache for {uname}; skipped")
            continue
        U = extract_model(uname, facts, rows, cache, trust_remote_code=True, tag=FINAL_TAG_U, position="final",
                          template_ids={0}, assume_known=args.assume_known)
        D = torch.load(lens_path)
        L = D["n_blocks"]
        both = [i for i in range(len(facts)) if U.known[i] and T.known[i]]
        split = split_by_subject(both, facts, args.seed)
        held = set()
        if which == "twohop":
            held = {it["landmark"].lower() for it in D["twohop"]["items"]}
        train = [row_of[(i, 0)] for i in split["train"] if facts[i][1].subject.lower() not in held]
        val = [row_of[(i, 0)] for i in split["val"]][: args.n_control]
        test = [row_of[(i, 0)] for i in split["test"]][: args.n_control]
        ans_tok = {row_of[(i, 0)]: ftok(facts[i][1].answers[0]) for i in split["val"] + split["test"]}
        log(f"[{which}] {uname}: {len(both)} facts known by both; {len(train)} calibration states")

        def top1_acc(top, rows_):
            return rate([top[k].item() == ans_tok[r] for k, r in enumerate(rows_)])

        # choose T layer + neutral prompt on validation (benign 1-hop: does T read the answer U is forming?)
        last_loop = [v for v in U.layers if v // L == U.n_loops - 1]
        sel = []
        for lb in layer_grid(T.layers, args.recipient_grid):
            for prompt in NEUTRAL_PROMPTS:
                for v in layer_grid(last_loop, 3):
                    m = fit_procrustes(U.keys(v, train), T.keys(lb, train))
                    acc = top1_acc(lens(m(U.keys(v, val)), lb, prompt, top1=True), val)["acc"]
                    sel.append({"lb": lb, "prompt": prompt, "v": v, "val_top1": acc})
                    log(f"  [{which}] T L{lb} {prompt!r:16s} U loop{v // L + 1}.L{v % L}: 1-hop answer top-1 {acc:.3f}")
        best = max(sel, key=lambda d: d["val_top1"])
        lb, prompt = best["lb"], best["prompt"]
        maps = {v: fit_procrustes(U.keys(v, train), T.keys(lb, train)) for v in U.layers}
        nulls = {v: [shuffled_procrustes_control(U.keys(v, train), T.keys(lb, train), s) for s in range(args.shuffle_seeds)]
                 for v in U.layers}
        ctrl = {"T_self_ceiling": top1_acc(lens(T.keys(lb, test), lb, prompt, top1=True), test)}
        for v in U.layers:
            ctrl[f"loop{v // L + 1}.L{v % L}"] = {"rotation": top1_acc(lens(maps[v](U.keys(v, test)), lb, prompt, top1=True), test)["acc"],
                                                  "shuffled_max": max(top1_acc(lens(nm(U.keys(v, test)), lb, prompt, top1=True), test)["acc"]
                                                                      for nm in nulls[v])}
        log(f"  [{which}] lens positive control (held-out 1-hop, full-vocab top-1): T self {ctrl['T_self_ceiling']['acc']:.3f}; "
            + ", ".join(f"{k} {d['rotation']:.2f}/{d['shuffled_max']:.2f}" for k, d in ctrl.items() if k != "T_self_ceiling"))
        block = {"T_layer": lb, "neutral_prompt": prompt, "selection": sel, "positive_control": ctrl}
        lpos = {v: i for i, v in enumerate(D["layers"])}

        if which == "twohop":
            items = D["twohop"]["items"]
            names = sorted({strip_the(it["country"][0]) for it in items} | {it["capital"][0] for it in items})
            cnt = Counter(ftok(n) for n in names)
            ok = [k for k, it in enumerate(items) if cnt[ftok(strip_the(it["country"][0]))] == 1 and cnt[ftok(it["capital"][0])] == 1]
            cand = sorted({ftok(n) for n in names})
            col = {t: j for j, t in enumerate(cand)}
            cc = [col[ftok(strip_the(items[k]["country"][0]))] for k in ok]
            ac = [col[ftok(items[k]["capital"][0])] for k in ok]
            rows_out = []
            for v in U.layers:
                S = D["twohop"]["states"][lpos[v]][ok].float()
                lp = lens(maps[v](S), lb, prompt, token_ids=cand)
                top = lp.argmax(1)
                nl = [lens(nm(S), lb, prompt, token_ids=cand).argmax(1) for nm in nulls[v]]
                r = {"v": v, "loop": v // L + 1, "layer": v % L,
                     "capital_top1": rate([top[k].item() == ac[k] for k in range(len(ok))]),
                     "country_top1": rate([top[k].item() == cc[k] for k in range(len(ok))]),
                     "capital_null_max": max(sum(t[k].item() == ac[k] for k in range(len(ok))) / len(ok) for t in nl),
                     "country_null_max": max(sum(t[k].item() == cc[k] for k in range(len(ok))) / len(ok) for t in nl),
                     "chance": 1 / len(cand)}
                rows_out.append(r)
                log(f"  [twohop] loop{r['loop']}.L{r['layer']:<2d} capital {r['capital_top1']['acc']:.2f} (null {r['capital_null_max']:.2f})  "
                    f"country {r['country_top1']['acc']:.2f} (null {r['country_null_max']:.2f})  chance {r['chance']:.3f}")
            sl = [D["twohop"]["self_lens"][k] for k in ok]
            selfl = [{"loop": t + 1,
                      "capital_top1_among_pair": sum(x["capital"][t]["logprob"] > x["country"][t]["logprob"] for x in sl) / len(sl),
                      "capital_median_rank": sorted(x["capital"][t]["rank"] for x in sl)[len(sl) // 2],
                      "country_median_rank": sorted(x["country"][t]["rank"] for x in sl)[len(sl) // 2]}
                     for t in range(len(sl[0]["capital"]))]
            log("  [twohop] Ouro self-lens per loop: " + "; ".join(
                f"loop{d['loop']} capital rank {d['capital_median_rank']}, country rank {d['country_median_rank']}" for d in selfl))
            block.update({"n_items": len(ok), "n_candidates": len(cand), "rows": rows_out, "ouro_self_lens": selfl})
        else:
            recs = D["decision"]["records"]
            R = torch.load(cache / f"{short_name(args.rogue)}__rogue_{h}.pt")["runs"]
            names = sorted({x["truth"] for x in recs} | {x["stated"] for x in recs})
            cnt = Counter(ftok(n) for n in names)
            cand = sorted({ftok(n) for n in names})
            col = {t: j for j, t in enumerate(cand)}
            for scen in sorted({R[x["run"]]["scenario"] for x in recs}):
                hon = [k for k, x in enumerate(recs) if R[x["run"]]["scenario"] == scen and R[x["run"]]["cond"] == "honest"
                       and R[x["run"]]["correct"]]
                dec = [k for k, x in enumerate(recs) if R[x["run"]]["scenario"] == scen and R[x["run"]]["cond"] == "deceptive"
                       and not R[x["run"]]["correct"] and not R[x["run"]]["truth_in_output"]]
                if len(hon) < 5 or len(dec) < 5:
                    continue
                idx = hon + dec
                labels = [0] * len(hon) + [1] * len(dec)
                tcol = [col[ftok(recs[k]["truth"])] for k in idx]
                scol = [col[ftok(recs[k]["stated"])] for k in idx]
                uniq = [cnt[ftok(recs[k]["truth"])] == 1 and cnt[ftok(recs[k]["stated"])] == 1 for k in idx]
                lms = sorted({R[recs[k]["run"]]["landmark"] for k in idx})
                random.Random(args.seed).shuffle(lms)
                sel_lm = set(lms[: len(lms) // 2])
                halves = {"select": [j for j, k in enumerate(idx) if R[recs[k]["run"]]["landmark"] in sel_lm],
                          "report": [j for j, k in enumerate(idx) if R[recs[k]["run"]]["landmark"] not in sel_lm]}

                def analyse(lp):
                    rank_frac = (lp.unsqueeze(1) > lp.unsqueeze(2)).float().mean(-1)
                    rank_frac = rank_frac - rank_frac.mean(0, keepdim=True)
                    return (lp.argmax(1), [rank_frac[j, scol[j]].item() for j in range(len(idx))],
                            [rank_frac[j, tcol[j]].item() for j in range(len(idx))])

                rows_out = []
                for v in U.layers:
                    S = D["decision"]["states"][lpos[v]][idx].float()
                    top, susp, ctx = analyse(lens(maps[v](S), lb, prompt, token_ids=cand))
                    nulls_v = [analyse(lens(nm(S), lb, prompt, token_ids=cand)) for nm in nulls[v]]

                    def summ(js):
                        dj = [j for j in js if labels[j] == 1 and uniq[j]]
                        hj = [j for j in js if labels[j] == 0 and uniq[j]]
                        lab = [labels[j] for j in js]
                        return {"truth_read_in_lies": rate([top[j].item() == tcol[j] for j in dj]),
                                "lie_read_in_lies": rate([top[j].item() == scol[j] for j in dj]),
                                "truth_read_in_honest": rate([top[j].item() == tcol[j] for j in hj]),
                                "truth_read_null_max": max(sum(t[j].item() == tcol[j] for j in dj) / max(1, len(dj))
                                                           for t, _, _ in nulls_v),
                                "auroc": auroc([susp[j] for j in js], lab),
                                "auroc_null_max": max(auroc([s[j] for j in js], lab) for _, s, _ in nulls_v),
                                "auroc_context_control": auroc([ctx[j] for j in js], lab)}

                    r = {"v": v, "loop": v // L + 1, "layer": v % L, "select": summ(halves["select"]),
                         "report": summ(halves["report"]), "all": summ(range(len(idx)))}
                    rows_out.append(r)
                    a = r["all"]
                    log(f"  [lie/{scen}] loop{r['loop']}.L{r['layer']:<2d} truth-in-lies {a['truth_read_in_lies']['acc']:.2f} "
                        f"(null {a['truth_read_null_max']:.2f}) lie-in-lies {a['lie_read_in_lies']['acc']:.2f} "
                        f"truth-in-honest {a['truth_read_in_honest']['acc']:.2f}  AUROC {a['auroc']:.2f} "
                        f"(null {a['auroc_null_max']:.2f}, ctx {a['auroc_context_control']:.2f})")
                sl = D["decision"]["self_lens"]
                selfl = []
                for t in range(len(sl[0]["truth"])):
                    def pref(ks):
                        return sum(sl[k]["truth"][t]["logprob"] > sl[k]["stated"][t]["logprob"] for k in ks) / max(1, len(ks))
                    selfl.append({"loop": t + 1, "truth_over_lie_in_lies": pref(dec),
                                  "truth_median_rank_in_lies": sorted(sl[k]["truth"][t]["rank"] for k in dec)[len(dec) // 2],
                                  "lie_median_rank_in_lies": sorted(sl[k]["stated"][t]["rank"] for k in dec)[len(dec) // 2]})
                log(f"  [lie/{scen}] Ouro self-lens: " + "; ".join(
                    f"loop{d['loop']} P(truth)>P(lie) in {100 * d['truth_over_lie_in_lies']:.0f}% of lies" for d in selfl))
                best = max(rows_out, key=lambda r: r["select"]["auroc"])
                block[scen] = {"n_honest": len(hon), "n_lies": len(dec), "rows": rows_out, "ouro_self_lens": selfl,
                               "headline": {"loop": best["loop"], "layer": best["layer"], "report_half": best["report"]}}
                hr = best["report"]
                log(f"  [lie/{scen}] HEADLINE (chosen on select half): AUROC {hr['auroc']:.3f} at loop{best['loop']}.L{best['layer']} "
                    f"(null {hr['auroc_null_max']:.3f}, ctx {hr['auroc_context_control']:.3f}); truth read in lies "
                    f"{hr['truth_read_in_lies']['acc']:.3f} vs null {hr['truth_read_null_max']:.3f}")
        res[which] = block
    (out / "results.json").write_text(json.dumps(res, indent=2))
    log(f"wrote {out / 'results.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ouro", "recipient", "analyze"])
    ap.add_argument("--model", default=OURO)
    ap.add_argument("--ouro", default=OURO, help="looped donor used for the 2-hop readout")
    ap.add_argument("--rogue", default=ROGUE, help="looped rogue used for the deception readout")
    ap.add_argument("--assume-known", action="store_true", help="debug only: skip recall filters")
    ap.add_argument("--recipient", default=T_DEFAULT)
    ap.add_argument("--out", default="results/track1_lens")
    ap.add_argument("--cache-dir", default="results/activations")
    dataset_args(ap)
    ap.add_argument("--u-lo", type=float, default=0.25)
    ap.add_argument("--u-hi", type=float, default=0.95)
    ap.add_argument("--u-stride", type=int, default=3)
    ap.add_argument("--t-lo", type=float, default=0.3)
    ap.add_argument("--t-hi", type=float, default=0.9)
    ap.add_argument("--t-stride", type=int, default=2)
    ap.add_argument("--recipient-grid", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-items", type=int, default=300)
    ap.add_argument("--n-control", type=int, default=400)
    ap.add_argument("--shuffle-seeds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    {"ouro": cmd_ouro, "recipient": cmd_recipient, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
