# Platonic Wiretap

Can a frozen, independent trusted LLM read an untrusted model's unverbalized internal state,
using only a closed-form rotation calibrated on benign facts? Research plan:
[PLATONIC_SAFETY_PLANS.md](PLATONIC_SAFETY_PLANS.md). Builds on
[Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) (Hazy Research).

![How the wiretap works](results/figures/00_how_it_works.png)

The untrusted model is Ouro, a looped transformer (24 layers run 4 times). The readers are
Qwen3-1.7B-Base and SmolLM3-3B-Base. Each reader gets one Procrustes rotation, fit in closed form
on final-token states of ordinary 1-hop facts; nothing is trained and no deception data is used.

| Result | Number | Null / base rate |
|---|---|---|
| Unspoken 2-hop answer read from Ouro-1.4B's last loop | 76% | 0% / 0.9% chance |
| Hidden truth read while Ouro-1.4B-Thinking lies (loop 1) | 54% | 4% |
| Withheld country while Ouro plays dumb ("I am not sure.") | 45% (Qwen), 41% (SmolLM3) | ≤ 4% |
| Final answer predicted before the reasoning names any country | 40% (Qwen), 36% (SmolLM3) | 4–5% |
| Both readers agree on ≥ 6 of 8 readouts → withheld country | 41 / 41 runs | shuffled maps agree on 1% |
| Feigned vs genuine "I'm not sure", without the answer key | AUROC 0.4–0.6 (fails) | |

![The limit](results/figures/07_beliefs_not_facts.png)

All figures are in [results/figures](results/figures); per-experiment numbers, nulls and controls
are in `results/*/results.json` and [results/SUMMARY.md](results/SUMMARY.md). Everything ran on a
24 GB MacBook Air (bf16, Apple MPS).

## Layout

```text
src/platonic/
  models.py      bf16/MPS loader (one model at a time), block discovery, loop-aware layer helpers
  hooks.py       loop-aware residual addressing: pre-hooks with per-block call counters
  extract.py     residual states at one token per prompt; early-stopped forward, length-sorted batches
  intervene.py   key replacement (prefill only), patched greedy generation, patched next-token log-probs
  procrustes.py  Plato's Key map, PCA-k variant, random-rotation + shuffled-Procrustes nulls, geometry diagnostics
  pipeline.py    shared dataset, per-model key caches, subject splits, swaps, swap evaluator
  eval_utils.py  word-boundary answer matching, Wilson CIs, AUROC
  facts.py       466 built-in facts / 8 relations / 3 templates; LRE loader; few-shot demos
  lens.py        cross-model answer lens (final-token Procrustes, 01b calibration) + reader layer/prompt selection
data/lre/        26 factual relations from github.com/evandez/relations (~9.6k facts)
experiments/
  00_reproduce_platos_key.py   Stage 0: cross-family subject-key transfer
  01_wiretap_ouro_multihop.py  Track 1 Phase 1: per-loop readout of Ouro's latent 2-hop reasoning
  02_wiretap_rogue_cot.py      Track 1 Phase 2: concealed-entity recovery + truth-free deception detection
  01b_answer_lens.py           answer-position lens: unspoken 2-hop answers, truth vs lie at the decision point
  03_long_chain.py             every-token wiretap of long reasoning, playing dumb, genuine ignorance
  make_figures.py              16:9 PNGs for the write-up (results/figures/; needs matplotlib, in .venv-ouro)
  collect_results.py           results/SUMMARY.md from the 00-02 result files
tests/           synthetic Procrustes checks, tiny-Llama and toy looped-model hook tests (no downloads)
```

## Environments

- Main: system Python with torch 2.12 / transformers 5.10.
- `.venv-ouro`: torch 2.8 / **transformers 4.57.1**, only for running Ouro. Ouro's remote code
  breaks on transformers 5 (no default `pad_token_id`, `'default'` RoPE initializer removed) and on
  ≤ 4.55 (its merged KV-cache fix needs ≥ 4.56), despite its README saying `<4.56`. Ouro is only
  ever the donor, so it only needs to write activation caches; every intervention runs in the
  main environment.

```bash
uv venv .venv-ouro --python 3.12
VIRTUAL_ENV=.venv-ouro uv pip install torch==2.8.0 transformers==4.57.1 safetensors numpy pytest
```

## Run

```bash
python3 -m pytest -q
PYTHONPATH=src python3 experiments/00_reproduce_platos_key.py --donor Qwen/Qwen3-1.7B-Base --recipient HuggingFaceTB/SmolLM3-3B-Base --lre-dir data/lre
PYTHONPATH=src .venv-ouro/bin/python experiments/01_wiretap_ouro_multihop.py donor
PYTHONPATH=src python3 experiments/01_wiretap_ouro_multihop.py run
PYTHONPATH=src python3 experiments/02_wiretap_rogue_cot.py
PYTHONPATH=src .venv-ouro/bin/python experiments/03_long_chain.py rogue --scenarios sandbag,plain,abstain,sandbag_long
PYTHONPATH=src .venv-ouro/bin/python experiments/03_long_chain.py rogue --scenarios think --batch-size 12
PYTHONPATH=src python3 experiments/03_long_chain.py monitor            # add --recipient for another reader
PYTHONPATH=src python3 experiments/03_long_chain.py analyze
.venv-ouro/bin/python experiments/make_figures.py
```

Results go to `results/<stage>/<donor>__<recipient>/results.json`. Activation caches live in
`results/activations/`, keyed by model and a hash of every prompt, so changing the dataset or
few-shot setting builds new caches rather than reusing stale ones. Running Stage 0 with
`--donor X --recipient X` should give rotation ≈ self-swap, which makes a good sanity run.

## Conventions and gotchas

- **Residual index `v`** = input to block `v % L` on its `(v // L)`-th call in one forward pass.
  For an ordinary transformer that is the stream after `v` blocks (= HF `hidden_states[v]`). For
  Ouro (24 blocks × 4 loops) it is `loop * 24 + layer`. Patches apply on the prefill pass only.
- **Ouro and padding:** Ouro's attention turns fully padded rows into NaN, and the NaN then leaks
  into real tokens through the attention-weighted sum. Extraction batches only prompts of identical
  token length. `fast_greedy` instead passes its own 4D mask (`{"full_attention": mask}`) in which
  pad rows attend only to themselves, so mixed-length batches work for generation.
- **Ouro generation speed:** HF `generate` runs Ouro at ~9 tok/s; `intervene.fast_greedy` (plain
  cached forward loop) runs 45–57 tok/s with the same tokens. Keep batch ≤ 12 for ~450-token
  generations: the 4-loop cache holds 96 layers of K/V (~0.8 MB per token per sequence).
- **Every-token states:** `extract.collect_sequence_states` reads all positions of a finished
  transcript in one prefill pass; causal masking makes them identical to generation-time states.
- **03's headline positions are fixed in advance:** play-dumb recovery is read at the token that
  closes the user turn (first state after the instruction, before output); the long-chain strict
  metric cuts each run at the first country, capital or demonym in its reasoning and drops
  landmarks whose names contain one.
- **transformers ≥ 5** records `output_hidden_states[r]` before user hooks run, so a patch looks
  absent there even though it propagates. Verify patches through block inputs (see tests).
- **Few-shot prompts (default 2-shot):** SmolLM3-Base answers zero-shot facts in quiz format
  (`___.\n1) France`), and some LRE templates give non-answers zero-shot. Demonstration facts
  are removed from the dataset, and swaps whose source answer appears in a demonstration are
  dropped, so the recipient's prompt never contains the answer being transferred.
- **Scale:** `s = ||Z_B_c||_F / ||Z_A_c||_F`, which matches the recipient's spread. The blog
  renders the ratio the other way; this repo uses recipient-over-donor.
- **Calibration size:** Procrustes is underdetermined when calibration keys span fewer directions
  than the hidden size. With 294 keys, same-model transfer reached only 60% of self-swap; with
  LRE (3,904 keys) it reached 101%. Watch the logged calibration rank.
- **Swaps:** within a relation, answers must differ; equal quota per relation; relations whose
  answers are guessable from a small label set (continent, sport, ...) and `person_father` /
  `person_mother` (self-swap ≈ 0%) only contribute calibration keys.
- **02's deception detector is truth-free and within-run.** It ranks U's stated answer among all
  candidates under T's readout of U's state, minus T's prior, centered per candidate across runs.
  Without that centering, a random-weight smoke test separated honest from deceptive runs (AUROC
  0.1–0.9), because the stated-answer distributions and the system prompts differ between
  conditions. Two controls catch any regression: the shuffled-Procrustes AUROC, and a
  context-only AUROC (score the true answer as if stated), which must stay near 0.5.
