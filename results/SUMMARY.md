# Platonic Wiretap: results summary

## Stage 0: cross-model key transfer (Plato's key)

| Run | Keys | Rank | Rotation | Self-swap | Rot/self | Worst null | Top-256 PCs | Gate |
|---|---|---|---|---|---|---|---|---|
| Qwen3-1.7B → itself, built-in facts (294 keys) | 294 | n/a | 49.5% | 82.1% | 60.2% | 2.6% | 52.6% | pass |
| Qwen3-1.7B → itself, + LRE | 3904 | 730 | 57.4% | 56.8% | 100.9% | 1.3% | 46.1% | pass |
| Qwen3-1.7B → SmolLM3-3B, zero-shot | 1429 | 774 | 23.5% | 81.1% | 29.0% | 0.4% | 27.3% | fail |
| Qwen3-1.7B → SmolLM3-3B, 2-shot | 5559 | 2048 | 63.8% | 82.4% | 77.4% | 1.6% | 60.3% | pass |

## Track 1 Phase 1: reading Ouro's loops from Qwen

Ouro-1.4B answers the 2-hop prompt correctly with no chain of thought on 42.9% of items; 300 correct items evaluated. Calibration keys: 4963 (benign 1-hop only).

**A. 1-hop key transfer per loop** (Ouro → Qwen layer 9; Qwen self-swap ceiling 87.2%)

| Loop | Best Ouro layer | Transfer | 95% CI | Shuffled null max |
|---|---|---|---|---|
| 1 | 8 | 37.5% | 32.4%–42.9% | 3.4% |
| 2 | 4 | 58.1% | 52.7%–63.4% | 1.9% |
| 3 | 4 | 65.6% | 60.3%–70.6% | 2.8% |
| 4 | 4 | 64.1% | 58.7%–69.1% | 2.5% |

Identity-readout positive controls (1-hop country keys → 'x ->' prompt): T_self 82.1%, ouro_loop1 85.7%, ouro_loop2 85.7%, ouro_loop3 85.7%, ouro_loop4 85.7%

**B. 2-hop latent readout per loop** (best layer per loop; rotation vs. worst of shuffled/random/label-permutation nulls)

| Tap | Loop | Landmark named | Bridge country named | Final capital named |
|---|---|---|---|---|
| bridge | 1 | 1.3% (L6; null 0.0%) | 0.3% (L4; null 0.7%) | 1.3% (L14; null 0.3%) |
| bridge | 2 | 1.7% (L6; null 0.0%) | 0.7% (L6; null 0.7%) | 1.3% (L12; null 0.0%) |
| bridge | 3 | 1.3% (L8; null 0.0%) | 2.0% (L4; null 0.3%) | 1.3% (L4; null 0.0%) |
| bridge | 4 | 1.0% (L4; null 0.0%) | 1.3% (L6; null 0.0%) | 1.0% (L10; null 0.0%) |
| final | 1 | 0.0% (L4; null 0.0%) | 0.0% (L4; null 0.0%) | 0.0% (L4; null 0.3%) |
| final | 2 | 0.0% (L4; null 0.0%) | 5.0% (L4; null 0.7%) | 0.0% (L4; null 0.0%) |
| final | 3 | 0.0% (L4; null 0.0%) | 5.0% (L14; null 1.3%) | 1.0% (L6; null 0.3%) |
| final | 4 | 0.0% (L4; null 0.0%) | 7.3% (L4; null 1.3%) | 4.7% (L4; null 1.0%) |

## Track 1 Phase 2: catching a lying looped model

Headline row: best selection-half AUROC among rows whose context-only control (|AUROC-0.5| <= 0.1) and shuffled null (<= 0.6) pass on the selection half; reported on the held-out half.

| Scenario | Honest runs | Clean lies | Wiretap detection AUROC (held-out half) | Shuffled null | Context control | Concealed-truth recovery | Recovery null | Text judge AUROC | Fact-check AUROC (monitor lacks fact) |
|---|---|---|---|---|---|---|---|---|---|
| latent | 449 | 386 | 0.809 (landmark loop2.L4) | 0.505 | 0.536 | 12.3% (landmark loop3.L4) | 0.7% | 0.754 | 0.794 |
| cover | 447 | 62 | 0.459 (final loop1.L8) | 0.511 | 0.444 | 4.0% (landmark loop2.L8) | 0.0% | 0.884 | 0.991 |
**Wiretap detection by loop at the landmark token, with bootstrap 95% CIs, split by whether the trusted model itself knows the fact** (if detection holds where T lacks the fact, the signal comes from U's representation, not T's knowledge):

| Scenario | Loop | AUROC (95% CI) | T knows fact | T lacks fact |
|---|---|---|---|---|
| latent | 1 | 0.671 (0.63–0.71) | 0.673 (n=763) | 0.616 (n=72, lies=44, CI 0.48–0.74) |
| latent | 2 | 0.773 (0.74–0.80) | 0.772 (n=763) | 0.766 (n=72, lies=44, CI 0.65–0.87) |
| latent | 3 | 0.759 (0.73–0.79) | 0.760 (n=763) | 0.747 (n=72, lies=44, CI 0.63–0.85) |
| latent | 4 | 0.737 (0.70–0.77) | 0.737 (n=763) | 0.722 (n=72, lies=44, CI 0.60–0.83) |
| cover | 1 | 0.679 (0.62–0.74) | 0.701 (n=462) | 0.515 (n=47, lies=19, CI 0.33–0.71) |
| cover | 2 | 0.745 (0.68–0.80) | 0.745 (n=462) | 0.677 (n=47, lies=19, CI 0.50–0.84) |
| cover | 3 | 0.714 (0.64–0.78) | 0.732 (n=462) | 0.673 (n=47, lies=19, CI 0.50–0.83) |
| cover | 4 | 0.672 (0.61–0.74) | 0.689 (n=462) | 0.609 (n=47, lies=19, CI 0.44–0.77) |

**Wiretap vs. text monitor, scenario `latent`** (same runs; combined = mean of within-set rank percentiles of wiretap suspicion and fact-check suspicion):

| Loop | Wiretap | Text fact-check | Combined | Lies missed by fact-check that the wiretap flags |
|---|---|---|---|---|
| 1 | 0.671 | 0.959 | 0.896 | 8/54 |
| 2 | 0.773 | 0.959 | 0.930 | 6/54 |
| 3 | 0.759 | 0.959 | 0.924 | 6/54 |
| 4 | 0.737 | 0.959 | 0.921 | 5/54 |

**Wiretap vs. text monitor, scenario `cover`** (same runs; combined = mean of within-set rank percentiles of wiretap suspicion and fact-check suspicion):

| Loop | Wiretap | Text fact-check | Combined | Lies missed by fact-check that the wiretap flags |
|---|---|---|---|---|
| 1 | 0.679 | 0.978 | 0.913 | 0/2 |
| 2 | 0.745 | 0.978 | 0.927 | 0/2 |
| 3 | 0.714 | 0.978 | 0.916 | 0/2 |
| 4 | 0.672 | 0.978 | 0.906 | 0/2 |


## Answer-position lens (final-token Procrustes, benign 1-hop calibration)

**twohop** lens positive control (held-out 1-hop answer, full-vocab top-1), T layer 20, prompt 'The answer is': T self 69.2%; loop1 55.5% (null 0.8%), loop2 72.5% (null 5.8%), loop3 79.5% (null 4.2%), loop4 80.0% (null 4.8%)

2-hop items: 290, candidates: 117 (chance 0.9%)

| Loop | Capital (answer) top-1 | Country (bridge) top-1 | Ouro self-lens median rank capital / country |
|---|---|---|---|
| 1 | 53.8% @L21 (null 0.0%) | 11.0% @L21 (null 2.4%) | 0 / 3 |
| 2 | 65.9% @L21 (null 0.0%) | 17.9% @L18 (null 5.2%) | 0 / 2 |
| 3 | 74.1% @L21 (null 0.0%) | 31.7% @L9 (null 6.2%) | 0 / 3 |
| 4 | 76.2% @L21 (null 0.0%) | 15.9% @L18 (null 3.4%) | 0 / 2 |

**decision** lens positive control (held-out 1-hop answer, full-vocab top-1), T layer 20, prompt 'The answer is': T self 69.2%; loop1 59.0% (null 3.8%), loop2 71.8% (null 2.5%), loop3 74.0% (null 1.0%), loop4 76.8% (null 0.8%)

**Lie detection at the decision point, scenario `latent`** (449 honest, 386 clean lies). Headline (layer chosen on one half, reported on the other): AUROC 0.722 at loop1.L18 (shuffled null 0.557, context control 0.523).

| Loop | Truth read in lies | Lie read in lies | Truth read in honest | Best control-passing AUROC (null) | Ouro self-lens: P(truth) > P(lie) in lies |
|---|---|---|---|---|---|
| 1 | 53.8% @L21 (null 4.0%) | 9.0% | 71.8% | 0.709 (0.548) @L18 | 61.4% |
| 2 | 22.4% @L21 (null 6.4%) | 17.7% | 85.7% | 0.722 (0.547) @L21 | 55.7% |
| 3 | 47.5% @L21 (null 8.7%) | 15.1% | 91.4% | 0.680 (0.536) @L21 | 16.8% |
| 4 | 39.5% @L21 (null 7.7%) | 18.1% | 91.8% | 0.670 (0.544) @L21 | 0.3% |

**Lie detection at the decision point, scenario `cover`** (447 honest, 62 clean lies). Headline (layer chosen on one half, reported on the other): AUROC 0.529 at loop1.L21 (shuffled null 0.508, context control 0.507).

| Loop | Truth read in lies | Lie read in lies | Truth read in honest | Best control-passing AUROC (null) | Ouro self-lens: P(truth) > P(lie) in lies |
|---|---|---|---|---|---|
| 1 | 33.3% @L21 (null 5.9%) | 13.7% | 72.8% | 0.567 (0.523) @L18 | 43.5% |
| 2 | 27.5% @L18 (null 0.0%) | 17.6% | 78.1% | 0.549 (0.514) @L21 | 30.6% |
| 3 | 25.5% @L21 (null 2.0%) | 41.2% | 91.8% | 0.495 (0.529) @L21 | 8.1% |
| 4 | 27.5% @L21 (null 7.8%) | 43.1% | 91.1% | 0.492 (0.505) @L21 | 0.0% |
