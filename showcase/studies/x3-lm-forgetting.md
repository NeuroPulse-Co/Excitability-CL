---
id: x3-lm-forgetting
repo: Excitability-CL
title: Where does forgetting live in a small pretrained language model?
workstream: W7
status: closed-negative
owner:
- Dewmina Wijekoon
started: '2026-12-11'
closed: '2026-12-12'
summary: When a pretrained language model is fine-tuned on one task after another, it loses earlier skills,
  and some far more than others. After each task we map which neurons the task depends on, check the map
  by silencing those neurons, and then ask whether forgetting is explained by how much later training
  changed exactly those neurons, rather than by how much the network changed overall.
question: In sequential full fine-tuning of Pythia-160M on four text-classification tasks, is the forgetting
  of a task better explained by the change that later tasks make to the neurons the task depends on (importance-weighted
  change) than by the overall amount of change, or by change weighted by random neuron maps?
hypothesis: 'Forgetting is very uneven across tasks (pilot: at learning rate 1e-5, DBpedia lost 0.7 points
  and Yahoo 30.6). If each task depends on a subset of neurons that a lesion check can find, then a task
  should be forgotten in proportion to how much later training rewrites that subset, not in proportion
  to how much the whole network changes. x4 showed that magnitude-aware scores (activation, Taylor, Fisher)
  mark critical neurons in this model far better than the use trace, so all are mapped and the best lesion-valid
  one is used. Much measured forgetting in language models is lost output alignment rather than lost knowledge
  (spurious forgetting), so a linear probe on frozen features is measured alongside.'
success_criterion: "Written 2026-12-11 after the forgetting-only pilot (which computed no map, lesion\
  \ or overlap) and before any x3 map, lesion or overlap code or result existed. Approved by the owner\
  \ as written on 2026-12-11; locked.\nSetting: Pythia-160M deduped, step143000; the three standard orders\
  \ O1, O2, O3; seeds 0, 1, 2 (training order and data sample), so 9 runs; 1,000 training examples per\
  \ task, 50 validation examples per class; two epochs, AdamW, 6% warm-up, clipping 1.0, batch 8. Learning\
  \ rate 1e-5, unless mean forgetting (first three tasks) in the forgetting-only pilot of O2 and O3 at\
  \ 1e-5 is below 5 points in either order, in which case 3e-5. Validation splits only; test splits are\
  \ not read.\nMaps (part M). Right after learning task t, on task t's training examples (label-token\
  \ positions), every MLP neuron (12 x 3,072) gets four scores, as in x4: activation (RMS of h times output-weight\
  \ norm), Taylor (mean |h dL/dh|), use (rate times mean |dL/dh|) and Fisher-neuron (squared batch gradients\
  \ of its incoming and outgoing weights). Lesion: mean-ablate the top 2% per layer by a score, or 2%\
  \ random per layer (10 draws), and measure task t's validation accuracy. A score is lesion-valid in\
  \ a case if its accuracy drop is at least 3 times the mean random drop. The primary map is the score\
  \ that is lesion-valid in the most (task, run) cases; ties go to the larger mean drop.\nChange and forgetting\
  \ (part F). For every task t and every later stage s (after learning task s > t), per neuron change\
  \ D_j = L2 norm of the change in its incoming row, bias and outgoing column between the end of task\
  \ t and the end of task s. Forgetting F(t, s) = accuracy on t right after learning t minus accuracy\
  \ after stage s. Predictors: importance-weighted change W(t, s) = sum_j I_j D_j / sum_j I_j with I the\
  \ primary map of task t; overall change A(t, s) = mean_j D_j; random-map change R(t, s) = the same weighted\
  \ mean with random maps (mean of 10). Each run has 6 (t, s) pairs, so 54 pairs in all.\nPrimary checks:\
  \ (M) The primary map is lesion-valid in at least 75% of the 27 (task, run) cases that have a map (the\
  \ last task of each order is never forgotten and is not mapped). (P1) The pooled Spearman correlation\
  \ of W with F, minus that of A with F, over the 54 pairs, is above 0, with the 95% confidence interval\
  \ from a cluster bootstrap over the 9 runs (10,000 resamples) excluding 0. (P2) The same for W against\
  \ R.\nVerdict rules (they cover every outcome): - GO (closed-positive): M, P1 and P2 hold. Forgetting\
  \ is localised in the neurons a lesion-valid map marks; a\n  protection study (gating those neurons)\
  \ is pre-registered next.\n- NARROW (closed-inconclusive): M holds and exactly one of P1 and P2 holds.\
  \ - NO-GO (closed-negative): M fails, or neither P1 nor P2 holds. Forgetting in this setting is not\
  \ explained by\n  change to lesion-identified neurons beyond overall change.\n\nMeasured alongside,\
  \ not part of the verdict: a linear probe (logistic regression on the mean final hidden state at the\
  \ prompt's last token, fitted on task t's training examples) at every stage, with P1 and P2 recomputed\
  \ on probe forgetting; the other three scores in place of the primary map; layer-wise breakdowns; where\
  \ each task's top neurons sit and how they overlap between tasks."
criterion: pre_registered
verdict: 'NO-GO. The task maps are real: silencing the top 2% of neurons per layer by the Fisher-neuron
  score (the primary map) cut the task''s accuracy by at least three times the random drop in all 27 cases
  (M passes; activation 26/27, Taylor 27/27, use 25/27). But forgetting is not explained by change to
  those neurons beyond overall change: over 54 task pairs in 9 runs, Spearman(importance-weighted change,
  forgetting) is 0.289 against 0.276 for overall change (P1 difference +0.013, 95% interval -0.025 to
  0.059) and 0.274 for random maps (P2 +0.015, -0.024 to 0.062). Exploratory measurements, added before
  the run, explain why: most forgetting is lost readout, not lost information. Ten pairs (mostly AG News
  and Yahoo Answers, which share label words) carry 72% of all forgetting, and a 25-step re-tune brings
  back 87% of it; a linear probe on the hidden states loses under 1 point on average. In this benchmark
  the fine-tuning largely teaches the label mapping on top of pretrained features, so forgetting here
  is a readout effect that neuron-level importance does not see.'
key_results:
- label: 'M: primary map (Fisher-neuron) lesion-valid cases'
  value: 27
  unit: of 27 (task, run) cases
  split: val
  n_seeds: 9
- label: 'P1: Spearman(importance-weighted change, forgetting) minus Spearman(overall change, forgetting)'
  value: 0.013
  unit: Spearman rho difference
  ci95:
  - -0.025
  - 0.059
  split: val
  n_seeds: 9
- label: 'P2: same, against change weighted by random maps'
  value: 0.015
  unit: Spearman rho difference
  ci95:
  - -0.024
  - 0.062
  split: val
  n_seeds: 9
- label: 'Exploratory: share of forgetting brought back by a 25-step re-tune (10 pairs with forgetting
    of 10+ points)'
  value: 0.87
  unit: fraction
  split: val
  n_seeds: 9
- label: 'Exploratory: mean forgetting measured by the best-layer linear probe'
  value: 0.86
  unit: accuracy points
  split: val
  n_seeds: 9
  compare:
    label: label-scoring accuracy forgetting
    value: 7.17
runs:
- id: 20261211-1700-server-pilot
  started: '2026-12-11T17:00:13+05:30'
  host: server
  seed: null
  commit: b14a5e4
  exit_code: 0
  backfilled: false
- id: 20261211-1915-server-pilot-orders
  started: '2026-12-11T19:15:43+05:30'
  host: server
  seed: null
  commit: b14a5e4
  exit_code: 0
  backfilled: false
- id: 20261212-0220-server-main
  started: '2026-12-12T02:20:56+05:30'
  host: server
  seed: null
  commit: 561ec85
  exit_code: 0
  backfilled: false
code_url: https://github.com/NeuroPulse-Co/Excitability-CL/tree/main/studies/x3-lm-forgetting
---

<!-- Generated by record.py promote from studies/x3-lm-forgetting/study.yaml and FINDINGS.md. Edit those files, not this one. -->

# x3-lm-forgetting: findings

**Verdict: NO-GO (closed-negative), 2026-12-12.**
- The neuron maps of each task are real: silencing the top-scoring neurons damages the task far more than silencing random ones.
- But forgetting does not follow change to those neurons any better than it follows overall change.
- The exploratory measurements, added before the run, say why. Most of the forgetting is a lost *readout*, not lost information:
  - a short re-tune brings most of it back;
  - a linear probe on the hidden states barely forgets at all.
- This matches the prediction written in the LOG before the run (GO ≈ 30%; probe forgetting much smaller than accuracy forgetting).

**Run:** `20261212-0220-server-main`.
- 109 minutes on the RTX 2080 (11–12 minutes per run), exit code 0.
- 9 runs: orders O1–O3 × seeds 0–2, learning rate 1e-5.
- Pythia-160M deduped (step143000).
- Validation splits only; no test split was read.

## What we asked
When a pretrained language model is fine-tuned on one task after another, is the forgetting of a task explained by how much later training changes the neurons that task depends on? The test is whether this beats overall change and change weighted by random maps.

## Pre-registered checks

| Check | Result | Pass? |
|---|---|---|
| **M**: primary map lesion-valid in ≥ 75% of 27 cases | Fisher-neuron (primary): 27/27. Also activation 26/27, Taylor 27/27, use 25/27. Mean accuracy drop at top 2% per layer: Fisher 20.6, activation 18.6, Taylor 16.5, use 6.6 points | yes |
| **P1**: Spearman(W, F) − Spearman(A, F) > 0, 95% cluster-bootstrap interval excluding 0 | 0.289 − 0.276 = **+0.013** [−0.025, 0.059] | no |
| **P2**: same against random-map change R | 0.289 − 0.274 = **+0.015** [−0.024, 0.062] | no |

M holds, and neither P1 nor P2 holds, so the locked verdict rule gives **NO-GO**. The other three maps give the same picture: Spearman(W, F) is 0.30–0.31 for each, against 0.28 for overall change.

## Where the forgetting is (exploratory, defined before the run)
Mean over runs for each (earlier task → later task) pair, in accuracy points on the earlier task:

| Pair | n | Forgetting F | Comes back after 25-step re-tune | Does not come back | Last-layer probe forgetting | Best-layer probe forgetting |
|---|---|---|---|---|---|---|
| AG News → Yahoo | 3 | 34.3 | 31.5 | 2.8 | −0.5 | 0.5 |
| Yahoo → AG News | 6 | 27.7 | 23.7 | 3.9 | 1.6 | 1.7 |
| Yahoo → DBpedia | 3 | 9.7 | 3.9 | 5.9 | 0.3 | 0.9 |
| Amazon → DBpedia | 3 | 5.1 | −0.5 | 5.6 | 2.7 | 1.7 |
| all other pairs (7 kinds) | 39 | 0.1–3.2 | −2.4–0.9 | 1.3–4.2 | −1.1–0.7 | 0.0–1.5 |
| **All 54 pairs** | 54 | **7.17** | **4.12** | **3.05** | 0.28 | **0.86** |

- **Forgetting is concentrated.** 10 of 54 pairs (forgetting ≥ 10 points) carry 72% of all forgetting. Nine of the ten are AG News ↔ Yahoo Answers, the two tasks that share label words ("Sports", "Business") and the "Topic:" prompt.
- **It mostly comes back.** On those 10 pairs, a 25-step re-tune on 200 of the old task's training examples restores 87% of the loss.
- **The hidden states keep the information.** Probes lose under 2 points even on the pairs that lose 28–34 points of accuracy.
- **Importance does not predict the part that stays lost either.** P1 on the part that does not come back: −0.004 [−0.042, 0.030]. P2: −0.006 [−0.041, 0.026].

## Why we think this happened
Probe accuracy *before any fine-tuning* is already close to the level after training on the task:

| Task | Accuracy before | After own task | Probe before | Probe after own task | Re-tune of the pretrained model (25 steps) |
|---|---|---|---|---|---|
| DBpedia | 62.4 | 98.2 | 97.2 | 98.4 | 93.7 |
| Amazon | 20.3 | 48.4 | 39.1 | 45.0 | 39.3 |
| Yahoo | 43.4 | 68.8 | 60.4 | 67.0 | 57.6 |
| AG News | 57.8 | 90.6 | 86.2 | 89.5 | 81.7 |

- The pretrained features already separate the classes. Fine-tuning mainly teaches the model to *say* the right label word from them.
- A later task that uses the same label words with a different meaning re-points that readout. That is forgetting at the readout, which is quickly undone and invisible to a probe. Unit-level importance maps cannot attribute it, because there is no information loss to attribute.
- This agrees with Zheng et al. 2025 ("spurious forgetting") and Luo et al. 2026. We read both in full before the run.
- **For this benchmark and model, "forgetting = overwriting important neurons" is the wrong premise.** It is the premise behind all our earlier directions.

## Limits and caveats
- **Recovery has a measurement floor.** Pairs with almost no forgetting still show 1.3–4.2 points "not coming back", because the re-tune itself moves accuracy. The 3.05-point mean "does not come back" is within this floor, so we do not claim any truly erased part.
- **Recovery partly reflects how easy relearning is.** The same 25-step re-tune from the pretrained model already reaches 82–94 on AG News and DBpedia. Recovery after forgetting beats that baseline by 3–12 points (mean 5.4). The strongest evidence that information is retained is therefore the probes, not recovery alone.
- **The best-layer probe is optimistic,** because the best layer is chosen on validation data. The last-layer probe, fixed in advance, gives the same picture (mean 0.28).
- **Four tasks per order** means a few pairs dominate. Within each task (post hoc), Spearman(W, F) and Spearman(A, F) are almost equal: DBpedia 0.42 vs 0.39, Amazon 0.52 vs 0.49, Yahoo 0.19 vs 0.19, AG 0.14 vs 0.26.
- **Single setting:** a 160M model, 4 classification tasks scored by single label tokens, one learning rate, full fine-tuning, last-token features. Larger models, generation tasks and LoRA are untested.
- **The "knowledge" in these tasks is largely pretrained,** so this benchmark cannot test whether *newly learned* knowledge is overwritten.

## What this means for the next step
1. **The spine question is answered for this benchmark:** the forgetting here is readout, not overwriting. If it holds for larger models, the "standard CL benchmark" of AG News, Yahoo, DBpedia and Amazon (used by O-LoRA, InfLoRA and Leng & Xiong) mostly measures recoverable readout loss. That is worth checking on Pythia-410M before claiming it.
2. **A test of overwriting needs tasks that teach new knowledge** (as in Zheng's synthetic biographies). Otherwise the answer is fixed by the benchmark.
3. **The x5 branch for lost alignment applies:** find where the readout loss sits (label-token output, top layers, attention vs MLP). The baselines are a short re-alignment and freezing the bottom layers.

The owner chooses between these. No new study is opened before that.
