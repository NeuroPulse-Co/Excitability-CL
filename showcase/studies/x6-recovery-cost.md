---
id: x6-recovery-cost
repo: Excitability-CL
title: When a condition comes back to a network that kept learning, what is the cheapest way to recover
  it?
workstream: W7
status: abandoned
owner:
- Dewmina Wijekoon
started: '2026-12-18'
closed: '2026-12-18'
summary: A device that keeps learning keeps meeting the same conditions again. When one comes back, it
  can restore a small stored piece of the network, replay a few stored images, relearn from a few new
  labels, or do nothing. We measure how much performance each option buys back per kilobyte, label and
  training step, how that changes with time since the condition was last seen, and what restoring does
  to everything learned since.
question: 'In a reduced ResNet-18 that keeps learning a stream of recurring Split CIFAR-100 conditions,
  with one stored head per condition, the following options are compared at matched memory budgets (3,
  12, 50, 180 and 1,100 KB per condition): - stored parameter keys (BN only, low-rank or sparse changes,
  whole stages), restored by replacing or by adding; - raw replay; - relearning from a few new labels.
  For each: what fraction of the lost accuracy does it recover, how does that depend on time since the
  condition was last seen, and how much does it damage the other conditions?'
hypothesis: "Prior work on the same network and data (how-networks-forget H6) found: - the loss lies in\
  \ the body, not the head: restoring the head ≈ 0, restoring the body 0.97–1.00; - recalibrating BN from\
  \ images ≈ 0; - a short fine-tune is the strongest cheap key. Chaudhury (arXiv 2606.02860) recovered\
  \ 92% / 71% / 50% by stitching old late stages. NSR (arXiv 2606.30067) restores stored LoRA in 1.3 steps\
  \ instead of 13.3, but on a frozen backbone, where keys cannot go stale. Nobody compares keys at matched\
  \ bytes on a backbone that keeps learning (research_notes/cost-curve-novelty.md). We expect: - BN-only\
  \ keys to recover little; - the decisive competition at 50 KB, between a low-rank change of stage 4,\
  \ about 3 replayed images per class, and\n  3-shot relearning;\n- additive keys to go stale as the gap\
  \ grows, and replace keys to stay valid but interfere. Priors (2026-12-18): - C1 (a ≤ 50 KB key recovers\
  \ ≥ 0.5): 0.55; - additive keys go stale measurably: 0.65; - replay wins at 50 KB: 0.35; a stored-delta\
  \ key wins: 0.35; relearning wins: 0.3."
success_criterion: "DRAFT, for owner approval.\nSetting (part A; part B below): - Reduced ResNet-18 (width\
  \ 20 or 32, fixed in calibration), random init, shared BN, one 5-way head per condition,\n  stored after\
  \ each visit.\n- Split CIFAR-100 as 20 conditions of 5 classes. Per class: 400 training images and 100\
  \ validation images, so 500\n  validation images per condition. The test split is not used.\n- Stream:\
  \ 100 segments; each segment trains one condition for a fixed number of SGD steps (set in calibration).\n\
  \  In each seed, 16 conditions recur with random gaps, and 4, rotated across seeds, never appear.\n\
  - Weight decay: 0 and 5e-4 as two arms.\nKeys. At the end of each visit to condition A, the stream stores\
  \ one key of each type below. The type is serialised, and its real size is asserted against its budget.\
  \ - none: A's stored head only. - replace keys (put stored values back): stage-4 BN; all BN; full stage\
  \ 4; full body (upper bound). - additive keys (add the change Δ = weights after the visit − weights\
  \ before it):\n  - BN Δ;\n  - low-rank Δ, ranks 4 and 8, of stage 4 and of the whole body;\n  - sparse\
  \ Δ (top 1% and 5% of the body);\n  - all quantised to int8.\n- repaired key: the best additive key\
  \ at 50 KB, plus 10 steps on 3 labelled images per class. - replay: B/3,072 stored images of A, with\
  \ labels, chosen at random at the end of the visit; k fine-tuning\n  steps, k ∈ {10, 30, 100}.\n- relearn:\
  \ n new labelled images per class (n ∈ {3, 5, 20}), k steps, 0 stored bytes. - pooled-feature replay:\
  \ a cheap negative reference.\nMeasurement: - Every 5 segments, each seen condition A is scored on a\
  \ copy of the network with each key. - Recovery R_key(A, g) = (acc_key − acc_none) / (acc_end_of_visit\
  \ − acc_none), where acc_none uses A's stored\n  head on the current body, g is the gap in segments,\
  \ and acc_end_of_visit is A's accuracy at the end of its last\n  visit.\n- Only (A, g) pairs with lost\
  \ accuracy ≥ 0.2 are scored; the others are reported. - Interference I_key = the mean change in the\
  \ other seen conditions' accuracy (their stored heads) after A's key\n  is applied.\n- Learning-based\
  \ keys (replay, relearn) are also run on never-seen conditions, to separate memory from generic\n  learning.\n\
  - 95% percentile bootstrap over confirmation seeds, 10,000 resamples, on ratios of means.\nChecks, at\
  \ medium gaps (5 to 10 segments since last seen): - C1 (cheap keys exist): at the 50 KB budget, the\
  \ best stored key (replace, additive or replay) has mean R ≥ 0.5,\n  95% CI lower bound > 0.3, and exceeds\
  \ its wrong-key control by ≥ 0.2.\n- C2 (the curve has a shape that changes a decision): at 50 KB, the\
  \ best key family (stored parameters, replay,\n  or relearning at equal labels) beats the next one by\
  \ ≥ 0.1, with the CI of the difference excluding 0.\n\nOutcome classes, preregistered and not exclusive\
  \ (each maps to a next step in H-retrieval.md, 'Where each outcome leads'): - A, compact and lasting:\
  \ the best stored-parameter key at ≤ 50 KB has R ≥ 0.6, and its R at gaps 15–20 is ≥ 0.8\n  × its R\
  \ at gaps 1–3.\n- B, stale but repairable: an additive key's R at gaps 15–20 is < 0.8 × its R at gaps\
  \ 1–3, but the repaired key\n  has R ≥ 0.6.\n- C, replay wins: replay beats the best stored-parameter\
  \ key at 50 KB by ≥ 0.1 (CI excludes 0). - D, relearning wins: relearning with n = 3, k = 30 (0 bytes)\
  \ is within 0.05 of, or above, the best stored key at\n  50 KB.\n- E, nothing cheap: no key under 1.1\
  \ MB reaches R ≥ 0.4.\nReported, not gated: - the full curves (R against budget, by gap); - interference\
  \ by key; - the never-seen comparisons; - weight-decay arms; - INT8 vs fp16 for the best key; - FLOPs\
  \ and wall-clock per key.\nVerdict: - positive: C1 and C2 hold in both weight-decay arms; - negative:\
  \ C1's CI upper bound < 0.3 in both arms; - inconclusive: anything else. The outcome classes are reported\
  \ in every case.\nPart B (real recurrence, after part A): - The same keys and checks on CORe50 (objects\
  \ in recurring sessions; frames downscaled), with latent replay\n  added.\n- Its constants are set in\
  \ a logged amendment before its own stage 0."
criterion: pre_registered
verdict: "ABANDONED AT STAGE 0, with no confirmatory verdict. The wrong-key control failed in both arms.\
  \ The cause is a key design flaw: an additive key re-adds the visit's change, which the network already\
  \ contains, so it cannot undo later learning (R about 0 even at gaps 1-3). The owner chose to close\
  \ instead of amending, because the obvious fix (a fixed anchor plus a compressed snapshot) is known\
  \ work (task vectors, delta compression) with a predictable result. Exploratory findings (calibration\
  \ seeds 700-702, both weight-decay arms agree; see FINDINGS.md): - at about 50 KB per condition, only\
  \ stored examples plus gradient steps recover lost accuracy (relearn 3 per\n  class R about 0.4, replay\
  \ of 16 images about 0.33);\n- a stored key adds nothing to repair steps; - BN keys hurt (R -0.5 to\
  \ -0.85); - only the full body (1.09 MB) restores everything (R 1.00); - recovery does not fade with\
  \ time since the last visit; - seen conditions relearn to 0.69 against 0.48-0.50 for never-seen ones\
  \ (hidden memory, stable over gaps)."
runs:
- id: 20261218-2055-server-stage0
  started: '2026-12-18T20:55:16+05:30'
  host: server
  seed: null
  commit: a1eb4f8
  exit_code: 0
  backfilled: false
code_url: https://github.com/NeuroPulse-Co/Excitability-CL/tree/main/studies/x6-recovery-cost
---

<!-- Generated by record.py promote from studies/x6-recovery-cost/study.yaml and FINDINGS.md. Edit those files, not this one. -->

# x6-recovery-cost: findings (abandoned at stage 0)

**Status:** abandoned at stage 0 on 2026-12-18. No confirmation run was made. Every number below comes from the stage-0
pilot (calibration seeds 700–702, run `20261218-2055-server-stage0`). The numbers are exploratory and are not a
verdict. Rebuild the tables with `python design/x6_summary.py runs/20261218-2055-server-stage0`.

## Question
A network keeps learning, and a condition (a 5-class task) comes back. What is the cheapest way to recover the
accuracy it lost? The options, matched on stored bytes, were:
- a stored piece of the network (a key);
- replaying stored images;
- relearning from a few labelled images;
- doing nothing.

## Setting
- Reduced ResNet-18 at width 20 (1.09 M body parameters), with shared batch normalisation and one head per condition.
- CIFAR-100: 20 conditions of 5 classes. 16 are seen, 4 are held out as never-seen controls (rotating by seed).
- A stream of 100 segments with random recurrence. Calibration chose 150 steps per visit and lr 0.01.
- Measurement every 5 segments from segment 20, on every seen condition that had lost at least 0.2 accuracy.
- Recovery R = (accuracy with the method − accuracy doing nothing) / (accuracy at the end of the last visit − accuracy
  doing nothing).

## Why stage 0 failed
The wrong-key control (limit |R| ≤ 0.15) failed in both arms, with R between −0.02 and −0.85.

The cause is in the design, not the code. An additive key stores the visit's change Δ_A = weights after the visit −
weights before it. When condition A returns, the network already contains Δ_A plus everything learned since. Adding
Δ_A again cannot undo the later changes, so R is about 0 even one segment later.

The obvious fix is to store each key as the difference from a fixed anchor, so that restoring means anchor +
compressed(snapshot − anchor). That is known work (task vectors, BitDelta, DeltaZip), and its outcome is predictable:
somewhere between relearning at 50 KB and the full body at 1.09 MB. The owner closed the study instead of amending
it.

All other stage-0 checks passed:
- forgetting: 0.57 of gap 5–10 pairs lost ≥ 0.2;
- random delta: R ≈ 0;
- planted memory: R = 1.00;
- byte audit;
- timing: 8.9 h projected for the 20 confirmation runs;
- power: 10 seeds per arm.

## Exploratory results
Mean R by gap since the last visit. Each cell is weight decay 0 / 5e-4. There are 403 / 509 scored pairs over
3 seeds; the seed-to-seed sd of the leader-vs-second difference is 0.04.

| method | bytes | gap 1–3 | 4–9 | 10–19 | 20+ |
|---|---|---|---|---|---|
| replace full body | 1.09 MB | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| replace stage 4 (75% of parameters) | 1.09 MB tier | 0.31 / 0.27 | 0.31 / 0.29 | 0.32 / 0.27 | 0.25 / 0.11 |
| replace all BN | 6 KB | −0.51 / −0.83 | −0.77 / −0.78 | −0.74 / −0.85 | −0.79 / −0.80 |
| additive low-rank r8, stage 4 | 50 KB | 0.06 / −0.08 | 0.02 / −0.02 | 0.02 / −0.01 | −0.03 / −0.01 |
| additive sparse | 50 KB | −0.05 / −0.08 | −0.04 / −0.04 | −0.04 / −0.06 | −0.03 / −0.06 |
| replay, 16 images, 30 steps | 50 KB | 0.38 / 0.37 | 0.33 / 0.33 | 0.30 / 0.33 | 0.31 / 0.29 |
| relearn, 3 labelled per class, 30 steps | about 46 KB | 0.44 / 0.39 | 0.38 / 0.39 | 0.41 / 0.38 | 0.44 / 0.42 |
| relearn, 5 per class | about 77 KB | 0.53 / 0.50 | 0.48 / 0.48 | 0.51 / 0.48 | 0.54 / 0.52 |
| relearn, 20 per class | about 300 KB | 0.71 / 0.70 | 0.66 / 0.66 | 0.67 / 0.66 | 0.68 / 0.68 |
| additive low-rank r4 body + 10 repair steps | 50 KB | 0.40 / 0.32 | 0.40 / 0.37 | 0.40 / 0.37 | 0.38 / 0.36 |

1. **At about 50 KB, stored examples plus a few gradient steps beat every stored parameter key.** Adding a key before
   the repair steps adds nothing.
2. **Partial restores fail:**
   - stage 4 holds 75% of the parameters but gives back about 0.3;
   - old BN values hurt, because they do not fit the current convolution weights;
   - only the whole body gives everything back.

   The memory is spread across the body, and a piece only works together with its matching rest.
3. **No staleness.** Recovery does not fade with gap. The exception is the stage-4 replace key with weight decay at
   gaps 20+.
4. **Hidden memory exists and is stable.** With 5 labelled images per class and 30 steps, seen conditions reach 0.69
   and never-seen conditions 0.50 / 0.48.
   - Caveats: never-seen conditions are different classes, and seen values average scored pairs only.
   - how-networks-forget saw their relearning advantage fall from 0.68 to 0.32 over lags 1–5. The difference in
     setting is unexplained.

## Not done
- Per-method FLOPs and wall-clock were planned but not implemented. FLOPs follow from step counts. Device latency
  needs a separate benchmark.
- Part B (CORe50) was not run.
