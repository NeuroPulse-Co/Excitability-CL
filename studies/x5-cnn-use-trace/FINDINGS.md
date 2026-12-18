# x5-cnn-use-trace: findings

**Verdict: NO-GO (closed-negative), 2026-12-18.**
- **Clear negative (A1):** how well a measure finds the channels whose loss hurts a task does not predict how well
  freezing those channels protects the task.
- **Underpowered negative (A2):** no importance measure was *shown* to protect better than random channels of the
  same number. All measures' means are above random at every budget (18 of 18 comparisons, +0.3 to +2.9 points),
  but each accuracy is measured on 250 validation images (±3.0 points), so the design could only detect advantages
  of about 5 points or more. Detecting the observed ~2-point advantage would need about 30–50 seeds or larger
  evaluation sets.
- Stage B (the 20-task stream) was not run, by the pre-registered stopping rule.

Run: `20261217-2113-intellisense08-EWISPro9900G-stageA`.
- 10 (task pair, seed) blocks; RTX 2080, 21:13 to 23:32 on 17 Dec.
- Exit code 0; commit c2294fe; clean tree.

All numbers are validation accuracy, seeds 42–46, with 95% t-intervals over seeds. The test split has not been read.

## What we asked
Continual-learning methods protect the units they score as important, but rarely check that the score is causally
right. In a reduced ResNet-18 (shared BN) on Split CIFAR-100 (5 classes per task), we trained task A, scored its
channels with six measures (use trace, Taylor, activation, Fisher, magnitude, and a lesion oracle) plus random sets,
and measured two things on the same channel sets at 10%, 30% and 50% of channels:
- **lesion damage:** the drop in task A accuracy when the set is mean-ablated;
- **protection:** how much forgetting of task A, while training task B, is prevented by freezing the set (leak-
  controlled).

## Pre-registered checks

| Check | Result | Pass? |
|---|---|---|
| A1: Spearman(lesion, protection) within budget; STRONG if the CI's lower end > 0.3, ABSENT if its upper end < 0.3 | 0.013 [−0.099, 0.126] | ABSENT |
| A2: at 30%, some measure's top set protects more than random (one-sided, Holm over 5 measures) | best: fisher +1.96 [−3.81, 7.72], p 0.20 | no |
| Leak check: freezing all channels leaves zero forgetting | 0.0 in all 10 blocks | yes |

A1 is ABSENT and A2 fails, so the locked rule gives **NO-GO**. Stage B is not run.

## Lesion damage and protection by measure (means over 10 blocks)

| Measure | Lesion 10% | Protection 10% | Lesion 30% | Protection 30% | Lesion 50% | Protection 50% |
|---|---|---|---|---|---|---|
| act | 35.8 | 2.84 | 46.0 | 5.44 | 46.1 | 10.44 |
| fisher | 32.4 | 2.56 | 45.9 | **6.52** | 45.8 | **11.40** |
| magnitude | 31.2 | 2.16 | 46.1 | 5.80 | 46.1 | 10.96 |
| oracle | 33.4 | 2.44 | 44.2 | 5.60 | 46.1 | 9.36 |
| taylor | 33.5 | 2.24 | 45.0 | 6.32 | 46.1 | 9.00 |
| use | 31.8 | 1.48 | 45.3 | 5.92 | 46.1 | 9.40 |
| random | 21.8 | 1.19 | 44.8 | 4.56 | 46.1 | 8.48 |

Context: task A accuracy is 66.1 (chance 20); forgetting with no freeze is 20.2.

## Why we think it failed
- **How many channels are frozen matters much more than which, as far as this design can tell.** Every measure,
  random included, prevents about 2, 5.5 and 10 points of forgetting at 10%, 30% and 50%. The 1–3 point edge of the
  measures over random is consistent in direction but smaller than the measurement noise (250 validation images
  per task, ±3.0 points per accuracy; random sets of equal size differ by about 3 points). Fisher's 95% interval at
  30%, [−3.8, +7.7], excludes neither no advantage nor a sizeable one.
- **The measures are lesion-valid, but that does not carry over to protection.** At 10%, the measures' sets do
  31–36 points of damage against random's 21.8. Yet the lesion oracle, which by construction picks the most damaging
  sets, protects fifth best of six. This is the failure mode warned about in "Is Oracle Pruning the True Oracle?"
  (2024): a lesion's immediate damage need not predict a later outcome.
- **Forgetting does not live only in the frozen set.** Even at a 50% freeze, half of the 20-point forgetting remains.
  The free channels still change what the frozen ones receive and how the old head reads them, so protecting the
  "important" channels leaves the route through the rest unprotected.

## Limits and a design artefact
- **Ceiling at 30% and 50%.** Almost every set drives task A to chance (≈ 46 points of damage against 46.1
  available), so lesion damage hardly varies and A1 is computed on near-constant values (8 constant cells, scored as
  0). At 10%, the only unsaturated budget, the descriptive correlation is 0.174 [0.009, 0.340], which would be
  PARTIAL. A2 fails regardless, so the verdict holds under every variant (dropping constant cells: 0.028).
- One architecture, one dataset, two task pairs, and a partial (leak-controlled, not leak-free) freeze. The
  leak-free channel isolation designed for stage B was not run.
- **Low power for A2.** 250 validation images per task (±3.0 points per accuracy) and 5 seeds. At the observed
  effect (+1.96, seed-level SD 4.65), passing the registered test would need about 30–50 seeds. A2's failure means
  "not detected", not "absent".

## What this means
- Lesion validity is not the property that makes a measure good for protection (A1, clear).
- Whether importance-based selection beats random selection for protection in this CNN is unresolved: a small
  advantage (~1–3 points) is suggested but not shown. Protecting the use-trace's channels is at best a small lever
  compared with how much is frozen.
- A follow-up that could settle A2 needs lower budgets (2/5/10%, to avoid the ceiling), larger evaluation sets, and
  more seeds; the leak-free isolation already written for stage B could be reused. Parked, not opened.
- "Validate importance by lesion before protecting with it" is not a sufficient check: lesion validity and
  protection value come apart.
- The direction is to be discussed with the owner now that the study has closed. x5 does not change d1 (Edge-CL),
  by the owner's decision of 2026-12-15.
