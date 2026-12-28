---
id: x5-cnn-use-trace
repo: Excitability-CL
title: Does an importance measure's lesion validity predict how well it protects against forgetting? (CNN,
  Split CIFAR-100)
workstream: W7
status: closed-negative
owner:
- Dewmina Wijekoon
started: '2026-12-15'
closed: '2026-12-18'
summary: Continual-learning methods protect the units they think are important, but almost none check
  that the importance is causally right. We test, in a convolutional network, whether a set of channels
  whose silencing hurts a task more is also a set whose protection stops that task being forgotten more,
  across six importance measures including our use trace. A second stage checks the best measures over
  a 20-task stream against the standard methods.
question: 'In a reduced ResNet-18 learning Split CIFAR-100 task by task: (A) across sets of channels chosen
  by different importance measures and at random, does a set''s lesion damage predict the protection that
  freezing it gives? (B) Over 20 tasks, does freezing by the best measures beat random selection and stay
  competitive with EWC, SI, NPC and PackNet; and where does the use trace rank?'
hypothesis: 'Prior: x1 and x2 found the use trace lesion-valid in MLPs; diagnostic 1 found use, Taylor
  and activation all far above random in this CNN (top-10% lesion drops 31-36 against 18); diagnostic
  2 found hard freezing by use trace cut 2-task forgetting from 15.6 to 5.6 against 9.0 for random channels.
  We expect a positive but imperfect link between lesion damage and protection (our prior of 2026-12-17:
  about 35% strong, 35% partial, 30% absent). Lesion damage need not predict later outcomes ("Is Oracle
  Pruning the True Oracle?", 2024), so a null is plausible. No published work relates the two across measures
  (knowledge-base/research_notes/ lesion-vs-protection-novelty.md); AGS-CL lesion-tests one measure only.
  We do not expect the use trace to beat Taylor clearly.'
success_criterion: "DRAFT, for owner approval.\nCommon setting. Split CIFAR-100, main split of 20 tasks\
  \ x 5 classes (class order seed 20261215), task-incremental: one 5-way head per task, task identity\
  \ given at test. Reduced ResNet-18 (20 base channels, as in GEM/A-GEM), shared batch normalisation.\
  \ SGD, lr 0.03, momentum 0.9, batch 64, 10 epochs per task, fast crop/flip augmentation (as in diagnostic\
  \ 2). 50 training images per class are held out as validation; every number below is validation accuracy\
  \ unless marked test. The test split is read once, after stage B confirmation, for ACC only. Units are\
  \ output channels of conv layers. Sets are chosen per layer (top b% of each layer's channels), so a\
  \ budget b freezes the same fraction of parameters in every layer for every measure.\nImportance measures,\
  \ all computed per channel on the task being protected: - use: sum over its training steps of firing\
  \ rate x mean|dL/dh| (x1's trace) - taylor: sum over its training steps of mean|h x dL/dh| (NPC's signal)\
  \ - act: sum over its training steps of mean ReLU output (AGS-CL's signal) - fisher: sum over its training\
  \ steps of the summed squared gradients of the channel's incoming weights - magnitude: L1 norm of the\
  \ channel's incoming weights at the end of the task (PackNet's signal, channel level) - oracle: increase\
  \ in validation loss when that single channel is mean-ablated (the lesion target itself) - random\n\
  All measures, including the oracle, use the task's training images only; validation images are used\
  \ only to score lesion damage, forgetting and accuracy.\nLesion: a set is mean-ablated (each channel\
  \ replaced by its mean activation over the task's training images, BN in eval mode); lesion damage L(S)\
  \ = drop in that task's validation accuracy. Zero-ablation is reported as secondary.\nLeak control (applies\
  \ to every arm that freezes anything). These remove every way a frozen value can move other than the\
  \ one a design measures on purpose: - Frozen parameters (conv weights, BN affine, old heads) are copied\
  \ back from a snapshot after every optimiser\n  step, so momentum, weight decay or numerical drift cannot\
  \ move them. Weight decay is 0. A new optimiser is\n  created for each task.\n- Frozen channels' BN\
  \ running statistics are fixed: in training, those channels are normalised with their stored\n  statistics,\
  \ which are never updated.\n- Each run asserts, after every later task, that all frozen tensors are\
  \ bit-identical to their snapshot. A run that\n  fails the assertion is a bug, not a result; it is fixed\
  \ and rerun.\n\nPartial freeze (stage A): the set's incoming conv weights, BN affine and statistics,\
  \ and outgoing weights into the next layer are frozen with the leak control above. The set still receives\
  \ input from channels that keep learning, and the old head still reads those channels. That remaining\
  \ change is the forgetting stage A measures; it is the same mechanism for every measure. Check: freezing\
  \ every channel (the \"all\" arm) must give forgetting below 0.1.\nIsolation (stage B, leak-free by\
  \ construction, PackNet-style at channel level): - Ownership. Each channel is free or owned by one task.\
  \ Channels joined by an identity shortcut share one owner\n  (in the reduced ResNet-18: the stem and\
  \ the two block outputs of stage 1 form one group; the two block outputs of\n  each later stage form\
  \ one group; each block's internal channels form their own group). Scores for a group are the\n  sum\
  \ over its layers of each layer's scores divided by that layer's mean.\n- Training task t: free channels\
  \ and channels owned by earlier tasks are active. A weight is frozen once both of\n  its endpoints are\
  \ owned by tasks before t; every other weight trains. Each task has its own BN statistics and\n  affine\
  \ parameters (per-task BN), initialised from the previous task's.\n- End of task t: the measure (scored\
  \ during task t) picks 1/(T-t+1) of each group's still-free channels (an equal\n  share, 1/T of every\
  \ group, for each task); they become owned by t. Then 2 epochs of retraining with every channel\n  not\
  \ owned by tasks <= t masked to zero.\n- Inference for task s: every channel not owned by tasks <= s\
  \ is masked to zero, with task s's BN and head. - Check: after each later task, task s's logits on 256\
  \ fixed validation images must match those stored at the end\n  of task s (max difference <= 1e-4, identical\
  \ predictions); otherwise the run is a bug. Forgetting is then zero by\n  construction, and arms differ\
  \ in accuracy and remaining capacity.\n\nSTAGE A: set-level study, 2 tasks. Task pairs (1,2) and (3,4)\
  \ of the main split; seeds 42-46. For each (pair, seed): train task 1; compute all measures; build sets\
  \ at budgets b in {10, 30, 50}%: the top set of each of the 6 non-random measures (18 sets) plus 20\
  \ random sets per budget (60 sets). For every set S, measure L(S) on the trained network, then train\
  \ task 2 with S frozen and measure the forgetting of task 1. Protection P(S) = forgetting with no freeze\
  \ minus forgetting with S frozen (same pair, seed and task-2 data order). A timing run fixes the cost\
  \ first; if stage A would exceed 10 GPU-hours, random sets per budget drop to 10, then pair (3,4) drops,\
  \ in that order, before any result is seen.\n- A1 (headline), lesion predicts protection: within each\
  \ (pair, seed, budget), Spearman rho between L(S) and P(S)\n  over all 26 sets. Average over budgets\
  \ and pairs per seed; 95% CI by t-distribution over the 5 seeds.\n  STRONG if the CI's lower end is\
  \ above 0.3; ABSENT if its upper end is below 0.3; PARTIAL otherwise.\n- A2, measures beat random: at\
  \ b = 30%, for each of the five non-oracle measures, P of its top set minus the mean\n  P of the random\
  \ sets, averaged over the pairs per seed (n = 5 seeds); one-sided paired t-test, Holm-corrected\n  over\
  \ the five measures at alpha 0.05. Passes if at least one measure survives. (Testing a \"best\" measure\n\
  \  picked from the same data would inflate the result.) If A2 fails, stage B is not run (the measure\
  \ does not\n  matter here) and the study closes on stage A. The two measures carried to stage B are\
  \ the two with the highest\n  mean P at b = 30% among those that survive (or the single survivor plus\
  \ the next highest mean P).\n- Reported, not in the verdict: measure-level ranking by mean L and by\
  \ mean P; oracle versus the best other\n  measure; the use trace's rank; zero-ablation version of A1.\n\
  \nSTAGE B: 20-task stream (run only if A2 passes). Arms: - SGD - EWC - SI - NPC (Paik et al. 2020, soft,\
  \ per channel) - PackNet (weight magnitude, weight level, the same isolation rules at weight level:\
  \ equal share 1/(T-t+1) of the\n  free weights per task, 2 retraining epochs, masked inference, per-task\
  \ BN, the same logit check)\n- isolation by the two best non-oracle measures from stage A's A1/A2 ranking\
  \ - isolation by random - isolation by use, if not already among the two best - soft gate by use trace:\
  \ gradient x exp(-u/kappa), no decay Soft arms (SGD, EWC, SI, NPC, soft gate) freeze nothing, so their\
  \ forgetting is the result; their BN mode (shared or per-task) is part of their tuning space. Tuning:\
  \ 12 random configurations per method on tasks 1-5 of the main split, seeds 0-1, validation only; the\
  \ same budget for every method (isolation arms tune learning rate only). Confirmation: seeds 42-46 on\
  \ the main split, and seeds 42-44 on the held-out split (10 tasks x 10 classes, class order seed 20261216).\
  \ Metrics: ACC (mean final accuracy), forgetting (best minus final, tasks 1 to T-1), plasticity (accuracy\
  \ right after each task), free channels left at the end, the full accuracy matrix.\n- B1, measure beats\
  \ random over a stream: ACC of isolation by the best stage-A measure minus isolation by random,\n  paired\
  \ by seed, CI excludes zero, on the main split; same sign on the held-out split.\n- B2, competitive:\
  \ lower end of the CI of (best isolation arm's ACC minus the best of EWC, SI, NPC and PackNet) is\n\
  \  above -1.0 on the main split.\n- Reported, not in the verdict: the use trace's rank among isolation\
  \ measures; soft-gate plasticity against SGD\n  (capacity); a class-incremental readout (each test image\
  \ goes to the most confident head; exploratory).\n\nStopping rule (owner's decision, 2026-12-17): if\
  \ A2 fails, stage B is not run.\nVerdict rules: - GO (closed-positive): A1 STRONG, A2 and B1 pass. Lesion\
  \ validity predicts protection, and the measure that best\n  passes it protects best over a stream.\n\
  - NARROW (closed-positive, narrowed): A1 STRONG or PARTIAL with A2 passing, and at least one of B1/B2\
  \ failing; or\n  A1 PARTIAL with A2 and B1 passing.\n- NO-GO (closed-negative): A1 ABSENT, or A2 fails.\
  \ - Any other combination: closed-inconclusive. B2 decides only how the result is described (competitive\
  \ or not), not the verdict. x5's verdict does not change the design of d1 (Edge-CL), by the owner's\
  \ decision of 2026-12-15."
criterion: pre_registered
verdict: 'NO-GO (stage A; stage B not run by the stopping rule). Lesion validity does not predict protection:
  within-budget Spearman between a set''s lesion damage and the forgetting its freeze prevents is 0.013
  (95% CI -0.099 to 0.126), so A1 is ABSENT. No measure protects task A better than random channel sets
  at a 30% freeze: differences of +0.9 to +2.0 points with intervals well across zero, none surviving
  Holm, so A2 fails. Leak control held exactly (freezing everything gives 0.0 forgetting). The design
  saturates at 30% and 50% (almost every set, random included, drives task A to chance), but at 10%, where
  the measures are clearly lesion-valid (31-36 points of damage against 21.8 for random), the lesion-protection
  correlation is still only 0.17, and A2 fails regardless. A2 is underpowered: every measure''s mean is
  above random at every budget (+0.3 to +2.9), but with 250 validation images per task (±3.0 points per
  accuracy) the design could only detect advantages of about 5 points; A2''s failure means not detected,
  not absent. Frozen-set size has a large, clear effect (about 2, 5.5 and 10 points of protection at 10,
  30 and 50%).'
key_results:
- label: 'A1: Spearman(lesion damage, protection) within budget, mean over seeds'
  value: 0.013
  unit: rho
  split: val
  n_seeds: 5
  ci95:
  - -0.099
  - 0.126
- label: 'A2: protection at 30% freeze, best measure (fisher) minus random sets'
  value: 1.96
  unit: accuracy points
  split: val
  n_seeds: 5
  ci95:
  - -3.81
  - 7.72
- label: 'A2: protection at 30% freeze, use trace minus random sets'
  value: 1.36
  unit: accuracy points
  split: val
  n_seeds: 5
  ci95:
  - -2.87
  - 5.59
- label: Lesion damage at 10% removal, use trace's top set
  value: 31.8
  unit: accuracy points
  split: val
  n_seeds: 5
  compare:
    label: random 10% sets
    value: 21.8
runs:
- id: 20261215-2017-intellisense08-EWISPro9900G-diag
  started: '2026-12-15T20:17:58+05:30'
  host: intellisense08-EWISPro9900G
  seed: null
  commit: 415c2c4
  exit_code: 0
  backfilled: false
- id: 20261215-2038-intellisense08-EWISPro9900G-diag2
  started: '2026-12-15T20:38:45+05:30'
  host: intellisense08-EWISPro9900G
  seed: null
  commit: 42669c9
  exit_code: 0
  backfilled: false
- id: 20261217-2113-intellisense08-EWISPro9900G-stageA
  started: '2026-12-17T21:13:38+05:30'
  host: intellisense08-EWISPro9900G
  seed: null
  commit: c2294fe
  exit_code: 0
  backfilled: false
code_url: https://github.com/NeuroPulse-Co/Excitability-CL/tree/main/studies/x5-cnn-use-trace
---

<!-- Generated by record.py promote from studies/x5-cnn-use-trace/study.yaml and FINDINGS.md. Edit those files, not this one. -->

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
