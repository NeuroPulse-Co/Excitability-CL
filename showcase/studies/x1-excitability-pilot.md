---
id: x1-excitability-pilot
repo: Excitability-CL
title: Can one excitability state per unit allocate, link, protect and keep learning?
workstream: W7
status: closed-inconclusive
owner:
- Dewmina Wijekoon
started: '2026-12-09'
closed: '2026-12-10'
summary: Brains recruit their most excitable neurons when they store a new memory, and that excitability
  lingers, so memories learned close together share neurons. We give every unit of a deep network a self-regulating
  excitability, plus a slow trace of how much the unit has been used, and test whether these two variables
  alone let the network keep learning over a long stream of tasks, remember old tasks, and reuse recent
  units for related tasks. It needs no task labels, masks, resets or weight penalties.
question: Does a per-unit excitability mechanism (EXC) that is never trained by gradient, combining a
  homeostatic threshold, a slow use trace that lowers plasticity, and a transient excitability boost after
  learning, match the best plasticity methods on a long task stream while forgetting less? And does its
  transient boost link related tasks?
hypothesis: A firing-rate thermostat alone keeps units plastic but forgets (Load Balancing Neurons, arXiv:2611.32691).
  A utility trace alone protects and perturbs, but has no forward-pass allocation (UPGD, ICLR 2024). The
  brain separates the two jobs. Excitability decides which neurons are recruited, and stable, heavily
  used neurons stop changing (Delamare et al. 2024; Climer et al. 2025). If EXC lets homeostasis act only
  on units that are still plastic, new tasks should be pushed onto under-used units, which keeps plasticity,
  and used units should be protected, which reduces forgetting. A transient boost should make the next
  task reuse the units the previous task just shaped. That helps when the two tasks are related, and hurts
  nothing when they are not.
success_criterion: "Written on 2026-12-09, before any EXC code or result exists.\nMethod (EXC). In every\
  \ hidden layer, unit j computes h_j = relu(z_j + e_j + a_j). z_j is the pre-activation (after batch\
  \ normalisation where present). e_j is a homeostatic threshold, and a_j is a transient boost. Three\
  \ state variables are updated outside of gradient descent: (1) Use trace u_j. It is a slow running average\
  \ of the unit's firing rate times the magnitude of its backpropagated gradient, accumulated without\
  \ decay. It sets the plasticity p_j = exp(−u_j/κ), which scales the gradient of every weight entering\
  \ unit j. (2) Homeostatic threshold e_j. After each batch it changes by η_e · p_j · (ρ* − r̄_j), where\
  \ r̄_j is a running firing rate and ρ* is a target rate. Plastic units are therefore kept responsive,\
  \ and protected units keep their threshold. (3) Transient boost a_j. It is set to β · (normalised recent\
  \ gradient magnitude), and decays with time constant τ_link batches. The hyperparameters (κ, η_e, ρ*,\
  \ β, τ_link, learning rate) are tuned for every method by the same random search (40 configurations),\
  \ on tuning seeds 0 and 1, using validation data only.\nPart A, long stream. Permuted MNIST with 100\
  \ tasks. Each task makes one pass over 10,000 images drawn from a 50,000- image training split, with\
  \ batch size 32. A multilayer perceptron (784-1000-1000-10, ReLU) with one shared output head; no task\
  \ labels are given to any method. Evaluation uses a 10,000-image validation split held out from the\
  \ MNIST training set, re-permuted per task. Seeds 42 to 46. Metrics: - Plasticity P, the mean accuracy\
  \ on the current task at the end of that task, over tasks 81 to 100. - Retention R, the mean accuracy\
  \ over all 100 tasks after the last task. Baselines (each with the same tuning budget): - plain SGD\
  \ - Load Balancing Neurons (LBN; Algorithm 1 of arXiv:2611.32691) - UPGD (official code) - continual\
  \ backpropagation (CBP; official code) - EWC Ablations of EXC: - without the use trace (p_j = 1; this\
  \ is close to LBN plus a boost) - without homeostasis (η_e = 0) - without the boost (β = 0)\n(A1) Plasticity,\
  \ non-inferiority: EXC's P is at least the best of LBN and CBP minus 1.0 accuracy point, as a mean over\
  \ seeds 42 to 46. (A2) Retention: EXC's R is higher than both LBN's and UPGD's. The 95% confidence interval\
  \ of the paired difference (paired by seed, t-distribution, 5 seeds) must exclude zero for each of the\
  \ two comparisons. (A3) Mechanism: EXC beats the ablation without the use trace on R, with a 95% CI\
  \ of the paired difference that excludes zero. Otherwise the protection does not come from the use trace.\
  \ (A4) Validity by lesion: at the end of task 50, silencing the 10% of units whose use trace grew most\
  \ during task 50 lowers task-50 accuracy more than silencing a random 10% of units (mean of 20 random\
  \ draws). This must hold on every seed.\nPart B, linking. Split CIFAR-100 two-task pairs built from\
  \ the 20 superclasses. Each task is a 5-way problem over the 5 classes of one superclass, with its own\
  \ output head, trained for 10 epochs on 2,000 images (2,250 train images minus a 250-image validation\
  \ split). Pairs: - Related, fixed in advance: vehicles 1 → vehicles 2; large carnivores → large omnivores\
  \ and herbivores; medium\n  mammals → small mammals; insects → non-insect invertebrates.\n- Unrelated,\
  \ fixed in advance: vehicles 1 → insects; flowers → large man-made outdoor things; fish → household\n\
  \  furniture; people → trees.\nNetwork: reduced ResNet-18 (20 base channels), as used in GEM and A-GEM;\
  \ units are channels. Seeds 42 to 46. Metrics: - Forward transfer (FWT): the second task's validation\
  \ accuracy minus that of the same network trained on the\n  second task alone, from scratch, with the\
  \ same budget.\n- Forgetting: the first task's accuracy drop. Comparisons: - EXC - EXC without the boost\
  \ (no link) - EXC with a random-overlap control: the same boost total, given to randomly chosen units\
  \ - fine-tuning - EWC - UPGD - HAT (task-aware isolation baseline) (B1) Linking: on the four related\
  \ pairs together (20 pair-seed values), EXC's FWT exceeds both the no-link ablation and the random-overlap\
  \ control, with 95% CIs of the paired differences that exclude zero. (B2) No harm: on the four unrelated\
  \ pairs together, EXC's forgetting of the first task is not more than 1.0 point worse than the no-link\
  \ ablation (upper end of the 95% CI of the paired difference below 1.0).\nVerdict rules: - GO (closed-positive)\
  \ if A1, A2, A3, B1 and B2 all hold. Then go on to class-incremental learning on frozen\n  vision-transformer\
  \ features and a small language-model demo.\n- NARROW if A1 to A3 hold but B1 fails: the paper claims\
  \ allocation and protection only, and linking is dropped. - NARROW if B1 and B2 hold but A2 fails: we\
  \ claim a linking mechanism on top of plasticity methods. - NO-GO (closed-negative) if A2 and B1 both\
  \ fail. Then H-excitability is closed, and we move to H-stc-uncertainty\n  in the knowledge base.\n\
  - A4 must hold for any positive claim about mechanism. If A4 fails, the results are reported as performance\
  \ only. Exploratory only, not part of the verdict: - MESU, if official code runs - a 20-task Split CIFAR-100\
  \ stream - effective rank and dead-unit counts over the stream - the test split, read once for the final\
  \ configuration."
criterion: pre_registered
verdict: 'INCONCLUSIVE: the outcome matches none of the pre-registered verdict rules. On the long permuted-MNIST
  stream, EXC retains far more than Load Balancing Neurons (+16.9 points) and UPGD (+10.9). Removing the
  use trace costs 19.8 points of retention, and silencing the units the trace marked costs about 80 points
  against about 6 for random units, so A2, A3 and A4 pass. But EXC''s plasticity is 1.37 points short
  of the non-inferiority mark, so A1 fails. On the CIFAR-100 pairs, the transient boost gives no measurable
  forward transfer over the no-boost and random-boost ablations (B1 fails). EXC forgot 1.44 points less
  than the no-boost ablation on unrelated pairs, but the confidence interval''s upper end (1.07) misses
  the 1.0 non-inferiority mark (B2 fails). GO needs every check; each NARROW rule needs A1 or B1; NO-GO
  needs A2 to fail. Any narrower claim from these data is post hoc.'
key_results:
- label: 'A1: plasticity P, EXC, tasks 81-100 of 100-task permuted MNIST'
  value: 90.35
  unit: '% accuracy'
  split: val
  n_seeds: 5
  compare:
    label: pass mark (CBP 92.72 minus 1)
    value: 91.72
- label: 'A2: retention R, EXC minus Load Balancing Neurons (paired)'
  value: 16.89
  unit: accuracy points
  split: val
  n_seeds: 5
  ci95:
  - 13.42
  - 20.36
- label: 'A2: retention R, EXC minus UPGD (paired)'
  value: 10.89
  unit: accuracy points
  split: val
  n_seeds: 5
  ci95:
  - 6.88
  - 14.89
- label: 'B1: forward transfer on related pairs, EXC minus no-boost ablation (20 pair-seeds)'
  value: 0.28
  unit: accuracy points
  split: val
  n_seeds: 5
  ci95:
  - -2.18
  - 2.74
- label: 'B2: forgetting on unrelated pairs, EXC minus no-boost ablation (20 pair-seeds)'
  value: -1.44
  unit: accuracy points
  split: val
  n_seeds: 5
  ci95:
  - -3.95
  - 1.07
  compare:
    label: upper bound needed below
    value: 1.0
evidence:
- type: table
  title: Part A checks (100-task permuted MNIST, seeds 42-46)
  caption: 'A1 is the only Part A check that fails: EXC learns the last twenty tasks 1.37 points worse
    than the mark. A2, A3 and A4 pass with wide margins, and the lesion row shows that the units EXC protects
    are the ones a task depends on.'
  split: val
  columns:
  - key: check
    label: Check
  - key: pass
    label: Pass
  - key: value
    label: Value
  - key: threshold
    label: Threshold
  - key: detail
    label: Detail
  rows:
  - check: A1
    pass: 'False'
    value: 90.34880000000001
    threshold: 91.71860000000001
    detail: P exc 90.35 vs max(lbn 91.18, cbp 92.72) - 1
  - check: A2 vs lbn
    pass: 'True'
    value: 16.892360000000004
    threshold: 0.0
    detail: R diff 16.89 [13.42, 20.36]
  - check: A2 vs upgd
    pass: 'True'
    value: 10.88786
    threshold: 0.0
    detail: R diff 10.89 [6.88, 14.89]
  - check: A3
    pass: 'True'
    value: 19.77728
    threshold: 0.0
    detail: R exc - no_trace 19.78 [14.81, 24.75]
  - check: A4
    pass: 'True'
    value: 73.9139
    threshold: 0.0
    detail: 's42: top 79.83 vs random 6.78; s43: top 80.82 vs random 6.39; s44: top 79.30 vs random 4.73;
      s45: top 80.87 vs random 8.85; s46: top 81.06 vs random 5.56'
  data: ../data/x1-excitability-pilot/evidence-01-part-a-checks-100-task-permuted-mnist-seeds-42-4.csv
  source_url: https://github.com/NeuroPulse-Co/Excitability-CL/blob/main/studies/x1-excitability-pilot/results/partA_checks.csv
- type: table
  title: Part B checks (CIFAR-100 superclass pairs, seeds 42-46)
  caption: Both linking comparisons have confidence intervals centred near zero, so the boost shows no
    forward transfer. The no-harm check points in EXC's favour (less forgetting) but its interval is too
    wide to clear the 1.0 mark.
  split: val
  columns:
  - key: check
    label: Check
  - key: pass
    label: Pass
  - key: value
    label: Value
  - key: detail
    label: Detail
  rows:
  - check: B1 vs exc_no_boost
    pass: 'False'
    value: 0.27999999999999936
    detail: FWT diff 0.28 [-2.18, 2.74] n=20
  - check: B1 vs exc_random_boost
    pass: 'False'
    value: 0.46000000000000013
    detail: FWT diff 0.46 [-1.94, 2.86] n=20
  - check: B2
    pass: 'False'
    value: -1.4400000000000008
    detail: forgetting diff -1.44 [-3.95, 1.07] n=20
  data: ../data/x1-excitability-pilot/evidence-02-part-b-checks-cifar-100-superclass-pairs-seeds-4.csv
  source_url: https://github.com/NeuroPulse-Co/Excitability-CL/blob/main/studies/x1-excitability-pilot/results/partB_checks.csv
runs:
- id: 20261209-1832-server-partA
  started: '2026-12-09T18:32:32+05:30'
  host: server
  seed: null
  commit: 50fd59a
  exit_code: 1
  backfilled: false
- id: 20261209-1836-server-partA
  started: '2026-12-09T18:36:17+05:30'
  host: server
  seed: null
  commit: 664ef0d
  exit_code: 0
  backfilled: false
- id: 20261210-0402-server-partB
  started: '2026-12-10T04:02:59+05:30'
  host: server
  seed: null
  commit: 0e8f858
  exit_code: 0
  backfilled: false
code_url: https://github.com/NeuroPulse-Co/Excitability-CL/tree/main/studies/x1-excitability-pilot
---

<!-- Generated by record.py promote from studies/x1-excitability-pilot/study.yaml and FINDINGS.md. Edit those files, not this one. -->

## Verdict

INCONCLUSIVE. The combination of results matches none of the verdict rules we wrote down before the runs:
- A1 fails; A2, A3 and A4 pass; B1 and B2 fail.
- GO needs every check to pass.
- The two NARROW rules need A1 or B1 to pass.
- NO-GO needs A2 to fail.

The mechanism does one thing clearly: on a long stream, the use trace protects the units a task depends on, and retention rises well above the two methods it most resembles. It does not keep plasticity within a point of the best plasticity methods, and its transient boost shows no linking effect. Any narrower claim drawn from these data would be post hoc. What to do next is the owner's decision.

## Evidence

All numbers are validation accuracy, from seeds 42 to 46. The test split was never read. Runs: `20261209-1836-server-partA` and `20261210-0402-server-partB`. `results/` holds every per-run row and check.

### Part A: 100-task permuted MNIST (MLP 784-1000-1000-10)

| Method | Plasticity P (tasks 81–100) | Retention R (all 100 tasks) |
|---|---|---|
| SGD | 92.61 | 43.35 |
| EWC | 92.73 | 44.49 |
| UPGD | 93.00 | 40.42 |
| Load Balancing Neurons | 91.18 | 34.42 |
| Continual backprop | 92.72 | 43.04 |
| **EXC** | **90.35** | **51.31** |
| EXC without use trace | 90.88 | 31.53 |
| EXC without homeostasis | 92.13 | 40.22 |
| EXC without boost | 90.40 | 52.97 |

| Check | Needed | Result | Pass? |
|---|---|---|---|
| A1 plasticity | P ≥ max(LBN, CBP) − 1 = 91.72 | 90.35 | **no** |
| A2 retention | paired CI above 0 against LBN and UPGD | +16.89 [13.42, 20.36]; +10.89 [6.88, 14.89] | yes |
| A3 mechanism | paired CI above 0 against no-trace | +19.78 [14.81, 24.75] | yes |
| A4 lesion | top-10% use-trace units hurt task 50 more than random, every seed | 79–81 points against 5–9 | yes |

### Part B: CIFAR-100 superclass pairs (reduced ResNet-18, 10 epochs per task)

| Check | Needed | Result | Pass? |
|---|---|---|---|
| B1 linking | EXC's forward transfer on related pairs above no-boost and random-boost (CIs exclude 0) | +0.28 [−2.18, 2.74]; +0.46 [−1.94, 2.86] | **no** |
| B2 no harm | forgetting on unrelated pairs at most 1.0 worse than no-boost (CI upper end < 1.0) | −1.44 [−3.95, 1.07] | **no** (by 0.07) |

Exploratory means per method. These are not part of the verdict. FWT is measured against the same method trained from scratch on the second task.

| Method | Forgetting, related / unrelated | FWT, related / unrelated | Second-task accuracy, related / unrelated |
|---|---|---|---|
| SGD | 21.5 / 19.8 | +2.68 / +1.34 | 59.4 / 62.2 |
| EWC (17 related runs; 3 diverged) | 11.0 / 14.2 | +1.81 / −1.70 | 57.8 / 59.9 |
| UPGD | 21.4 / 19.4 | +6.72 / +2.40 | 59.3 / 63.1 |
| HAT (**not valid**, see Limits) | 34.2 / 24.6 | +1.78 / −1.28 | 51.6 / 58.1 |
| **EXC** | 21.1 / 18.5 | +2.38 / +2.00 | 62.5 / 67.0 |
| EXC without boost | 25.8 / 19.9 | +2.10 / −0.24 | 61.6 / 64.5 |
| EXC with random boost | 22.6 / 16.8 | +1.92 / +1.04 | 62.6 / 65.6 |

## Why we think this happened

**The use trace is what protects, and the protection is real.** Removing it drops retention by 20 points, and silencing the units it marks for a task destroys that task. The trace never decays, though. By the end of the stream, the first layer's mean plasticity is 0.29, and current-task accuracy slides from about 92.4 to 90.4. The 1.37-point miss on A1 is the price of capacity that is never released. That was the weak point we noted before running.

**Homeostasis trades plasticity for retention.** Without it, plasticity rises to 92.1 and retention falls to 40.2. It does not give both at once.

**The boost does nothing measurable.** On the stream, the no-boost ablation retains slightly more (53.0). On the related CIFAR pairs, the boost's forward transfer is indistinguishable from no boost and from a random boost of the same size. A short-lived excitability rise after learning does not, at this scale, steer the next task onto useful shared units.

**The CIFAR pairs do not reproduce the stream's retention advantage.** With only two tasks, EXC forgets about as much as SGD (21 against 22 points on related pairs), and EWC forgets least. Two tasks of 10 epochs may be too short for the use trace to accumulate. All CIFAR forgetting also includes BatchNorm drift (see Limits).

## Limits

- **Our HAT port is wrong.** BatchNorm running statistics are shared across tasks, so HAT cannot protect task 1. HAT was a context baseline only and its numbers are not reported as HAT.
- **BatchNorm drift affects every Part B method.** The statistics adapt to task 2, which adds forgetting for all of them. B1 and B2 compare EXC with its own ablations, which share the drift.
- **Part A is mostly a comparison with SGD.** SGD barely loses plasticity on this stream, so the plasticity methods have little to fix. Load Balancing Neurons ran without the BatchNorm its paper places before the offset.
- **Part B is small:** 8 pairs, 2 tasks each, a 5-way head per task, and 20 pair-seeds per comparison.
- **Three EWC confirmation runs diverged.** They were recorded at chance (20%) and left out of the transfer means.
- **Every result uses the full-batch protocol** (Part A) and the `2,000 train / 250 validation` split (Part B), as logged.

## What this means for the project

The pre-registered rules leave the next step open. The data support one statement firmly: a non-decaying per-unit use trace, gating the weights that feed each unit, protects what a long stream has learned, at a small cost in plasticity. They do not support the linking role of excitability or the "one state does everything" claim. Any follow-up needs its own pre-registered study, for example one that tests trace decay or release against the plasticity cost.
