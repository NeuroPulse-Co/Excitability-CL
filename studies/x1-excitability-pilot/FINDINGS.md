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
