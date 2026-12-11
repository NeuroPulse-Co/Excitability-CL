# x2-unit-cascade: findings

**Verdict: NO-GO (closed-negative), 2026-12-11.**
- The per-unit cascade trace did not release capacity, and it lowered plasticity.
- The lesion check passed: the trace marks units that matter.
- Spreading protection over several timescales does not help, so H-unit-cascade is closed.

Run: `20261210-2007-server-x2`.
- 640 tuning runs and 40 confirmation runs.
- RTX 2080, 20:07 on 10 Dec to 12:23 on 11 Dec.
- Exit code 0, no failed runs.

All numbers are validation accuracy, seeds 42–46, with paired 95% t-intervals. The test split has not been read.

## What we asked
In x1, a per-unit use trace protected old tasks but never let go of that protection. Does a chain of coupled traces on geometrically spaced timescales (Benna-Fusi form) restore plasticity without losing retention? And does it retain more than a single timescale (an exponential trace, or NPC)?

## Pre-registered checks

| Check | Result | Pass? |
|---|---|---|
| C1: plasticity P, cascade − non-decaying trace, interval above 0 | −4.23 [−4.82, −3.64] | no |
| C2: retention R, cascade − non-decaying trace, lower end above −1.0 | −1.83 [−3.95, 0.28] | no |
| C3a: R, cascade − exponential trace, interval above 0 | −1.06 [−3.72, 1.61] | no |
| C3b: R, cascade − NPC, interval above 0 | +0.57 [−0.96, 2.11] | no |
| C4: silencing the 10% most-traced units at task 100 hurts more than random, on every seed | drop 60.5 vs 12.5 (all 5 seeds) | yes |

C1 fails, so the locked rule gives **NO-GO**. C4 passes, so the statements below about mechanism are allowed.

## Per-arm means (5 seeds)

| Arm | Plasticity P (tasks 181–200) | Retention R (all 200 tasks) |
|---|---|---|
| EXC, non-decaying trace (x1) | 91.03 | **41.49** |
| EXC, exponential trace | 91.69 | 40.72 |
| EXC, cascade | 86.80 | 39.66 |
| NPC | 89.66 | 39.09 |
| EWC (online) | 92.12 | 35.70 |
| SGD | 91.40 | 35.52 |
| UPGD | 92.05 | 32.67 |
| Weight cascade | 92.86 | 19.74 |

## Why we think it failed
- **The cascade cost plasticity instead of returning it.**
  - Its accuracy on the task being learned is 87.9, against 91.1 for the non-decaying trace and 91.7 for SGD (age-0 column below).
  - The tuned cascade uses a fast first level (τ1 ≈ 55 batches) and a lower learning rate (0.018, against 0.073 for the non-decaying arm).
  - Protection builds up within a task and slows learning of the very task being learned. The deeper levels then feed protection back into the first level, so it does not fall when the unit stops being used.
- **It moved protection from old tasks to middle-aged ones,** which is the intended release, but the trade-off was a net loss.

  | Task age | 0 | 1–9 | 10–39 | 40–79 | 80–119 | 120–159 | 160–199 |
  |---|---|---|---|---|---|---|---|
  | cascade | 87.9 | 78.9 | 62.0 | 44.4 | 35.5 | 30.3 | 21.7 |
  | non-decaying | 91.1 | 82.0 | 55.4 | 42.4 | 40.8 | 36.4 | 25.6 |
  | exponential | 92.2 | 84.8 | 65.0 | 45.6 | 35.9 | 29.6 | 22.4 |
  | SGD | 91.7 | 83.5 | 56.3 | 38.0 | 31.6 | 26.2 | 18.5 |

  The exponential trace keeps the middle ages better than the cascade, at full plasticity. The non-decaying trace keeps the oldest tasks best.
- **The problem x2 was built to fix was small here.** In this wider network (1000 units per layer), the non-decaying trace costs only 0.37 points of plasticity against SGD, so the cascade had little to win back.

## Exploratory (post hoc; not part of the verdict)
These are paired differences for the non-decaying trace, from `results/x2_runs.csv`.

| Comparison | P difference | R difference |
|---|---|---|
| non-decaying − SGD | −0.37 [−0.47, −0.27] | **+5.98 [+4.09, +7.86]** |
| non-decaying − EWC | −1.09 [−1.18, −0.99] | +5.79 [+4.51, +7.07] |
| non-decaying − UPGD | −1.02 [−1.07, −0.97] | +8.82 [+7.46, +10.18] |
| non-decaying − NPC | +1.37 [+1.26, +1.48] | +2.41 [+0.64, +4.17] |
| non-decaying − exponential | −0.66 [−0.88, −0.45] | +0.78 [−1.09, +2.65] |

- x1's main effect replicates on a stream twice as long, in a wider network: it retains the most of all eight arms, at a small plasticity cost. It beats NPC, its closest prior art, on both P and R.
- The forgetting curve flattens at old ages, as in x1 (40.8 at ages 80–119, against 31.6 for SGD). This plateau is the signature of the trace.
- **The weight-level cascade forgets badly** (R 19.7, 15.8 below SGD). The per-weight Benna-Fusi chain, as implemented, pulls weights back towards a slow average, which erases what new tasks learn and does not protect old ones. This may be an implementation or tuning issue, so we do not read it as "unit beats weight" without a check.
- These comparisons were not pre-registered. Any claim from them needs its own pre-registered test.

## Limits
- One benchmark (permuted MNIST) with one architecture. The field no longer treats permuted MNIST as a realistic continual-learning test.
- Each arm got 40 random configurations. The cascade has more hyperparameters, so it may be under-tuned.
- The weight cascade is our own implementation of Kaplanis-style chains (no official code exists).

## What this means
- H-unit-cascade is closed. A multi-timescale per-unit trace is not the fix, and the "capacity running out" flaw is small at this width.
- What survives is x1's non-decaying per-unit trace. It now has lesion validation in two studies, and it beats SGD, EWC, UPGD and NPC on retention at a small plasticity cost (post hoc in x2).
- Next, per the owner's plan of 10 Dec, permuted MNIST stops here. The trace moves on to be tested on realistic settings: protecting neurons during language-model fine-tuning (track A) and the gate as a sparse update on device (track B).
