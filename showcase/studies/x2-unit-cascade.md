---
id: x2-unit-cascade
repo: Excitability-CL
title: Can a multi-timescale use trace per unit release capacity without forgetting?
workstream: W7
status: closed-negative
owner:
- Dewmina Wijekoon
started: '2026-12-10'
closed: '2026-12-11'
summary: In x1, a trace of how much each unit had been used, which slowed learning on busy units, protected
  old tasks well but never let go, so the network slowly ran out of room for new tasks. Synapses in the
  brain consolidate memories through a chain of hidden variables on many timescales, which lets them forget
  slowly and gracefully. We give each unit such a chain and test whether it keeps the protection, frees
  capacity, and beats a single forgetting rate.
question: On a 200-task stream, does a per-unit cascade use trace (a chain of coupled traces with geometrically
  spaced timescales, in the form of Benna and Fusi's synaptic model) restore plasticity relative to x1's
  non-decaying trace without losing retention, and does it retain more than single-timescale per-unit
  plasticity control (a single exponential trace, and NPC)?
hypothesis: 'x1''s trace has one infinite timescale. Units used once stay protected for ever, so capacity
  runs out (current-task accuracy fell from 91.5 to 90.2, first-layer plasticity ended at 0.29), recent
  tasks are overwritten quickly, and the earliest tasks were never protected. A single finite timescale
  (exponential decay, as in NPC) releases capacity but forgets protection at one rate, so old tasks fade
  exponentially. A cascade transfers protection from fast to slow variables: briefly used units are released,
  units used repeatedly or heavily stay protected, and protection fades with age roughly as a power law.
  So the cascade should keep x1''s retention, recover plasticity, and retain more than either single-timescale
  rule.'
success_criterion: "DRAFT, written 2026-12-10 before any x2 code or result exists. Awaiting the owner's\
  \ approval; it is locked once approved.\nStream: permuted MNIST with 200 tasks, otherwise as x1 Part\
  \ A (10,000 images per task from the 50,000-image training split, one pass, batch 32, full batches only;\
  \ validation on the held-out 10,000 images, re-permuted per task; multilayer perceptron 784-1000-1000-10,\
  \ one shared head, no task labels). Seeds 42 to 46. Metrics: plasticity P, the mean current-task accuracy\
  \ at the end of tasks 181 to 200; retention R, the mean accuracy over all 200 tasks after the last task;\
  \ and the age curve, the final accuracy against task age.\nArms. Every arm with a use trace keeps x1's\
  \ homeostatic threshold (only plastic units are pulled to the target rate) and has no boost. Unit signal\
  \ I_j = firing rate × mean|dL/dh_j| per batch, as in x1. - EXC-cascade (new): K = 6 traces per unit.\
  \ u_1 receives I_j. With capacities C_k = 2^(k-1) and couplings\n  g_k = g·2^-(k-1) between levels k\
  \ and k+1, each level relaxes towards its neighbours\n  (C_k Δu_k = g_(k-1)(u_(k-1) − u_k) + g_k(u_(k+1)\
  \ − u_k)), and the last level leaks to zero (u_7 = 0). Level k's\n  timescale is 4^(k-1)/g batches.\
  \ Plasticity p_j = exp(−u_1,j/κ) scales the gradients of all weights and the bias\n  entering unit j.\n\
  - EXC-exp: one trace, u ← (1 − 1/τ)u + I, with the same gate. τ is searched over the cascade's whole\
  \ timescale\n  range.\n- EXC-nodecay: x1's trace (τ = ∞), retuned on this stream. - NPC (Paik et al.,\
  \ AAAI 2020, Algorithm 1): the per-neuron importance moving average and learning-rate rule. - Weight\
  \ cascade: a Benna-Fusi chain of K = 6 hidden variables per weight, coupled to the weight after each\
  \ step\n  (Kaplanis et al., ICML 2018 style). It separates unit from weight granularity.\n- Context:\
  \ SGD, online EWC and UPGD (x1's implementations). Tuning: 40 seeded random configurations per arm,\
  \ tuning seeds 0 and 1, validation data only, objective (P + R)/2 as in x1. The search spaces are fixed\
  \ in the LOG before tuning.\nPrimary checks (paired by seed, t-distribution, 95% confidence intervals,\
  \ seeds 42 to 46): (C1) Release: P(cascade) − P(nodecay) > 0, with the interval excluding zero. (C2)\
  \ Retention kept: the lower end of the interval of R(cascade) − R(nodecay) is above −1.0. (C3) Multi-timescale\
  \ beats single-timescale: R(cascade) − R(EXC-exp) > 0 and R(cascade) − R(NPC) > 0, both intervals excluding\
  \ zero. (C4) Validity by lesion: at the end of task 100, silencing the 10% of units whose u_1 grew most\
  \ during task 100 lowers task-100 accuracy more than silencing a random 10% (mean of 20 draws), on every\
  \ seed.\nVerdict rules (they cover every outcome): - If C1 and C2 both hold: GO (closed-positive) if\
  \ C3 holds, NARROW (closed-inconclusive; the claim is \"per-unit\n  release works, but a single timescale\
  \ is enough\") if C3 fails.\n- If C1 or C2 fails: NO-GO (closed-negative). The cascade does not release\
  \ capacity without losing retention,\n  and H-unit-cascade is closed.\n- C4 is required for any claim\
  \ about mechanism. If C4 fails, the results are reported as performance only.\nExploratory only, not\
  \ part of the verdict: - the age curve and its shape (power-law against exponential fits), per arm -\
  \ per-layer plasticity and dead units over the stream - unit against weight cascade - a narrow network\
  \ (784-256-256-10) with the configurations chosen above - the test split, read once for the final configurations."
criterion: pre_registered
verdict: 'NO-GO: the cascade did not release capacity, so it made plasticity worse. On the 200-task stream,
  the cascade''s plasticity is 4.23 points below x1''s non-decaying trace (interval −4.82 to −3.64), so
  C1 fails, and its retention is 1.83 points lower with an interval reaching −3.95, so C2 fails. It does
  not beat the single exponential trace or NPC on retention (C3 fails). The lesion check passes: silencing
  the units the cascade marked during task 100 costs 60.5 points of task-100 accuracy against 12.5 for
  random units, on every seed. So the trace marks the right units, but spreading protection over several
  timescales does not help. H-unit-cascade is closed. Exploratory (post hoc): x1''s non-decaying trace,
  retuned on this longer stream and wider network, retains the most of all eight arms (41.5), 6.0 points
  more than SGD and 2.4 more than NPC, with only 0.37 points less plasticity than SGD.'
key_results:
- label: 'C1: plasticity P, cascade minus non-decaying trace (paired, tasks 181-200)'
  value: -4.23
  unit: accuracy points
  split: val
  n_seeds: 5
  ci95:
  - -4.82
  - -3.64
- label: 'C2: retention R, cascade minus non-decaying trace (pass: lower end above -1.0)'
  value: -1.83
  unit: accuracy points
  split: val
  n_seeds: 5
  ci95:
  - -3.95
  - 0.28
- label: 'C3: retention R, cascade minus NPC'
  value: 0.57
  unit: accuracy points
  split: val
  n_seeds: 5
  ci95:
  - -0.96
  - 2.11
- label: 'C4: task-100 accuracy drop when silencing the 10% most-traced units'
  value: 60.55
  unit: accuracy points
  split: val
  n_seeds: 5
  compare:
    label: random 10% of units (mean of 20 draws)
    value: 12.46
- label: 'Exploratory: retention R, non-decaying trace minus SGD (post hoc)'
  value: 5.98
  unit: accuracy points
  split: val
  n_seeds: 5
  ci95:
  - 4.09
  - 7.86
runs:
- id: 20261210-2007-server-x2
  started: '2026-12-10T20:07:28+05:30'
  host: server
  seed: null
  commit: 8fc98f8
  exit_code: 0
  backfilled: false
code_url: https://github.com/NeuroPulse-Co/Excitability-CL/tree/main/studies/x2-unit-cascade
---

<!-- Generated by record.py promote from studies/x2-unit-cascade/study.yaml and FINDINGS.md. Edit those files, not this one. -->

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
