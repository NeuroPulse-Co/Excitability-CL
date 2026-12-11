<!-- Lab log for study `x2-unit-cascade`. Newest entry first.
     Add an entry with `record.py log x2-unit-cascade`; the format is in standards/RECORDS.md. -->

# 2026-12-11 — x2 scored: NO-GO (cascade lowers plasticity; lesion check passes)
Study: x2-unit-cascade · Author: Dewmina Wijekoon · Host: laptop · Commit: 8fc98f8 · Runs: 20261210-2007-server-x2

## Run
| What | Command or run id | Result |
|---|---|---|
| Full run finished | 20261210-2007-server-x2 | 12:23 on 11 Dec, exit code 0; 640 tuning + 40 confirmation runs, no failures |
| Harvest | `record.py harvest x2-unit-cascade --from …:/home/yutharsan/np_outputs` | run.yaml, chosen.json, tuning table, confirm JSONs and results copied; results also in `results/` |
| Scoring (part of `run_x2.sh all`) | `experiments/x2_analyse.py` | `x2_verdict.json`: C1 false, C2 false, C3 false, C4 true → NO-GO |
| Exploratory paired intervals (post hoc) | scipy t-intervals over seeds 42–46 from `x2_runs.csv` | table in FINDINGS |
| Record check | `record.py check` | 0 errors (1 old warning: the aborted x1 Part A run) |

## Findings
- **C1 fails.** P(cascade) − P(non-decaying) is −4.23 [−4.82, −3.64]. The cascade lowered plasticity instead of releasing it.
- **C2 fails.** R(cascade) − R(non-decaying) is −1.83 [−3.95, 0.28], and its lower end is below −1.0.
- **C3 fails.** R(cascade) − R(exponential) is −1.06 [−3.72, 1.61]; R(cascade) − R(NPC) is +0.57 [−0.96, 2.11].
- **C4 passes.** At task 100, silencing the 10% most-traced units cuts task-100 accuracy by 60.5 points, against 12.5 for random units, on all 5 seeds.
- **Chosen configurations:**
  - cascade: lr 0.018, κ 17.5, τ1 55
  - non-decaying: lr 0.073, κ 12.6
  - exponential: lr 0.048, κ 1.19, τ 817
  - NPC: α 0.004, β 1.98, δ 1e-4
  - weight cascade: lr 0.058, τ1 2005
- **Exploratory (post hoc):**
  - The non-decaying trace (x1) retains the most of all arms (R 41.49). Against SGD: +5.98 [4.09, 7.86]. Against NPC: +2.41 [0.64, 4.17]. Its plasticity is only 0.37 below SGD.
  - Its forgetting curve plateaus at old ages, as in x1.
  - The weight cascade forgets badly (R 19.74), probably because of how it is implemented or tuned. We do not interpret it further.
- Validation split only. The test split was not read.

## Next
- [x] FINDINGS.md written; study.yaml set to closed-negative with verdict and key results; check passes.
- [ ] Private: knowledge-base H-unit-cascade outcome, PLAN, NARRATIVE; memory.
- [ ] The supervisor memo (x2 results only), drafted for the owner.
- [ ] Per the owner's plan: no further permuted-MNIST work. The non-decaying trace goes into track A (protection during language-model fine-tuning) and track B (on-device sparse update).

# 2026-12-10 — x2 launched on the server
Study: x2-unit-cascade · Author: Dewmina Wijekoon · Host: server · Commit: 8fc98f8 · Runs: 20261210-2007-server-x2

## Run
| What | Command or run id | Result |
|---|---|---|
| Server pull | `git pull` in `~/NeuroPulseCo/Excitability-CL` | 8fc98f8. The machine account's fine-grained token could not see the private repo (404). The owner made Excitability-CL public until the new token is approved by the organisation |
| Tests on the server | `$PY -m pytest -q` | 67 passed |
| Smoke run, every arm, 4 tasks, config 0, seed 0 | `experiments/x2_stream.py --tasks 4 --out /tmp/x2smoke` (deleted afterwards) | all 8 arms run; 4–8 s each including start-up; not evidence |
| Full run (RTX 2080, tmux `x2`, JOBS 3) | `record.py run x2-unit-cascade --tag x2 -- experiments/run_x2.sh all` → 20261210-2007-server-x2 | started 20:07; 640 tuning runs, then 40 confirmation runs; about 10–12 h expected |

## Findings
- None yet. Status set to running.

## Next
- [ ] When it finishes: harvest, run `x2_analyse.py` (already part of `all`), score C1–C4, and write FINDINGS.

# 2026-12-10 — Arms implemented; search spaces and implementation choices fixed before tuning
Study: x2-unit-cascade · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: none

## Run
| What | Command | Result |
|---|---|---|
| Unit tests (laptop CPU) | `python -m pytest -q` | 67 passed: x1's 41 plus x2's (chain mass balance and leak, non-negativity, slower levels peak later, the three trace modes, NPC rule and hook, weight-cascade relaxation, every arm trains and runs a short stream with the lesion check, verdict rules cover all 16 outcomes) |

## Findings
- **Code:**
  - `exccl/layers.py`: `cascade_step`, `ExcitableReLU(trace=nodecay|exp|cascade)`, `NPCReLU`, `CascadeSGD`.
  - `exccl/x2_methods.py`: arms, search spaces, builder.
  - `experiments/x2_stream.py`: 200 tasks, lesion at task 100. It reuses x1's runner.
  - `experiments/x2_analyse.py`: C1–C4, the verdict, and the exploratory age curve.
  - `experiments/run_x2.sh`.
- **x1 behaviour is unchanged:**
  - `trace` defaults to `nodecay`.
  - `x1_stream.run` gained `builder` and `lesion_task` arguments with x1's defaults.
  - `x1_select.py` now parses config indices with a regex, because x2 method names contain "_c". The result is identical for x1's names.
  - One x1 test now passes `lesion_task` instead of patching a module constant.
- **Cascade (unit and weight):**
  - Chain step with K = 6 levels: C_k = 2^(k-1), g_k = g·2^-(k-1), the last level leaks to zero, one Euler step per batch, flows computed before the inflow is added.
  - Level timescales are 4^(k-1)/g. Unit cascade: g = 1/τ1.
  - Weight cascade (`CascadeSGD`): the hidden levels start at the weight's value after the first step, and the chain steps after every SGD step. Kaplanis's 64-update steps and warm-up are not used.
- **NPC:**
  - c_i = batch mean of |h_i·dL/dh_i|, with h the post-activation (the paper only says "activation").
  - Normalised by the layer mean.
  - C ← (1−δ)C + δc̄, starting from 0. The paper prints the weights the other way round but calls δ a decay rate. The search over δ ∈ [1e-5, 1] covers both readings.
  - η_i = min(η_max, α·sqrt(max(β/C_i − 1, 0))), applied by scaling the gradients of incoming weights and bias by η_i/η_max, with the optimiser at η_max.
  - The output layer is not controlled, as for EXC. Biases and the output layer are our choice; the paper does not say.
- **Search spaces** (seeded `x2-<method>`, 40 configurations each; log-uniform unless stated):
  - Common EXC: lr [1e-3, 0.3], κ [1e-3, 30], η_e [1e-4, 1e-2], ρ* uniform [0.05, 0.5]; boost off.
  - exc_exp: τ [10, 3e3·4^5 ≈ 3.1e6] batches, the cascade's whole span.
  - exc_cascade: τ1 [10, 3e3] batches.
  - NPC: lr (= η_max) [1e-3, 0.3], α [1e-3, 1], β [0.1, 10], δ [1e-5, 1]. The paper's iMNIST values are α 0.1, β 0.7, η_max 0.1.
  - weight_cascade: lr [1e-3, 0.3], τ1 [10, 3e3].
  - SGD, EWC and UPGD: x1's distributions, redrawn with x2 seeds.
- **Selection:** as in x1, the mean of (P + R)/2 over tuning seeds 0 and 1.

## Next
- [ ] Owner commits and pushes. On the server: pull, a 2-task smoke run of every arm, then `record.py run x2-unit-cascade --tag x2 -- experiments/run_x2.sh all` in tmux `x2`.

# 2026-12-10 — Study drafted from x1's result, its age reanalysis and the novelty check
Study: x2-unit-cascade · Author: Dewmina Wijekoon · Host: laptop · Commit: none · Runs: none

## Run
No runs and no x2 code yet.

## Findings
- **Why this study:** x1 left one lesion-validated effect, the per-unit use trace (retention 51.3 against 44.5 for EWC). It also had one flaw: the trace never decays.
- **The age reanalysis** (x1 LOG, same date) shows the shape of the flaw:
  - a stable core of protected units (48–55 accuracy at ages 20–79);
  - a volatile edge, where recent tasks are forgotten faster than with SGD;
  - unprotected earliest tasks;
  - current-task accuracy falling after task 40.
- **The novelty check** (knowledge-base `hypotheses/H-unit-cascade.md`) found:
  - per-unit plasticity control with one exponential timescale already exists (NPC, AAAI 2020);
  - multi-timescale Benna-Fusi chains exist per weight (Kaplanis et al., ICML 2018).

  Open: a per-unit cascade, tested for capacity release, against single-timescale unit control, with a lesion check.
- **Design choices, before any code:**
  - The stream is lengthened to 200 tasks, so that capacity matters more.
  - The CIFAR pair design is dropped, because the boost showed nothing.
  - The boost is off in every arm. x1's homeostatic threshold is kept.
  - The verdict rules cover every combination of outcomes (lesson from x1).
- **Cascade constants:** our own Benna-Fusi form, with C_k = 2^(k-1) and g_k = g·2^-(k-1), so timescales grow by 4 per level. They are not taken from either paper.

- 2026-12-10: the owner replied "you may continue" to the draft, which offered "approve as written, or tell me what to change". Claude takes this as approval as written and has said so to the owner. The criterion is locked. It is pre-registered: no x2 code or result existed. The three open questions (power-law shape as a check, the 1.0 margin in C2, 200 tasks or the narrow network) stay as drafted: shape and the narrow network are exploratory, and the margin is 1.0.

## Next
- [x] The owner approves or edits the success criterion in study.yaml. It is locked once approved.
- [ ] Implement the cascade, exponential, NPC and weight-cascade arms, with unit tests (chain conservation and leak, timescale ordering, NPC learning-rate rule). Fix the search spaces here before tuning.
- [ ] Laptop smoke test, then a server run through `record.py run`.
