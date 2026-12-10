<!-- Lab log for study `x2-unit-cascade`. Newest entry first.
     Add an entry with `record.py log x2-unit-cascade`; the format is in standards/RECORDS.md. -->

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
