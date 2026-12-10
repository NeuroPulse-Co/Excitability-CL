<!-- Lab log for study `x1-excitability-pilot`. Newest entry first.
     Add an entry with `record.py log x1-excitability-pilot`; the format is in standards/RECORDS.md. -->

# 2026-12-10 — Prior-art correction: NPC (Paik et al., AAAI 2020) already gates per-neuron plasticity by importance
Study: x1-excitability-pilot · Author: Dewmina Wijekoon · Host: laptop · Commit: none · Runs: none

## Run
No runs. A literature check for the follow-up (knowledge-base `hypotheses/H-unit-cascade.md`, card `papers/paik-2020-npc.md`, read from the arXiv v1 full text).

## Findings
- **NPC** keeps, for each neuron, an exponential moving average of the Taylor importance |n·dL/dn|. It lowers the learning rate of all the neuron's incoming weights accordingly, and the update rule needs no task boundary.
- That is x1's use-trace mechanism with decay. x1's differences: no decay, the exp(−u/κ) gate, |dL/dh| without the ×h, homeostasis on plastic units, and the 100-task and lesion evaluation.
- The 2026-12-09 novelty check had misclassified NPC as a per-task gate. The table in `H-excitability.md` is corrected.
- **x1's verdict and numbers are unchanged.** Any write-up must present the use trace as a variant of NPC-style neuron-level plasticity control, not as a new protection mechanism.

## Next
- [ ] Include NPC (Algorithm 1) as a baseline in x2.

# 2026-12-10 — Exploratory (post hoc): EXC's forgetting curve is a plateau, not a slow decay
Study: x1-excitability-pilot · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: 20261209-1836-server-partA

## Run
| What | Command | Result |
|---|---|---|
| Age reanalysis of the Part A confirmation runs (no new training) | `python experiments/x1_reanalyse_age.py studies/x1-excitability-pilot/runs/20261209-1836-server-partA` | `results/partA_age_curve.csv` and `results/partA_diag_blocks.csv` |

## Findings
This is post hoc and exploratory: none of it was pre-registered, and none of it changes x1's verdict.

- **Accuracy after the last task, by task age** (mean of 5 seeds; age 0 = the last task):

  | Method | 0 | 1–4 | 5–9 | 10–19 | 20–39 | 40–59 | 60–79 | 80–99 |
  |---|---|---|---|---|---|---|---|---|
  | SGD | 92.9 | 89.3 | 80.8 | 64.3 | 49.1 | 39.4 | 31.9 | 21.4 |
  | EWC | 93.0 | 89.4 | 81.5 | 67.0 | 51.2 | 40.4 | 33.0 | 21.3 |
  | EXC | 90.4 | 83.1 | 72.6 | 61.4 | 54.8 | 51.5 | 48.1 | 32.1 |
  | EXC without trace | 91.2 | 84.7 | 69.2 | 51.0 | 33.2 | 24.2 | 19.2 | 16.7 |

- **The curve has three parts.**
  - EXC forgets *recent* tasks faster than SGD (83.1 against 89.3 at ages 1–4).
  - It then holds a plateau of about 48–55 for tasks 20–79 tasks old, where the baselines keep sliding to 32–49.
  - The oldest 20 tasks, learned before the use trace had built up, are much worse (32.1).

  So EXC behaves like a stable core of protected units plus a volatile plastic remainder: new tasks land in the remaining plastic units and are overwritten by the next tasks. Neither a power law nor an exponential fits EXC's curve well (R² 0.56 and 0.73, against 0.70 and 0.90 for SGD).
- **Plasticity over the stream** (current-task accuracy, mean per block of 10 tasks):
  - EXC starts higher than SGD (90.7 against 87.9 on tasks 1–10) and peaks at 91.5 (tasks 21–40). It then falls to 90.2 on tasks 91–100.
  - SGD and continual backprop rise steadily to 92.6–92.8.
  - The decline is concentrated in the first layer: mean plasticity at the end is 0.29 there, against 0.72 in the second layer.
- **Dead units:** EXC holds 6–9% dead units throughout, against 0.2–2% for SGD and 0 for LBN. That is idle capacity, and it may be released by a different threshold rule.
- **What this means for the next study (draft, H-unit-cascade):**
  - A good release rule should do three things: keep the plateau, stop recent tasks from collapsing, and protect the earliest tasks sooner.
  - The age curve is the measure to pre-register, not only the mean.

## Next
- [ ] Use the age curve and the per-layer plasticity as primary measures when drafting x2.

# 2026-12-10 — Part B scored: B1 and B2 fail; x1 closes inconclusive (no verdict rule matches)
Study: x1-excitability-pilot · Author: Dewmina Wijekoon · Host: server, laptop · Commit: 0e8f858 · Runs: 20261210-0402-server-partB

## Run
- **Run 20261210-0402-server-partB** finished 18:30 with exit 0.
  - Tuning: 3,200 runs (5 methods × 40 configurations × seeds 0 and 1 × 8 pairs). Confirmation: 280 runs (7 methods incl. 2 ablations × seeds 42–46 × 8 pairs). No crashes.
  - Harvested. `results/` now holds `partA_*` and `partB_*` (checks, runs, verdict).
- **Selected configurations:**
  - EXC: lr 0.0068, κ 0.0085, η_e 2.6e-3, ρ* 0.176, β 0.368, τ_link 186.
  - SGD: lr 0.0017.
  - EWC: lr 0.0018, λ 695.
  - UPGD: lr 0.060, weight decay 1.9e-3, σ 1.7e-4.
  - HAT: lr 0.056, c 0.11, s_max 100.
- **Records:** the aborted run 20261209-1832-server-partA now has a finish time and exit code 1, with a note. This clears the CI warning. The server copy was updated too, so re-harvesting won't undo it.

## Findings
- **B1 fails.** Forward transfer on the related pairs, EXC minus no-boost: +0.28 [−2.18, 2.74]. EXC minus random-boost: +0.46 [−1.94, 2.86]. n = 20 pair-seeds each.
- **B2 fails narrowly.** Forgetting on the unrelated pairs, EXC minus no-boost: −1.44 [−3.95, 1.07]. EXC forgets less, but the upper end misses the 1.0 mark by 0.07.
- **Verdict under the locked rules:** A1 F, A2 P, A3 P, A4 P, B1 F, B2 F. No rule covers this combination:
  - GO needs all checks.
  - NARROW needs A1 or B1.
  - NO-GO needs A2 to fail.

  So the study closes **closed-inconclusive**. Anything narrower is post hoc. The direction is left to the owner.
- **Exploratory means** (forgetting rel/unrel; FWT rel/unrel):
  - SGD: 21.5/19.8; +2.68/+1.34
  - EWC: 11.0/14.2; +1.81/−1.70
  - UPGD: 21.4/19.4;gh pr merge 5 -R NeuroPulse-Co/NeuroPulse-Co.github.io --merge +6.72/+2.40
  - EXC: 21.1/18.5; +2.38/+2.00
  - no-boost: 25.8/19.9; +2.10/−0.24
  - random-boost: 22.6/16.8; +1.92/+1.04

  UPGD's high FWT partly reflects a weaker from-scratch reference (52.6 on related pairs, against 56.7 for SGD and 60.1 for EXC).
- **Three EWC confirmation runs diverged** (seed 43 pairs 0 and 1; seed 44 pair 1). They were recorded at chance and left out of the FWT means.
- **HAT numbers are not valid** (shared BatchNorm statistics; see the previous entry). BatchNorm drift adds to every method's forgetting.

## Next
- [x] FINDINGS.md written; study.yaml closed (closed-inconclusive) with verdict, key results and evidence.
- [ ] The owner decides the direction: a post-hoc follow-up on trace decay or release, switching to H-stc-uncertainty, or something else. A follow-up is a new pre-registered study.
- [ ] Optional: fix HAT with per-task BatchNorm statistics and re-run it as a separate logged run, to complete the baseline table.

# 2026-12-10 — Part B mid-run check: HAT baseline does not protect task 1 (shared BatchNorm statistics)
Study: x1-excitability-pilot · Author: Dewmina Wijekoon · Host: server · Commit: 664ef0d · Runs: 20261210-0402-server-partB

## Run
- **Run 20261210-0402-server-partB, at 14:53:** tuning is done for SGD, EWC and UPGD (640 runs each). HAT is at 177 of 640, and EXC has not started. There are no errors. Since e1b finished at 14:18, x1b has the GPU to itself.
- **Estimate:** HAT and EXC tuning, then confirmation, finish around 21:00–22:00.

## Findings
- **HAT forgets more than plain SGD.**
  - Over 177 HAT tuning runs, the mean drop on task 1 is 26.5 points, against 21.5 for SGD (640 runs). Only 1 run stays under 3 points.
  - Correctly gated HAT should be close to zero. This is a bug in our port, not a property of HAT.
- **Cause:** the reduced ResNet-18's BatchNorm running statistics are shared across tasks and update in train mode during task 2. Task 1 is then evaluated with statistics dominated by task 2. HAT conditions the gradients of BatchNorm's affine parameters, but not these buffers. The original HAT network (AlexNet) had no BatchNorm.
- **Effect on the verdict:**
  - None on the locked checks. B1 and B2 compare EXC with its own ablations (no-boost, random-boost), which share the same BatchNorm drift.
  - SGD, EWC, UPGD and EXC are all exposed to the same drift. Their forgetting numbers include it, and FINDINGS will say so.
  - HAT is a context baseline only. Its current numbers must not be reported as HAT.
- **Decision (Claude, default; the owner may overrule):** the run is not interrupted.
  - After Part B finishes, HAT is fixed with per-task BatchNorm statistics: stats saved per task, and the current task's stats loaded for evaluation. This is the usual adaptation of HAT to networks with BatchNorm.
  - HAT is then re-tuned and re-confirmed as a separate, logged run.
  - Whether EXC and the others should also use per-task statistics is a post-hoc question. It is not part of x1.

## Next
- [ ] Part B finishes (HAT, EXC and ablation tuning, then confirmation); harvest it and score B1 and B2.
- [ ] Fix HAT with per-task BatchNorm statistics (with a unit test: task 1 accuracy is unchanged after training task 2 with every task-1 unit gated); re-run HAT tuning and confirmation as a separate run.

# 2026-12-10 — Part A scored: retention, mechanism and lesion checks pass; plasticity non-inferiority fails by 1.4 points
Study: x1-excitability-pilot · Author: Dewmina Wijekoon · Host: server · Commit: 664ef0d · Runs: 20261209-1836-server-partA

## Run
- **Run 20261209-1836-server-partA** finished at 04:02 with exit code 0.
  - Tuning: 480 runs. Confirmation: 45 runs (seeds 42–46). No failures in either.
  - Harvested to `runs/20261209-1836-server-partA/`. That folder holds `results/partA_checks.csv`, `results/partA_verdict.json`, `chosen.json`, `tuning_table.csv`, and the per-run JSON files under `tune/` and `confirm/`.
- **Selected EXC configuration:** learning rate 0.265, κ 3.07, η_e 1.3e-3, ρ* 0.055, β 0.044, τ_link 190.
- **Selected LBN band:** 5–95%.
- **Average tuning cost per run:** SGD 53 s, LBN 69 s, CBP 367 s, UPGD 472 s.

## Findings
Validation split, 5 seeds, mean ± sd. P is current-task accuracy over tasks 81–100; R is mean accuracy over all 100 tasks at the end.

| Method | P | R |
|---|---|---|
| SGD | 92.61 ± 0.09 | 43.35 ± 1.40 |
| EWC (online) | 92.73 ± 0.10 | 44.49 ± 0.80 |
| UPGD | 93.00 ± 0.12 | 40.42 ± 0.85 |
| LBN | 91.18 ± 0.16 | 34.42 ± 0.60 |
| CBP | 92.72 ± 0.11 | 43.04 ± 1.04 |
| **EXC** | **90.35 ± 0.32** | **51.31 ± 2.56** |
| EXC without use trace | 90.88 ± 0.24 | 31.53 ± 1.90 |
| EXC without homeostasis | 92.13 ± 0.14 | 40.22 ± 1.36 |
| EXC without boost | 90.40 ± 0.22 | 52.97 ± 3.21 |

Pre-registered checks (`results/partA_checks.csv`):
- **A1 plasticity, FAIL.** EXC's P is 90.35. The threshold is max(LBN 91.18, CBP 92.72) − 1 = 91.72, so EXC is 1.37 points short.
- **A2 retention, PASS.** R minus LBN: +16.89 [13.42, 20.36]. R minus UPGD: +10.89 [6.88, 14.89].
- **A3 mechanism, PASS.** R minus the ablation without the use trace: +19.78 [14.81, 24.75].
- **A4 lesion, PASS on every seed.** Silencing the 10% of units whose use trace grew most during task 50 drops task-50 accuracy by 79–81 points. Random 10% sets drop it by 4.7–8.9 points.

Observations. These are descriptive and not part of the verdict.
- EXC has the highest retention of every method. It is 6.8 points above the best baseline (online EWC), which was not a pre-registered comparison.
- EXC pays for that in plasticity: 2.4 points of P against SGD, 2.4 against CBP and 2.7 against UPGD. Its current-task accuracy peaks around task 50 (about 92.4) and falls to about 90.4 by task 100.
  - Layer 0 has a mean plasticity p of 0.29 at the end, so capacity is being used up.
  - This is the weak spot we wrote down in advance (the use trace never decays).
- **Homeostasis is a trade-off here, not a free gain.** Without it, P rises to 92.13 but R falls to 40.22. The tuned target rate (5.5%) makes the units sparse. That reduces interference but also lowers plasticity.
- **The boost does not help retention in Part A.** Without it, R is 52.97 against 51.31 for EXC. Its role is linking, which Part B tests.
- **This stream barely shows loss of plasticity.** Plain SGD still reaches P = 92.6 at tasks 81–100. A1 is therefore effectively a comparison with plain SGD's plasticity.
- **LBN does worse than SGD here.** The LBN paper places batch normalisation before the offset, and our pre-registered network has none. This is a limitation of the comparison, not evidence against LBN.

**Status against the locked verdict rules:** GO is no longer possible, because A1 failed. The Part A "narrow" rule needs A1 to A3, so it is not met either. NO-GO needs A2 and B1 both to fail, and A2 passed. The final verdict waits for Part B. If the combination that comes out is not covered by the rules, the study closes as **closed-inconclusive**, and any narrower claim will be labelled post hoc.

## Next
- [ ] Part B: run 20261210-0402-server-partB is tuning (1,370 of 3,200 at 08:50; about 285 runs per hour). Expected to finish in the late afternoon, including confirmation.
- [ ] Score B1 and B2, apply the verdict rules, then write FINDINGS.

# 2026-12-09 — Part B implemented; its implementation choices fixed before any Part B run
Study: x1-excitability-pilot · Author: Dewmina Wijekoon · Host: laptop · Commit: (to be pushed) · Runs: none for Part B

## Run
No Part B runs. Code added:
- `exccl/resnet.py`, `exccl/hat.py`, `exccl/cifar_pairs.py`
- `experiments/x1_link.py`, `x1b_select.py`, `x1b_analyse.py`, `run_x1b.sh`
- `tests/test_partb.py`. The whole suite passes (41 tests). One test checks that HAT keeps the first task's outputs exactly when batch-norm statistics are frozen, which exercises its gradient conditioning across the residual shortcuts.

Part A (run 20261209-1836-server-partA) is still tuning.

## Findings
These decisions are fixed now, before any Part B result exists.
- **Correction of an arithmetic error in the registered text.** It says "2,000 images (2,250 train images minus a 250-image validation split)", but a CIFAR-100 superclass has 2,500 training images. We keep the operative sizes: 2,000 for training and 250 for validation, taken by a fixed split seeded by the superclass index. The remaining 250 images are unused. The test split is never loaded.
- **Training (all methods).**
  - Batch size 64; 31 batches per epoch.
  - Random crop (pad 4) and horizontal flip.
  - Normalisation with CIFAR-100 channel statistics.
  - SGD with momentum 0.9, except where noted below. No weight decay, no schedule.
  - Batch normalisation running statistics are shared across tasks for every method. This affects all methods equally, and it means HAT is not forget-free here.
- **Units.** Every ReLU position in the reduced ResNet-18 is a unit layer, 17 in total.
  - A residual block's output unit owns conv2, bn2 and, where present, the shortcut conv and its batch norm.
  - EXC scales the gradients of all of a unit's feeders, including the batch-norm scale and shift.
- **Baselines.**
  - **Fine-tuning:** SGD.
  - **EWC:** classic task-aware EWC. Part B has task boundaries, as task-incremental learning does. It uses a diagonal empirical Fisher from 32 batches of the first task's training data, computed on the shared parameters only. λ is searched over [1, 1e4].
  - **UPGD:** the official optimiser, given the shared weights plus only the current task's head. The official code crashes on parameters without gradients, and it would otherwise perturb the inactive head with noise.
  - **HAT** (Serra et al. 2018):
    - one gate per unit and task
    - s annealed within each epoch to s_max, chosen from {100, 200, 400}
    - c searched over [0.1, 2.5]
    - weight-gradient conditioning by min(output-unit gate, input-unit gate), with embedding compensation and the clamps from the paper
    - plain SGD with no momentum, as in the paper, because momentum would keep moving earlier tasks' weights
- **Tuning.**
  - 40 seeded configurations per method, on tuning seeds 0 and 1, run on all 8 pairs.
  - Selection objective: mean over the 16 pair-seed runs of (first-task accuracy after the second task + second-task accuracy) / 2.
  - Learning rate is searched over [1e-3, 1e-1]. The EXC search space is the same as in Part A.
  - The two EXC ablations reuse EXC's chosen configuration.
  - A run whose loss diverges counts at chance (20%) during tuning.
- **Forward transfer.** Scratch runs use the same method, configuration and seed, trained on the second task alone with the same budget. They are run for every method at confirmation, but only EXC and its two ablations enter B1.

## Next
- [x] Pushed as 0e8f858 and pulled on the server. The pull only added Part B files, so it did not affect the running Part A jobs. `test_partb.py` passes on the server (15).
- **Timing check:** one EXC pair with its scratch run (config 0, tuning seed 0, temporary directory, discarded) took 67 s while sharing the GPU with Part A and e1b.
- **Queued:** tmux `x1b` waits for Part A's driver to exit, then runs `python3 tools/record.py run x1-excitability-pilot --tag partB -- experiments/run_x1b.sh all`. Environment: `~/exccl_env.sh`, with `EXCCL_CIFAR100=~/NeuroPulseCo/ASF-S/cifar100/data`.

# 2026-12-09 — Part A launched on the server (tuning → selection → confirmation → analysis)
Study: x1-excitability-pilot · Author: Dewmina Wijekoon · Host: server · Commit: 50fd59a · Runs: 20261209-1832-server-partA

## Run
| What | Detail |
|---|---|
| Command | `python3 tools/record.py run x1-excitability-pilot --tag partA -- experiments/run_x1a.sh all` |
| Session | tmux `x1a` |
| Environment | `~/exccl_env.sh` (cifar10 venv: torch 2.5.1+cu121; `EXCCL_DATA=~/exccl_data`; `JOBS=3`) |
| Outputs | `~/np_outputs/Excitability-CL/x1-excitability-pilot/20261209-1832-server-partA/{tune,confirm,results}` |
| Tests | 25 passed on the server |
| Timing check | A 10-task smoke run of EXC (config 0, tuning seed 0, temporary directory, discarded) took 6 s of training while e1b was using the GPU. That makes the full Part A (480 tuning runs plus 45 confirmation runs) about 4–6 h with 3 parallel jobs. |

It runs alongside eAFC e1b, which slows both; neither result depends on timing.

## Findings
- **Aborted after about 1 minute** because the GPU ran out of memory (CUDA OOM). The first tuning runs failed (sgd configs 0–2, seed 1), and no result file was written.
- **Cause, a bug in the runner:** it cached every task's permuted validation set on the GPU. That is 31 MB per task, about 3 GB per process over 100 tasks, with 3 processes running beside e1b (2 GB).
- **Fix:** keep one unpermuted validation copy on the device and permute it per evaluation. A test was added (26 pass). Results are unaffected: the same images and permutations are used.
- The session was killed by hand, so this run's `run.yaml` may lack `finished` and `exit_code`. Treat it as aborted; nothing from it is used.

## Next
- [ ] Owner pushes the fix, then relaunch as a new run with the same command.
- [ ] Build Part B meanwhile.

# 2026-12-09 — Success criterion approved and locked; implementation choices recorded before any run
Study: x1-excitability-pilot · Author: Dewmina Wijekoon · Host: laptop · Commit: 4a1ab03 · Runs: none

## Run
No runs. The owner approved the success criterion in study.yaml on 2026-12-09, and it is now locked.

## Findings
The criterion leaves some implementation details open. They are fixed here, before any tuning or result exists.
- **Selection objective.** Hyperparameter tuning picks each method's configuration by the mean of plasticity P and retention R, averaged over tuning seeds 0 and 1.
  - Ablations of EXC reuse EXC's selected configuration with one component switched off. They are not tuned on their own, which is standard ablation practice.
- **Search budget.** Each method gets 40 random configurations, drawn from a fixed, seeded search space (`exccl/baselines.py`). The learning-rate range is the same for every method.
  - Load Balancing Neurons (LBN) searches only its target band, from {5–95%, 20–80%, 40–60%, 49–51%}. Its step size (0.001) and momentum (0.99) stay fixed, as in the paper, which reports that only the band needs tuning.
- **Baseline code.**
  - UPGD is the authors' reference optimizer, copied verbatim (MIT licence).
  - Continual backpropagation is `CBPLinear` from the official loss-of-plasticity repository, copied verbatim (MIT).
  - LBN is Algorithm 1 of arXiv:2611.32691, copied verbatim.
  - EWC is the task-free online EWC from the UPGD repository, copied verbatim (MIT). Task-free is required because no method receives task labels.
- **Part A network.** The multilayer perceptron has no normalisation layers for any method, so every method gets the same network. The LBN paper places batch normalisation before its offset. We do not, because the pre-registered network has none.
- **How the EXC text is implemented.**
  - The firing rate is measured on the shifted input, z + e + a, which is what the rectifier sees. This matches LBN.
  - The gradient magnitude is the mean of |∂L/∂h_j| over the batch (and over positions in convolutional layers).
  - The use trace adds rate × gradient magnitude after every batch and never decays.
  - The running rate r̄ starts at the target ρ*, with momentum 0.99.
  - "Set to β × normalised recent gradient magnitude, decaying with τ_link" is implemented as a = max(a·exp(−1/τ_link), β·g/max(g)), where max(g) is taken within the layer. The boost can therefore linger after the gradient falls, which is the point of it.
  - The random-overlap control gives each layer the same boost values, sent through a fixed, seeded random permutation of its units.
  - The plasticity p_j scales the gradients of the weight and bias entering unit j, and of the unit's batch-normalisation scale and shift where those exist.
  - The output layer has no unit state for any method.
- **Lesion check A4.** The units are all hidden units of both layers pooled together, ranked by how much their use trace grew during task 50. "Silenced" means the unit's output is forced to zero.

## Next
- [x] Implement `exccl` with unit tests. The tests (25 passing) cover:
  - EXC with all states at zero equals ReLU;
  - a protected unit's weights do not move;
  - homeostasis revives a silent plastic unit but leaves a protected unit alone;
  - the boost decays at the stated rate;
  - the random-boost control keeps the same values on other units;
  - lesion masks are exact;
  - LBN follows the paper's rule;
  - stream determinism and a disjoint validation split;
  - every method and ablation runs a short stream;
  - evaluation leaves CBP's state untouched.
- [x] **κ range set from the use-trace scale.** Tuning seed 0, first 5 tasks, protection off, learning rate 0.01 and 0.1.
  - Per-task growth of u: median 0.02–0.07; 90th percentile 0.06–0.15.
  - κ is therefore searched log-uniformly over [1e-3, 30], from frozen after one task of use to about 75% plastic after 100 tasks.
  - Fixed before tuning.
- **Deviation (implementation, applies to every method):** each task uses 312 full batches of 32, which is 9,984 of the 10,000 drawn images. The official CBPLinear needs a constant batch size.
- **Guard:** evaluation saves and restores CBPLinear's forward-hook feature log, so validation images never leak into its utility estimates.
- [ ] The owner commits and pushes. Then: time one run on the server, and start `experiments/run_x1a.sh tune` once e1b has released the GPU.
- [ ] Part B: CIFAR-100 superclass pairs, reduced ResNet-18, HAT, and the `x1_link.py` runner.

# 2026-12-09 — Study drafted after the literature sweep and novelty check; criteria await approval
Study: x1-excitability-pilot · Author: Dewmina Wijekoon · Host: laptop · Commit: none (repo not yet committed) · Runs: none

## Run
No runs. Literature sweep (three search agents) and a novelty check (one agent), recorded in the knowledge-base repo:
`gaps.md` and `hypotheses/H-excitability.md`.

## Findings
- **Novelty check: narrowed, not killed.**
  - Homeostatic per-neuron thresholds for plasticity already exist: Load Balancing Neurons, arXiv:2611.32691.
  - A single utility state for protection plus plasticity exists: UPGD, ICLR 2024.
  - Activation-based allocation with task boundaries exists: NISPA, ICML 2022.
  - Still open: linking through a transient excitability boost, allocation without task boundaries, and all of these in one mechanism.
- **Design change from the check.** A plain homeostat pulls heavily used units back to the setpoint, which fights protection. So EXC uses two variables:
  - a homeostatic threshold that acts only on plastic units;
  - a slow use trace that sets plasticity.
  This also fits Climer et al. 2025: more excitable cells are more stable.
- **Drafted** the success criterion: parts A1–A4 and B1–B2, plus the verdict rules. Status stays `planned` until the owner approves it.

## Next
- [ ] Owner approves or edits the success criterion. It is locked from then on.
- [ ] Implement `exccl` (layers, streams, baselines, metrics) with unit tests, on the laptop CPU.
- [ ] Check that the code for the baselines runs: UPGD, CBP, LBN Algorithm 1, HAT, EWC.
- [ ] Tuning runs (seeds 0 and 1), then confirmation runs (seeds 42–46) on the server.
