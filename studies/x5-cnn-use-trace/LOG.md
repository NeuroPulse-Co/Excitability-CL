<!-- Lab log for study `x5-cnn-use-trace`. Newest entry first.
     Add an entry with `record.py log x5-cnn-use-trace`; the format is in standards/RECORDS.md. -->

# 2026-12-18 — Stage A: NO-GO. Lesion validity does not predict protection (A1 ABSENT) and no measure protects better than random (A2 fails); stage B not run
Study: x5-cnn-use-trace · Author: Dewmina Wijekoon · Host: intellisense08-EWISPro9900G · Commit: c2294fe · Runs: 20261217-2113-intellisense08-EWISPro9900G-stageA

## Run
- `experiments/x5_stageA.py --seeds 42 43 44 45 46 --pairs 0 1`: 10 (pair, seed) blocks, 139 min, exit 0, clean tree.
- Results rsynced to `runs/20261217-2113-intellisense08-EWISPro9900G-stageA/results/` and scored with
  `experiments/x5_stageA_analyse.py`, which wrote `results/stageA_checks.json`.
- Leak control on real data: the all-frozen arm's forgetting is exactly 0.0 in all 10 blocks.
- Task A accuracy is 66.1 (5 classes, chance 20). No-protection forgetting is 20.2 (range 3.2–31.2). Freezing
  everything costs task B 15.6 points (75.7 → 60.1).

## Findings
- **A1 ABSENT:** Spearman(lesion damage, protection) within budget, mean over seeds 0.013, 95% CI [−0.099, 0.126].
  The upper end is below the 0.3 line.
- **A2 fails:** at b = 30%, protection of each measure's top set minus random's mean, n = 5 seeds:

  | Measure | Difference | 95% CI |
  |---|---|---|
  | fisher | +1.96 | [−3.81, 7.72] |
  | taylor | +1.76 | [−4.01, 7.52] |
  | use | +1.36 | [−2.87, 5.59] |
  | magnitude | +1.24 | [−1.98, 4.45] |
  | act | +0.88 | [−3.45, 5.20] |

  One-sided p is 0.17–0.30, and none survives Holm.
- **Verdict by the pre-registered rules: NO-GO (closed-negative).** By the stopping rule, stage B is not run.
- Reported, not in the verdict:
  - Ranking at b = 30% by protection: fisher 6.52, taylor 6.32, use 5.92, magnitude 5.80, oracle 5.60, act 5.44,
    random 4.56. Every measure is about 1–2 points above random, with seed noise several times larger.
  - The lesion oracle does not protect best (5.60, fifth of six measures).
  - Zero-ablation A1 is 0.046 [−0.133, 0.226], also ABSENT.
- **Ceiling artefact in the design (it does not change the verdict):**
  - At b = 30% and 50%, almost every set, random included, drives task A to chance: lesion damage ≈ 46 points against
    the 66.1 − 20 = 46.1 available.
  - So lesion hardly varies across sets (mean SD 2.15 and 0.30 points). There are 8 constant cells, which the
    registered code scores as rho = 0.
  - Only b = 10% discriminates. There the measures do 31–36 points of damage against random's 21.8, so they are
    lesion-valid. The descriptive A1 at b = 10% alone is 0.174 [0.009, 0.340], which would be PARTIAL.
  - A2 fails independently of this, so the verdict is NO-GO under every variant (NaN cells dropped: 0.028
    [−0.112, 0.168]).
- **A2 is underpowered (added after a robustness check, same day):** every measure's mean protection is above random
  at every budget (18 of 18, +0.3 to +2.9 points), but accuracies are measured on 250 validation images per task
  (±3.0 points), random sets of equal size differ by about 3 points, and at the observed effect (+1.96, seed SD 4.65)
  the registered test would need about 30–50 seeds. So A2 means "not detected", not "absent". A1 is a clear negative.
- **Reading (point estimates; see the power caveat above): how many channels are frozen matters much more than which.**
  - Freezing a set cuts forgetting roughly in proportion to its size, whatever the measure: protection is about 2,
    5.5 and 10 points at 10%, 30% and 50%.
  - The measures that identify the most damaging channels do not protect more.
  - This matches diagnostic 2 (use, taylor and random within noise) and the warning in "Is Oracle Pruning the True
    Oracle?" (2024).

## Next
- [x] Stage A scored; verdict NO-GO; stage B not run (stopping rule).
- [ ] Owner: confirm the close, then discuss direction (owner's rule: revisit direction only when a study closes).
- [ ] Owner: commit the stage A run folder, this entry, study.yaml and FINDINGS.md. The stage B code
  (`exccl/x5b.py`, `experiments/x5_stageB.py`, the driver and tests) stays as written but unused.

# 2026-12-17 — study.yaml redrafted: two stages, headline is lesion validity vs protection (awaiting approval)
Study: x5-cnn-use-trace · Author: Dewmina Wijekoon · Host: laptop · Commit: — · Runs: —

## Run
- No runs. study.yaml rewritten after discussion with the owner (x5 first; discuss direction after it closes).

## Findings
- Changes from the 2026-12-15 draft: shared BN (per-task BN dropped); headline question changed from "does the use-trace gate carry over" to "does lesion validity predict protection"; two stages:
  - Stage A, 2 tasks, set-level: 6 measures (use, taylor, act, fisher, magnitude, lesion oracle) + random sets, 3 budgets; lesion damage (mean-ablation) and protection (forgetting reduction from freezing the set) measured on the same sets; A1 = within-budget Spearman, A2 = best measure beats random (stopping rule).
  - Stage B, 20 tasks: hard freeze with equal per-task share by the best stage-A measures, random, use; soft use gate; SGD, EWC, SI, NPC, PackNet. Held-out 10-task order.
- Decisions taken by default (owner may change): AGS-CL represented by the activation measure, UCL not implemented; domain-incremental setting left to a later study; class-incremental readout reported as exploratory.
- Known weakness: the "inout" freeze leaves free→frozen inputs changeable (leak), identical for all measures; PackNet's masking is the only leak-free arm.

- **Owner decisions (2026-12-17):** "don't let any leak, do the study full with making no mistakes". Chosen: fix every artefact leak in all arms, keep stage A's partial freeze (its remaining change is the measured forgetting), make stage B's freeze arms fully leak-free isolation; keep the A2 stopping rule.
- Leak audit of the diagnostic-2 freeze: (1) shared BN running statistics of frozen channels kept updating (the 4.4-point "all frozen" floor); (2) momentum/weight decay: not a leak there (new optimiser per task, no decay) but now guarded by snapshot restore; (3) no exactness check existed. Two further leak paths found for leak-free isolation: identity shortcuts in the ResNet (channels joined by a shortcut must share an owner) and shared BN statistics across tasks (isolation arms use per-task BN). Also fixed: the oracle measure now uses training images, not validation.
- study.yaml updated with the leak-control, partial-freeze and isolation specifications, and the checks (bit-identical frozen tensors; "all" arm forgetting < 0.1; old-task logits unchanged within 1e-4).

- A2 corrected before any data: testing the "best" measure picked from the same data inflates the result; now each of the five non-oracle measures is tested against random (one-sided paired t, Holm over five, alpha 0.05).
- Stage A code written: `exccl/x5a.py` (ProbeUnit, FreezableBN2d, Freezer with grad masking + snapshot restore + bit-identity check, measures incl. oracle on training images), `experiments/x5_stageA.py` (runner, resumable, deterministic cuDNN, `--timing` mode reports seconds only, uses seed 0), `experiments/x5_stageA_analyse.py` (A1, A2 as pre-registered).
- Tests: `tests/test_x5a.py`, 16 tests, full suite 132 + new pass. They cover: FreezableBN equals BatchNorm2d when nothing is frozen; frozen BN channels keep and use stored stats; freezer bit-identity with momentum and with weight decay; all-frozen gives identical old-task outputs; the check detects movement; mean/zero ablation and clearing; oracle equals a manual lesion; set sizes; end-to-end runner on fake tasks (protection arithmetic, determinism); analyser STRONG/ABSENT on synthetic data; Holm.
- Bug caught by the tests before any run: the channel-means forward hook returned a value, which PyTorch uses as the module output; it would have corrupted the ablation means. Fixed.

## Next
- [x] Owner pushed the criteria and code (commit c2294fe), taken as approval of the criteria (2026-12-17). Criteria locked.
- [x] Server: pulled c2294fe; `tests/test_x5a.py` 16 passed (Python 3.10).
- [x] Timing run `20261217-2057-intellisense08-EWISPro9900G-stageA-timing` (seed 0, not a confirmation seed; seconds only, exit 0): task A + measures 97 s (oracle 81 s), 9.0 s per protection run, about 820 s per (pair, seed), so about 2.3 GPU-hours for stage A. Under the 10-hour cap: no reductions. The all-frozen leak assertion passed on real data.
- [ ] Stage A running: tmux `x5stageA`, started 21:13, run tag `stageA`. First (pair, seed) block done at about 14 min, as projected.
- [x] Stage B code written while stage A runs (no stage B data exists): `exccl/x5b.py` (IsoUnit, TaskBN2d, residual groups, ChannelIso, WeightIso = PackNet, snapshot restore, logit check), `experiments/x5_stageB.py` (one run; soft arms through `x5_run.run_cnn` at 10 epochs; `build_cnn` gained a `bn` option, default unchanged), `experiments/x5_stageB_driver.py` (tune / select / confirm / analyse; refuses to run if A2 failed). Tests `tests/test_x5b.py` (20): residual groups, equal shares, per-task BN rows, exactly zero forgetting and logit drift <= 1e-4 over a 3-task stream for iso_use / fisher / magnitude / random and PackNet, the leak and frozen checks detect deliberate movement, isolation still trains free channels, config spaces, soft arms with either BN mode, driver stopping rule and B1/B2 arithmetic. Full suite: 156 pass.
- Implementation details the criteria left open, fixed now before any stage B data: tuning objective = mean ACC over the first 5 main tasks and seeds 0-1; soft arms reuse the existing seeded x5 search spaces (first 12 configurations) with BN mode alternating shared/per-task by index; isolation arms draw lr log-uniformly from [1e-3, 1e-1]; free channels/weights keep their values between tasks (not re-initialised), as in PackNet; B2's "best" arms are chosen by mean main ACC (B2 is descriptive only).
- [ ] Implement: measures (fisher, magnitude, oracle), mean-ablation lesion, set-level stage A runner, per-task-share freeze, PackNet; tests.
- [ ] Timing run, then stage A on the server.

# 2026-12-17 — Closest work read in full (UCL, AGS-CL, PackNet): novelty narrower than claimed; lesion check already exists in AGS-CL
Study: x5-cnn-use-trace · Author: Dewmina Wijekoon · Host: laptop · Commit: — · Runs: —

## Run
- No runs. Cards rewritten from full text (agent): `knowledge-base/papers/{ahn-2019-ucl,jung-2020-ags-cl,mallya-2018-packnet}.md`; synthesis `knowledge-base/research_notes/x5-closest-work.md`. NPC AAAI version not reachable; card unchanged (arXiv v1 read).

## Findings
- **AGS-CL already lesion-tests its importance measure** (pruning by highest vs lowest vs random importance). So "lesion-validate importance before protecting" is not new as a check. What may still be open: whether lesion validity *across measures* predicts protection quality. Not yet searched.
- AGS-CL importance is mean ReLU activation (our firing-rate factor without the gradient); it freezes important nodes and zeroes the outgoing weights of unimportant ones. Our diagnostic-2 freeze lacks that step: frozen channels still receive input from changing free channels, a likely source of the leftover 5.6 forgetting.
- UCL protects incoming and outgoing weights; its ablation shows incoming-only forgets more. It also has an explicit plasticity-restoring term; without it accuracy collapses after about 3 tasks. Our no-decay soft gate can only close: most predictable failure over 20 tasks.
- PackNet: masks later-task weights at inference (forgetting exactly 0 by construction); BN frozen after task 1; magnitude never compared with random. Its channel-level (Taylor) variant did much worse than weight-level magnitude.
- No paper tests 20 tasks or a ResNet on CIFAR. Nearest reference: 10-task Split CIFAR-100, 6-conv no-BN net: AGS-CL 64.1, UCL 63.4, EWC ≈ 60.
- Disagreement with the agent's recommendation of per-task BN for every arm: diagnostic 1 showed per-task statistics raise forgetting under partial protection (27.5 vs 11.2 shared). Redraft keeps shared BN, with BN frozen after task 1 as a robustness check.
- A 70% freeze after task 1 cannot reach 20 tasks; the freeze budget per task must be a pre-registered schedule.

- **Novelty check (agent, `knowledge-base/research_notes/lesion-vs-protection-novelty.md`): open but narrow.** No 2015–2026 work measures both lesion damage and forgetting reduction across several importance measures and relates them. Each half exists alone: AGS-CL lesion-tests one measure (and names comparing measures as future work); Yang 2024 does the same for LLM task neurons; van de Ven 2025, TriRE 2023 and Sun 2026 compare measures on forgetting without lesions. "Is Oracle Pruning the True Oracle?" (2024) warns lesion damage need not predict later outcomes. Use distinct measures (not EWC/MAS/SI, which approximate each other).

## Next
- [x] Literature check: open, narrow (above).
- [ ] Redraft study.yaml with the owner.

# 2026-12-16 — Design direction before redraft: hard isolation as the main arm, lesion validity vs protection as the analysis; closest work being read in full
Study: x5-cnn-use-trace · Author: Dewmina Wijekoon · Host: laptop · Commit: — · Runs: —

## Run
- No runs. Supervisor emailed with the feasibility results and links (2026-12-16).
- Reading in progress (rule 3, before locking): UCL (Ahn 2019), AGS-CL (Jung 2020), PackNet (Mallya 2018) in full; NPC card already read from arXiv v1.

## Findings
- study.yaml (first draft, 2026-12-15) is outdated: it specifies per-task BN, which diagnostics 1 and 2 showed is harmful. It will be redrafted and approved before any result-producing run.
- Proposed direction for the redraft (owner to approve):
  - Setting: reduced ResNet-18, **shared BN**, Split CIFAR-100 20 tasks (task-incremental, multi-head) plus a held-out 10-task order.
  - Main arms: **hard freeze with a per-task budget** of still-free channels, ranked by use / Taylor / activation / random; baselines PackNet, EWC, SI, SGD. Diagnostic 2 is the reason: the hard freeze worked, the soft gate is untested with shared BN.
  - Secondary arms: soft gate (use trace, NPC), the version that works online without task boundaries.
  - Measures: ACC, forgetting, plasticity, capacity left at task 20; analysis: **does an importance measure's lesion validity predict its protection quality?** This holds whatever the use-vs-Taylor outcome.
  - Excitability parts (threshold, boost, linking) are dropped.
- From the NPC card: NPC replaced BN with instance norm because BN statistics drift across tasks (consistent with our diagnostics), and tested only 5 tasks.
- Domain-incremental online stream: a separate study after x5, not inside it (one question at a time).
- d1 is unchanged by x5 (owner decision). If the use idea ever goes to the edge, an activation-only trace (forward pass, no labels) is the better fit.

## Next
- [ ] Finish reading cards; write `knowledge-base/research_notes/x5-closest-work.md`.
- [ ] Redraft study.yaml; owner approves criteria.
- [ ] Implement PackNet and the per-task-budget freeze; tests; then phase 1 on the server.

# 2026-12-15 — Diagnostic 2 (exploratory): with shared batch norm, use-trace channel protection works; diagnostic 1's negative was mostly a per-task-BN artefact
Study: x5-cnn-use-trace · Author: Dewmina Wijekoon · Host: server · Commit: 42669c9 · Runs: 20261215-2038-intellisense08-EWISPro9900G-diag2

## Run
- `experiments/x5_diag2.py --seeds 0 1 2 3 4`: two tasks, **shared** BatchNorm, 10 epochs per task, about 2 min per seed. Validation only, exploratory.
- Task-1 accuracy is 64.4 (59.6–68.4).

## Findings
**Forgetting of task 1, and task-2 accuracy.** Mean ± sd over 5 seeds.

| Arm | Forgetting | Task-2 acc |
|---|---|---|
| none (SGD) | 15.6 ± 3.6 | 83.0 |
| all frozen (shared-BN drift floor) | 4.4 ± 2.7 | 68.0 |
| EWC λ=10 | 12.3 ± 4.9 | 83.4 |
| EWC λ=100 | 12.8 ± 4.0 | 79.5 |
| EWC λ=1000 | 7.5 ± 3.0 | 76.2 |
| EWC λ=10000 | 44.4 ± 3.3 | 20.0 (diverged) |

**Hard freeze of the top x% of channels per layer.** Forgetting, with task-2 accuracy in brackets:

| Fraction | use (in / inout) | taylor (in / inout) | random (in / inout) |
|---|---|---|---|
| 30% | 11.1 / 9.3 | 11.8 / 10.2 | 14.7 / 14.6 |
| 50% | 9.1 / 6.2 (80.6) | 10.5 / 8.0 | 12.4 / 10.4 |
| 70% | 5.6 (81.5) / 4.1 (80.2) | 7.9 / 5.0 | 9.0 / 5.8 |

**Use minus random, paired 95% CI (forgetting):**

| Setting | Difference |
|---|---|
| 30 in | −3.6 [−7.7, +0.5] |
| 30 inout | −5.3 [−10.8, +0.2] |
| 50 in | −3.3 [−6.6, 0.0] |
| 50 inout | −4.2 [−7.8, −0.6] |
| 70 in | −3.4 [−5.5, −1.3] |
| 70 inout | −1.7 [−5.2, +1.8] |

Taylor 30 in: −3.0 [−4.3, −1.6].

**What this shows:**
- **Which channels are protected matters.** The use trace beats random by about 3–5 points at most fractions, and several CIs exclude 0.
- **Protecting enough of the network works.** Use, 70%, incoming only: forgetting 15.6 → 5.6, near the drift floor of 4.4, at a cost of 1.5 points of task-2 accuracy. That is a better trade than the best EWC (7.5 forgetting for 6.8 points of task-2 accuracy).
- **Path gating (incoming + outgoing) helps by about 2 points on average.** Most CIs include 0.
- **The use trace is as good as or better than Taylor here.**

**Correction to diagnostic 1.** "Channel-level protection does not work" was wrong as a general claim. With per-task BN statistics and 5 epochs it failed. With shared BN and 10 epochs it works. The per-task statistics, which go stale as the weights move, are the likely cause.

**Revised suspects for x1 Part B's CNN failure** (that run used shared BN):
- the soft gate's strength (κ was tuned on an accuracy objective over 2 tasks);
- the homeostatic threshold and boost, which change what units output.

Neither is in x5's plain gate.

**Caveats:**
- Only two tasks.
- A hard freeze chosen after task 1, not EXC's soft gate. Over 20 tasks, freezing 70% per task is not sustainable; capacity is the real question.
- EWC was searched over only 4 values of λ.
- n = 5.

**Implications for the x5 draft:**
- Use shared BN.
- Use a plain gate.
- Focus on protection strength and capacity over 20 tasks, not on the choice of signal.

## Next
- [ ] Redraft the x5 criteria with the owner: shared BN, fewer signal variants, κ range covering strong protection, and capacity measures.

# 2026-12-15 — Diagnostic (exploratory): the signals find the right channels, but freezing 30% of channels does not protect
Study: x5-cnn-use-trace · Author: Dewmina Wijekoon · Host: server · Commit: 415c2c4 · Runs: 20261215-2017-intellisense08-EWISPro9900G-diag

## Run
- `experiments/x5_diag.py --seeds 0 1 2`, on the GPU, about 50 s per seed.
- Two Split CIFAR-100 tasks of 5 classes (x5 main order), reduced ResNet-18, SGD at lr 0.03 with momentum 0.9, 5 epochs per task.
- Validation data only. Exploratory: no criterion, and nothing here is part of x5's verdict.

## Findings
Means over 3 seeds; the seed values are in `x5_diag.json`. Task-1 accuracy after training is 57.3 (54.8–60.8).

**1. The use trace is not mostly early noise.** 26% of it is gathered in the first 20% of steps, only slightly front-loaded. Candidate reason 2 is not supported.

**2. Every signal finds important channels in a CNN.** Silencing the top 10% of channels per layer drops task-1 accuracy by:

| Signal | Drop |
|---|---|
| taylor | 35.9 |
| act | 34.0 |
| use_late | 32.0 |
| use | 31.1 |
| taylor_end | 31.1 |
| act_end | 29.5 |
| fisher_end | 26.4 |
| random | 17.9 |

All signals beat random, and the gaps between signals are within seed noise. The use trace is lesion-valid in the CNN, so the signal is not the problem.

**3. Per-task batch-norm statistics make forgetting worse under plain SGD.**
- Shared BN: forgetting 11.2.
- Restoring task 1's statistics after task 2: 24.8.
- Per-task statistics (part C, "none"): 27.5.

Old statistics no longer match weights that have moved. Per-task statistics only help when the weights are frozen. This argues **against** the x5 draft's per-task BN.

**4. Hard-freezing the top 30% of channels per layer does not reduce forgetting beyond random.**

| Channels frozen | Forgetting | Task-2 accuracy |
|---|---|---|
| none | 27.5 | — |
| random | 23.2 | — |
| use | 25.2 | — |
| taylor_end | 26.4 | — |
| fisher_end | 23.9 | — |
| act | 29.3 | — |
| all shared layers | 0.0 | 62.4 |

The seed spread is about ±8. Even the best signal, with a perfect freeze, barely protects at the channel level. Candidate reason 3 (channel-level protection is too coarse or leaky) is supported.
- A likely mechanism: a frozen channel's inputs come from unfrozen upstream channels, and its output is read by unfrozen downstream weights, so its function still changes.

**Caveats:** 3 seeds, 2 tasks, a low base accuracy, and the B and C models are trained separately.

**Implications for the x5 draft:**
- The phase-1 signal sweep targets the wrong variable.
- Per-task BN should go.
- The question becomes whether *any* per-unit scheme can protect in a CNN: larger fractions, gating outgoing as well as incoming weights (path protection), and EWC as the reference.

## Next
- [ ] A second diagnostic (owner's call):
  - shared BN;
  - freeze fractions of 30%, 50% and 70%;
  - incoming-only vs incoming-and-outgoing gating;
  - EWC at a few λ;
  - 5 seeds.
- [ ] Redraft the x5 criteria with the owner after that.

# 2026-12-15 — Odds reviewed; code for a two-phase design; a diagnostic before locking
Study: x5-cnn-use-trace · Author: Dewmina Wijekoon · Host: laptop · Commit: — · Runs: none

## Run
- No result runs yet.
- **Code, laptop CPU** (38 new tests pass; the x1/x2 tests still pass, 67):
  - `exccl/x5.py`:
    - GatedReLU, with signals use / act / taylor, memory sum / leak, raw or layer-normalised, and a shuffled control;
    - SI, OnlineEWC and TaskBatchNorm2d;
    - Split CIFAR-100 and fast augmentation.
  - `experiments/x5_run.py`, `x5_select.py`, `x5_analyse.py` and `run_x5.sh`.
  - `resnet.py` gains a `norm` factory; the default is unchanged.
- **The owner asked for a two-phase test on neural networks** (MLP and CNN first): explore, then confirm on fresh seeds. The study.yaml criteria are **not** yet rewritten for it; the owner wants to discuss them first.

## Findings
- **Odds reviewed, honestly.** Total for ut_x1 on CNN C1 ≈ 0.35. For the best variant: GO ≈ 0.10, NARROW ≈ 0.20, NO-GO ≈ 0.40, inconclusive ≈ 0.30.
- **Design problems found:**
  - the forgetting phenomenon is not yet checked under per-task BN and multi-head;
  - the tuning budget is unequal across arms with different numbers of hyperparameters;
  - the new baseline code is unverified;
  - phase 1 has a single seed;
  - too much of the outcome space is inconclusive.
- **Candidate reasons for x1 Part B's CNN failure, to test before locking:**
  1. the boost and homeostasis disturbed old tasks;
  2. the trace mostly records early-training gradients;
  3. channel-level protection is too coarse in a CNN;
  4. forgetting sits in batch-norm drift.
- **Diagnostic `experiments/x5_diag.py`** (exploratory, 2 tasks, 3 seeds, validation only). It measures:
  - the early share of the use trace;
  - per-layer lesion drops for each signal against random;
  - forgetting with shared, restored and per-task BN statistics;
  - forgetting when the top 30% of channels by each signal are hard-frozen (with "none", "all" and random as references).

## Next
- [ ] The owner commits and pushes; the server pulls and runs `x5_diag.py` on the GPU.
- [ ] Read the diagnostic, then redraft the x5 criteria with the owner.

# 2026-12-15 — Study drafted after a supervisor's request; prior and two abstracts before any code
Study: x5-cnn-use-trace · Author: Dewmina Wijekoon · Host: laptop · Commit: — · Runs: none

## Run
No runs. Only the draft criteria in study.yaml, which await the owner's approval.

## Findings
- **Why this study.**
  - A supervisor asked us to test the use trace on CNNs, since it worked in a simple network.
  - The owner chose the following (2026-12-15):
    - x5 runs before d1 (one open study at a time), but its result does **not** change d1's design;
    - Split CIFAR-100 with 10–20 tasks;
    - baselines SGD, EWC, SI and UPGD, plus the same gate fed by activation or Taylor;
    - per-task batch-normalisation statistics.
- **What we already know about the use trace in a CNN, from x1 Part B** (exploratory, 2 tasks, shared batch normalisation):
  - Forgetting of the first task, related / unrelated pairs: EXC 21.1 / 18.5, SGD 21.5 / 19.8, EWC 11.0 / 14.2.
  - Part B had no "without use trace" ablation, no lesion check, and was tuned for accuracy, not forgetting.
- **Closest prior work.**
  - **NPC (Paik et al. 2020).** Per-neuron Taylor importance, as an exponential moving average, scales each neuron's learning rate. Tested on CNNs (incremental CIFAR-100, 5 tasks), where it beats EWC and SI. It is the same kind of rule as ours, so it is an arm. A GO would show our variant works, not that the idea is new.
  - **AGS-CL (Jung 2020), UCL (Ahn 2019), CLNP (Golkar 2019).** Node-level importance in CNNs. Their cards are read only at abstract level; read AGS-CL and UCL in full before locking.
- **Prior, written before any result** (uncalibrated):

  | Check | P(pass) | Reason |
  |---|---|---|
  | C1, UT beats SGD | 0.50 | Per-task BN and 20 tasks help; but Part B showed nothing |
  | C2, beats shuffled control | 0.45 | In x1 the trace mattered (removing it cost 20 points); untested in CNNs |
  | C3, lesion check | 0.70 | It passed every seed in the MLP; channel redundancy in CNNs may weaken it |
  | C4, plasticity cost at most 2 | 0.65 | x1's cost was 2.4 over 100 tasks; here there are 20 |
  | C5, within 1 point of the best baseline | 0.25 | EWC and NPC are strong in task-incremental CNNs |
  | GO overall | 0.15–0.20 | |
  | NARROW | 0.25 | |
  | NO-GO | 0.45 | |

- **Abstract if GO (about 150 words).** "A per-unit use trace, accumulating how often a unit fires times how much the loss depends on it, slows the learning of heavily used units. It was first shown to protect a small fully connected network over 100 tasks. Here we test whether it carries over to a convolutional network on 20 Split CIFAR-100 tasks with per-task normalisation statistics. It reduces forgetting compared with plain training, and a control that keeps the same amount of slowing but assigns it to random channels does not. Silencing the channels it marks destroys the tasks they served. It matches EWC, SI, UPGD and NPC within one point at the cost of one number per channel. Compared with the same gate fed by activation or Taylor importance, [result]. A cheap per-channel consolidation rule suitable for small devices."
- **Abstract if NO-GO (about 150 words).** "In a small fully connected network, a per-unit use trace reduced forgetting over 100 tasks and passed lesion checks. A supervisor asked whether this carries over to convolutional networks. On 20 Split CIFAR-100 tasks with per-task normalisation statistics, it does not. Its accuracy is no better than plain training [or no better than a control that slows random channels by the same amount], while EWC and NPC reduce forgetting clearly. [Lesion result.] So the earlier result appears specific to small, wide, fully connected networks, where units are less redundant than CNN channels. The same gate fed by [activation or Taylor] [does / does not] help. We therefore report the MLP result as narrow."
- **Do both abstracts change a decision?** Yes. GO lets the thesis claim use-trace protection beyond MLPs. NO-GO narrows the x1 claim to MLPs. Both answer the supervisor's question. Neither changes d1, by the owner's decision.

## Next
- [ ] The owner approves or edits the criteria in study.yaml.
- [ ] Read AGS-CL and UCL in full (NPC is already read by an agent; a person should check its §3 and Table 2).
- [ ] Code (laptop CPU, tests first):
  - a 20-task stream over Split CIFAR-100;
  - per-task BN statistics;
  - SI;
  - NPC and the gates for convolutional channels;
  - UT-shuffled, UT-act and UT-taylor;
  - the lesion check after task 10.
- [ ] Time a single run on the server before choosing the tuning budget.
