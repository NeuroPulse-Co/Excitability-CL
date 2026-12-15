<!-- Lab log for study `x5-cnn-use-trace`. Newest entry first.
     Add an entry with `record.py log x5-cnn-use-trace`; the format is in standards/RECORDS.md. -->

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
