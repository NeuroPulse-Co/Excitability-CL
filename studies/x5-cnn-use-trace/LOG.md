<!-- Lab log for study `x5-cnn-use-trace`. Newest entry first.
     Add an entry with `record.py log x5-cnn-use-trace`; the format is in standards/RECORDS.md. -->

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
