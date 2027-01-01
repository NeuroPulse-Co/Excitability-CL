<!-- Lab log for study `x8-use-trace-depth`. Newest entry first.
     Add an entry with `record.py log x8-use-trace-depth`; the format is in standards/RECORDS.md. -->

# 2027-01-01 — Plan, before data: does use trace v2 find what a task relies on? (lesion test)
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: laptop · Commit: 1b0c28a · Runs: none

## Run
- Owner decisions: the use trace, or an improved version of it, stays at the centre; comparisons with other methods
  are by-products; measurements are computed exactly, without cost-saving shortcuts.
- Literature check before this plan (knowledge-base report "Protecting directions prior work"): protecting
  directions is established (GPM 2021 and successors); choosing directions by loss sensitivity alone appeared in
  December 2026 (arXiv 2612.30544); no method found chooses directions by activity and sensitivity occurring at the
  same moment. That is what use trace v2 measures.
- Use trace v2: for a direction v (a mixture of a layer's channels), per training step the mean over images and
  positions of |v'h| x |v'g| (h the layer's output, g = dL/dh), summed over training. On a single channel it is
  mean |h g|, not use trace v1 (which averages the two halves separately: fraction on x mean |g|).
- Script `experiments/x8_lesion.py` (new). Training as the task-type check's image network on Split CIFAR (x8_tasks;
  16 tasks, no protection), repeatable GPU arithmetic, seeds 930-932 (this study's calibration seeds). Each task is
  trained twice on the same batches from the same state:
  - pass 1: per unit layer, the activity summary (sum h h'), the dependence summary (sum g g'), their cross summary,
    and a sample of 65,536 (h, g) pairs spread evenly over all steps;
  - search: a full ordered set of directions, each the one with the highest exact use on that sample in the space
    not yet covered (gradient ascent, 300 steps, six starts from the three summaries); the candidates are these
    directions plus the single channels;
  - pass 2: exact use of every candidate summed over all steps and all positions (odd and even steps kept apart);
    the same candidates' halves averaged separately; use trace v1; a fresh sample for the nudge check.
- Direction sets per layer, sizes 3%, 6%, 12% of its channels (at least 1): v2 (candidates by exact use, near-
  duplicates skipped); v2 with halves averaged separately (same candidates; no "same moment" part); v1 (single
  channels by use trace v1); activity half only (top directions of the activity summary; GPM's choice); dependence
  half only (top directions of the dependence summary; the loss-sensitivity choice); random directions.
- Lesion: remove a set from a layer's output on the task's validation images, right after the task, eval mode, its
  own head and batch-norm row. Mean ablation (primary: the part along the set is replaced by its average over the
  task's training images) and zero ablation; one layer at a time and all layers at once; accuracy drop and loss rise.
- Controls: each seed's mean new-task accuracy must equal the task-type check's (0.6965, 0.7196, 0.7116) within
  0.002, and pass 2 must reproduce pass 1's weights exactly (largest difference 0); otherwise the run is unsafe.
- Checks on the laptop before data:
  - removing a single-channel direction equals switching that channel off; mean ablation sets it to its mean;
    near-duplicate candidates are skipped; exact use on a single channel equals mean |h g|;
  - known case: a "trap" direction whose signal and loss reaction occur at different moments has exact use 0.135
    but scores highest (0.790) with the halves averaged separately; the search avoids it and finds a direction with
    exact use 0.517, above the planted direction (0.322) and above the best of 200,000 random directions (0.483);
  - a first search design, maximising the product of the two halves' totals, was rejected in testing: it favoured
    such trap mixtures and was slow;
  - timing: the search takes about 14 minutes per 160-channel layer on the laptop's CPU; the server run (GPU,
    3 seeds sharing it) is estimated at 2-4 hours;
  - smoke test (fake images, 2 tasks, search cut to 5 steps for speed; a code check, not a result): ran end to end
    in 7 minutes on the laptop; pass 2 reproduced pass 1's weights exactly (difference 0); every analysis section
    printed. The real run uses the full 300 search steps.

## Findings
- None yet. How the results will be read, fixed now. Primary measure: accuracy drop, mean ablation, one layer at a
  time, size 6%; mean over layers and tasks per seed, then over the 3 seeds.
  - Candidate list: if the nudge check's median gain is ≤ 0.05, the list is adequate; otherwise v2's results are a
    lower bound (a better search could do more).
  - Floor: if both v2's and random's drops at 6% are below 0.02, single-layer lesions are too weak to separate the
    sets and the all-layers-at-once lesion becomes the primary reading.
  - v2 finds more of what a task relies on than another set if its drop is larger by ≥ 0.02 and it is ahead in all
    3 seeds. Applied against: activity half only, dependence half only, v1, and random (sanity).
  - "At the same moment" matters if v2 beats the halves-averaged-separately set by the same rule.
  - Readings: v2 beats the activity half, the dependence half and v1 → build protection on v2 next, after the
    study's confirmation seeds; v2 within 0.02 of one half → combining the halves adds nothing detectable here;
    v2 within 0.02 of random → the directions it finds are not what the task relies on.
  - Sizes 3% and 12%, zero ablation, loss rise and all-layers lesions are reported; a reversal is noted, not read as
    a finding. These are calibration seeds: a positive result is a first look, not a claim.
- Predictions, written before data (rough): v2 beats v1 (70%); v2 beats the activity half (60%); v2 within 0.02 of
  the dependence half (55%); v2 within 0.02 of the halves averaged separately (60%); every set beats random.

## Next
1. Owner commits and pushes; the server pulls; the run starts in its own tmux session.

# 2027-01-01 — Result: concentrated along directions; room only at the looser threshold
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: server · Commit: e5aeac4 · Runs: 20270101-1023-server-directions-rerun

## Run
- Rerun of the directions check with repeatable GPU arithmetic, otherwise unchanged; seeds 930-932, 3 at a time;
  2.9 minutes, exit code 0, all three result files present. Analysis on the server:
  `runs/20270101-1023-server-directions-rerun/summary.md`.
- Control passed: mean new-task accuracy 0.6965, 0.7196, 0.7116 for seeds 930-932, equal to the task-type check's
  to four decimals (difference 0.0000 each). Per-task accuracies match from task 1.

## Findings
Read by the rules fixed in the plan entry below (trained network, mean ± SD over 3 seeds):
- Main rule, room, at threshold 0.97 (GPM's CIFAR setting): the memory fills 0.76 of each layer's space after task
  1, 0.92 after task 8 and 0.94 after task 16 (rule ≤ 0.80); 14% of layers are ≥ 95% full by task 8 (rule < 50%).
  Not met: at GPM's usual threshold, direction protection would hold almost all of each layer by the end, much like
  heavy freezing.
- At threshold 0.90: 0.47 after task 1, 0.71 after task 8, 0.75 after task 16; no layer ≥ 95% full by task 8. Met:
  at the looser threshold there is room for the stream, at the price of letting up to 10% of each task's activity
  be changed.
- Concentration: the top 6% of directions hold 0.320 ± 0.005 of held-out (centred) activity against 0.081 ± 0.000
  for the top 6% of channels, +0.239 (rule ≥ 0.10). Met. The untrained network shows +0.179 ± 0.017, so most of it
  is built in and +0.060 is learned.
- Dimensions: 90% of (uncentred) activity needs 50% of directions against 88% of channels; 97% needs 79% against
  97%.
- Descriptive: the memory grows little after task 1 (0.76 to 0.94 at 0.97; 0.47 to 0.75 at 0.90): later tasks use
  mostly the same directions as the first. In the untrained network it barely grows at all (0.86 to 0.88 at 0.97).
- So activity that is flat across channels is concentrated along directions, and a direction memory has room for
  16 tasks only at the looser threshold. Limits: directions here are mixtures of a layer's channels, not GPM's
  3 × 3 input patches; the memory is estimated on a network trained without projection, whose later features would
  differ under real protection.

## Next
1. Owner decides: build direction protection (GPM-style projection of each layer's updates away from stored
   directions) at threshold 0.90, possibly also 0.97, and compare with isolation at 6% on the same seeds; or stop
   here.

# 2027-01-01 — Run: directions check, control failed (not read)
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: server · Commit: 305b304 · Runs: 20270101-0958-server-directions

## Run
- `experiments/x8_directions.py run`, seeds 930-932, 3 at a time; 2.7 minutes, exit code 0, all three result files
  present. Analysis run on the server: `runs/20270101-0958-server-directions/summary.md`.
- Control failed. Mean new-task accuracy per seed against the task-type check's: 0.6989 against 0.6965 (+0.0024),
  0.6924 against 0.7196 (−0.0272), 0.7091 against 0.7116 (−0.0025); the plan's limit was 0.002. Per-task accuracies
  already differ at task 1 (seed 931: 0.588 against 0.766).
- Cause: the new script did not set repeatable GPU arithmetic (`cudnn.deterministic = True`, `cudnn.benchmark =
  False`), which x8_tasks sets, so the convolution arithmetic differed and the small differences grew over 16 tasks.
  Nothing else differs between the two training loops. An omission when the script was written.

## Findings
- None. By the plan's rule the run is unsafe and its measures are not read against the rules. The numbers stay in
  the run's `summary.md` as a record of what was produced.

## Next
1. Fix: the script now sets the same two switches before a run. Owner commits and pushes; the check is rerun
   unchanged otherwise, and the control is checked again before anything is read.

# 2027-01-01 — Plan, before data: flat across channels, but concentrated along directions?
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: laptop · Commit: 263a855 · Runs: none

## Run
- Owner asked to try protecting directions (mixtures of channels, as gradient projection methods such as GPM do)
  instead of channels. Nothing in our records has tested this: the ASF-S proposal's gradient-SVD score was never
  implemented, and GPM was listed there only as optional. Before building it, this checks its premise: it only
  helps if a layer's activity is concentrated along few directions and a direction memory has room for 16 tasks.
- Script `experiments/x8_directions.py` (new). Training exactly as the task-type check's image network on Split
  CIFAR (x8_tasks; width 20, per-task batch norm, 16 tasks, 5 epochs, no augmentation, no protection), seeds
  930-932. After each task, on a copy (train-mode batch norm, no updates), 1000 of the task's training images
  (seeded, split alternately into halves) pass through; per unit layer, the second-moment matrix of the output over
  images and positions is kept per half, with sums for a centred version. Same on the untrained network.
- Measures (mean over layers, tasks, seeds): top-6% share of held-out activity for channels and for directions
  (top eigenvectors of the other half); share of dimensions needed for 90% and 97% of held-out activity; uncentred
  (what GPM protects) and centred. GPM-style memory (Saha et al. 2021): after each task, add the fewest new
  directions so the stored basis holds ≥ 0.90 or ≥ 0.97 of that task's activity; share of each layer's space filled
  after tasks 1, 2, 4, 8, 16, and the share of layers ≥ 95% full by task 8. Here the network trains without
  projection, so this estimates how fast such a memory would fill; it is not a run of GPM.
- Directions here are mixtures of a layer's channels (the 1 × 1 view, directly comparable to channel isolation).
  GPM itself protects the space of input patches to each convolution (channels × 3 × 3), which is not measured.
- Control: training is the task-type check's, same seeds, so each seed's mean new-task accuracy must equal that
  run's (0.6965, 0.7196, 0.7116 for seeds 930-932) within 0.002, or the run is reported as unsafe.
- Checks on known data (laptop): evenly spread data gives the even share for both; data along 2 hidden directions
  gives directions 0.99 against channels 0.30; a repeated task adds nothing to the memory. Smoke test on fake images:
  the uncentred direction share is large (about 0.42) even in the untrained network, because outputs after the ReLU
  are never negative and one mean direction holds much of the activity in any network. So the uncentred share is
  not read as evidence; room and the centred share are.

## Findings
- None yet. How the results will be read, fixed now (trained network, mean over seeds):
  - Main rule, room: at threshold 0.97 (GPM's CIFAR setting), direction protection has room for the stream if the
    mean share of space filled after task 16 is ≤ 0.80 and fewer than half the layers are ≥ 95% full by task 8.
    Then building direction protection is the next step. If most layers are ≥ 95% full by task 8, direction
    protection at that threshold would leave late tasks almost nothing to learn with, like heavy freezing; the same
    is read at 0.90 to see whether a lower threshold leaves room.
  - Concentration (supporting): centred top-6% share, directions − channels, is reported against the untrained
    network's; a difference ≥ 0.10 above channels counts as concentrated; the part above the untrained network's
    difference is the learned part.
  - Dimensions: directions for 90% of (uncentred) activity against channels for the same, as a direct comparison of
    how much of a layer must be held to keep a task.

## Next
1. Owner commits and pushes; the server pulls; the run starts in its own tmux session.

# 2027-01-01 — Result: batch norm explains about two thirds of the gap
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: server · Commit: a55331d · Runs: 20270101-0205-server-bn

## Run
- `experiments/x8_tasks.py run --net mlpbn`, permuted MNIST and Split CIFAR, seeds 930-932, plus the control;
  3 at a time; 1.2 minutes, exit code 0, all 7 result files present.
- Analysed together with the task-type check's two runs, on the server: `runs/20270101-0205-server-bn/summary.md`.
- Control: the plain neuron network on permuted MNIST, seed 930, run again, matches the earlier run exactly (mean
  accuracy 0.9358 both, largest per-task difference 0.0000; cross-validated top-6% share 0.126 both, 0.149
  untrained). The comparison is safe.

## Findings
Read by the rules fixed in the plan entry below (cross-validated top-6% share, mean ± SD over 3 seeds; gap =
neurons − channels):

| | neurons | neurons + batch norm | channels | share of the gap batch norm closes |
|---|---|---|---|---|
| Split CIFAR, trained | 0.137 ± 0.000 | 0.097 ± 0.000 | 0.076 ± 0.002 | 0.65 |
| Split CIFAR, untrained | 0.122 | 0.092 | 0.068 | 0.55 |
| permuted MNIST, trained | 0.126 ± 0.001 | 0.094 ± 0.000 | 0.073 ± 0.000 | 0.61 |
| permuted MNIST, untrained | 0.149 | 0.092 | 0.068 | 0.71 |

- Split CIFAR, trained: batch norm lowers the neuron network's share by 0.039 (rule ≥ 0.03) and closes 65% of the
  gap (rule ≥ 50%; "most of it" needs ≥ 80%). Met: batch norm is the main single reason, but not all of it.
- Untrained: it closes 55% (Split CIFAR) and 71% (permuted MNIST), so its effect is built in, as the network effect
  was.
- Permuted MNIST, trained: 0.033 lower, 61% of the gap. Same reading.
- Accuracy does not drop with batch norm: 0.663 against 0.660 (Split CIFAR), 0.965 against 0.934 (permuted MNIST).
- Descriptive: with batch norm, no neuron is on < 10% or > 90% of the time (60% were, after permuted MNIST without
  it), and half the use sits in 39-40% of neurons instead of 31%. Batch norm removes the almost-always-on and
  almost-always-off neurons, which is most of what made the neuron network uneven.
- The remaining third of the gap (neurons with batch norm 0.097 against channels 0.076 on Split CIFAR) belongs to
  the other differences, not separated here: convolution (one channel shared over all positions), depth and
  residual paths, unit count per layer.
- Correction to the parts check's reading: that check ruled out batch norm's learned scale; this one shows the
  normalisation itself (centring each unit on every batch) does flatten the use trace.

## Next
1. Owner decides: the steering test drafted in conversation (isolation where each new task changes only chosen
   free channels from the first step: least used against random, both against today's train-then-cut), or other
   x8 directions.

# 2026-12-31 — Plan, before data: does batch norm make the use trace flat?
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: laptop · Commit: 01fc8c6 · Runs: none

## Run
- Owner chose the batch-norm check: the task-type check found the neuron network uneven before any training and
  x7's image network flat; one difference between them is batch norm. (The parts check ruled out batch norm's
  learned scale; this checks the normalisation itself, which centres every unit on each batch.)
- `experiments/x8_tasks.py` gains `--net mlpbn`: x1's neuron network with per-task batch norm between each layer
  and its ReLU, the same per-task rows as x7's network (`x5b.TaskBN2d`, each new row started from the previous
  task's). Everything else as in the task-type check. Without the flag the neuron network is unchanged.
- Runs: `mlpbn` on permuted MNIST and Split CIFAR, seeds 930-932 (6 runs). Compared against the task-type check's
  `mlp` and `cnn` results for the same seeds (runs 20261231-1449-server-tasks, 20261231-1500-server-tasks-pmnist).
- Control: `mlp` on permuted MNIST, seed 930, run again into a separate folder (`control/`); its mean accuracy and
  cross-validated top-6% share must match the earlier run's within 0.002, or the comparison is reported as unsafe.
- Smoke test on fake data (nothing learnable, 3 tasks): the untrained neuron network's top-6% share is 0.164
  without batch norm and 0.091 with it. This shows the code works; it is not a result.

## Findings
- None yet. How the results will be read, fixed now (cross-validated top-6% share, mean over seeds; "gap" =
  neurons − channels on the same tasks, from the task-type check):
  - Batch norm explains the gap on a task set if neurons − neurons-with-batch-norm, trained, is ≥ 0.03 and closes
    ≥ 50% of the gap; "most of it" if ≥ 80%. Read first on Split CIFAR (the gap the task-type check found), then
    on permuted MNIST.
  - The same is reported for the untrained networks; if batch norm closes ≥ 50% there too, its effect is built in.
  - If batch norm closes < 50% on Split CIFAR, batch norm is not the main reason; the rest of the gap belongs to
    the other differences (convolution and shared weights over positions, depth, residual paths, unit count).
  - Accuracy with and without batch norm is reported; a drop of more than 0.05 is noted as a caveat.

## Next
1. Owner commits and pushes; the server pulls; the run starts in its own tmux session.

# 2026-12-31 — Result: the network, not the tasks, and it is built in
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: server · Commit: 8029f9c · Runs: 20261231-1449-server-tasks, 20261231-1500-server-tasks-pmnist

## Run
- First run (`20261231-1449-server-tasks`, commit 6d0ac91): the six Split CIFAR runs finished; all six permuted
  MNIST runs failed at start, because the server's environment has no torchvision, which the MNIST loader needs
  (`failed.txt`; exit code 1). This was not checked before launch.
- Fix (commit 8029f9c): `x8_tasks.py` reads MNIST's raw training files directly when torchvision is absent. Tested
  on files of known content: pixels and labels come out exactly, so the data are the same as the usual loader's.
  The analysis now accepts several run folders. Nothing else changed.
- Rerun of the permuted MNIST half (`20261231-1500-server-tasks-pmnist`): seeds 930-932, both networks, 3 at a
  time; 5.4 minutes, exit code 0, all six result files present.
- Analysis of both folders together, run on the server: `runs/20261231-1500-server-tasks-pmnist/summary.md`.

## Findings
Read by the rules fixed in the plan entry below (cross-validated top-6% share, mean ± SD over 3 seeds):

| | trained | untrained (built in) | learned (trained − untrained) | new-task accuracy |
|---|---|---|---|---|
| neurons (x1's network), permuted MNIST | 0.126 ± 0.001 | 0.149 | −0.023 | 0.934 |
| neurons, Split CIFAR | 0.137 ± 0.000 | 0.122 | +0.015 | 0.660 |
| channels (x7's network), permuted MNIST | 0.073 ± 0.000 | 0.068 | +0.004 | 0.957 |
| channels, Split CIFAR | 0.076 ± 0.002 | 0.068 | +0.008 | 0.709 |

- Positive control: x1's cell reaches 0.126 (rule ≥ 0.10). Met, so the other comparisons count.
- Task effect in the image network: permuted MNIST − Split CIFAR = −0.003 (rule ≥ 0.03). Not met: the tasks do
  not explain the flat use trace.
- Network effect on Split CIFAR: neurons − channels = +0.061 (rule ≥ 0.03). Met. Its learned part is +0.007
  (rule ≥ 0.03 to count as learned), so it is built in: the neuron network's use trace is already uneven before
  any training (0.122-0.149), and training changes it little, in either direction.
- The image network on permuted MNIST learned well (0.957; flag threshold 0.40), so that cell is not flagged.
- Descriptive: in the neuron network after permuted MNIST, 60% of neurons are on < 10% or > 90% of the time
  (21% before training); in the image network, none are, trained or not. The neuron network holds half its use
  in 31% of units; the image network needs 45-46%.
- Together with the earlier checks (batch norm's scale, width up to 4×, averaging over positions): the flat use
  trace in x7's setting comes from the kind of network, and from how it is built rather than from what it learns.
  Which part of the build (no batch norm in x1's network, fully connected layers, its larger units count per
  layer, or its weight scale) is not separated by this check.
- Not tested here: whether x1's lesion result also depended on this built-in unevenness. That is a question, not
  a finding.

## Next
1. Owner decides: separate which part of the build makes neurons uneven (for example the neuron network with batch
   norm added), or move on (protecting directions instead of channels; or x8's Part A on x7's network).

# 2026-12-31 — Plan, before data: the tasks or the network?
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: laptop · Commit: 814cbf7 · Runs: none

## Run
- Owner chose the task-type check. Script `experiments/x8_tasks.py` (new). A 2 × 2 comparison:
  - network: x7's image network (width 20, per-task batch norm; units are channels) or x1's network
    (input-1000-1000, ReLU, no batch norm; units are neurons);
  - tasks: x7's Split CIFAR-100 groups or permuted MNIST (each task a seeded pixel permutation and 5 seeded digit
    classes; for the image network the 28 × 28 image is zero-padded to 32 × 32 and repeated over 3 channels).
- Equal in all four cells: 16 tasks of 5 classes, 350 training and 100 validation images per class, a 5-way head
  per task, 5 epochs, batch 64, SGD with momentum 0.9, learning rate 0.01, no augmentation (x7 used crop-and-flip,
  so the image network on Split CIFAR here differs from x7 in that one respect), no protection.
- Use trace per unit by x1/x7's rule, summed separately over odd and even steps; the top-6% share is
  cross-validated (ranked on one half, measured on the other, both ways).
- Control: the same measurement on the untrained network (the run's initial weights), over the same batches and
  steps with no weight updates. The smoke test on fake data (nothing learnable) shows why: there the untrained
  neuron network already has a top-6% share of about 0.16 and 40% of its neurons on < 10% or > 90% of the time,
  while the learned part (trained − untrained) is about 0 in every cell, as it should be.
- Seeds 930, 931, 932; 12 runs, 3 at a time on the server.

## Findings
- None yet. How the results will be read, fixed now (cross-validated top-6% share, mean over seeds):
  - Positive control: x1's cell (neurons, permuted MNIST), trained, reaches ≥ 0.10. If not, the measure does not
    show the unevenness x1's lesion test found, and the other cells are reported as descriptive only.
  - Task effect: in the image network, permuted MNIST minus Split CIFAR ≥ 0.03 means the tasks make the use trace
    uneven there.
  - Network effect: on Split CIFAR, neurons minus channels ≥ 0.03 means the network type makes it uneven.
  - Built in or learned: for each effect, the same difference of the learned parts (trained − untrained) is
    reported; an effect counts as learned only if that is ≥ 0.03 too, otherwise it is called built in.
  - If the image network's mean accuracy on permuted MNIST is below 0.40 (chance 0.20), that cell is marked as
    poorly learned, since convolutions gain little on scrambled pixels.

## Next
1. Owner commits and pushes; the server pulls; the run starts in its own tmux session.

# 2026-12-31 — Result: averaging over positions does not hide uneven use
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: server · Commit: 814cbf7 · Runs: 20261231-1425-server-positions

## Run
- `experiments/x8_positions.py run`, seeds 920, 930, 931, 932, 3 at a time; 5.2 minutes, exit code 0, all four
  result files present.
- The per-position arrays are 65 MB per seed and the link to the laptop is slow (the first file took about 7
  minutes; the copy of the rest was cut off by a time limit). The analysis was therefore run on the server, on
  the same commit, and only its output was copied: `runs/20261231-1425-server-positions/summary.md`. A first
  analysis on the laptop, on seed 920 alone, gave the same numbers for that seed. Control: seed 920's per-channel
  use trace equals x7's saved one exactly (checked on the laptop copy).

## Findings
Read by the rules fixed in the plan entry below (all layers, end-of-task passes, trained against untrained network
on the same images; mean ± SD over 4 seeds):
- Cells with the layer's shared spatial pattern divided out: top-6% share 0.116 ± 0.000 trained against
  0.096 ± 0.001 untrained. Above 0.10, but only 0.020 above the untrained network (rule: ≥ 0.03). Not met.
- Channels' own spatial pattern beyond noise: 0.081 ± 0.002 trained against 0.057 ± 0.001 untrained, +0.024 (rule:
  ≥ 0.03). Not met. By stage it is +0.002 (stage 1), +0.016 (2), +0.040 (3) and +0.044 (4): the deepest layers,
  with 8×8 and 4×4 positions, learn some spot-specific use; the early layers do not. Descriptive only.
- Peak-based channel score, during training: top-6% share 0.082 ± 0.001 against 0.079 ± 0.001 for the mean (rule:
  ≥ 0.10 and ≥ 0.02 above). Not met: ranking channels by their best spot separates them no better.
- So by the rules, averaging over positions is not why the use trace is flat.
- What training does make uneven is where in the image use falls, the same for every channel: the top 6% of
  positions hold 0.114 of use in the trained pass against 0.088 untrained (stage 1: 0.131 against 0.094). Single
  cells look uneven (0.150) mostly because of this shared pattern, not because channels have their own spots.
- Channels themselves are a little more uneven after training than before (0.086 against 0.067 at the channel
  level): the use trace has a learned part, as x7's untrained comparison also showed, but a small one.
- Together with the earlier checks: neither batch norm, nor the network's width (up to 4×), nor averaging over
  positions makes the use trace uneven in this setting. Remaining candidates: the tasks themselves (natural images
  share low-level features) and short training.

## Next
1. Owner decides: the task-type check (tasks that share less), or move on (protecting directions instead of
   channels; or x8's Part A on x7's network).

# 2026-12-31 — Plan, before data: does averaging over positions hide uneven use?
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: laptop · Commit: 3ca3615 · Runs: none

## Run
- Owner chose to test reason 2: the use trace scores a whole channel, averaging over every position of the image,
  so a channel that matters a lot in one spot may look average.
- Script `experiments/x8_positions.py` (new; x8_parts.py unchanged). x7's plain-SGD stream at width 20, nothing
  else changed. Per task, channel and position, the use is recorded with the batch averaged but not the positions:
  u[c, p] += mean over the batch of (h > 0) × mean over the batch of |dL/dh|, at p. x7's per-channel use trace is
  kept in the same hook as a control.
- Noise: per-position numbers are noisy, and noise alone looks uneven. Training steps alternate between two halves,
  summed separately; every top-6% share is cross-validated (ranked on one half, measured on the other, both ways).
- Architecture: image borders and random filters already give positions and channels their own patterns. Control,
  at the end of each task: one pass over the task's training images (no augmentation, eval-mode batch norm), once
  through the trained network and once through the untrained network (same initial weights, the task's batch-norm
  row recalibrated on the images, as x7's untrained use trace).
- Measures per layer: top-6% shares of whole channels, of single channel-position cells (raw, and with the layer's
  shared spatial pattern divided out), of positions; channels ranked by their peak (mean of their top 10% of
  positions) against their mean; each channel's own spatial pattern (distance between its profile and the layer's)
  against a noise floor (distance between the same channel's two halves).
- Tested: on synthetic arrays, an even spread gives no signal and channels with their own hot spots are detected
  well above the noise floor; a smoke run on fake data works end to end. On fake data, the untrained network
  already shows most of the apparent spatial pattern, which is why the untrained pass is the comparison.
- Seeds 920 (control: per-channel use trace must equal x7's) and 930, 931, 932; 3 at a time on the server.

## Findings
- None yet. How the results will be read, fixed now (comparisons are the end-of-task passes, trained minus
  untrained, same images; mean over seeds):
  - Averaging hides learned unevenness if cells with the shared spatial pattern divided out reach a top-6% share
    of at least 0.10 in the trained pass and at least 0.03 above the untrained pass.
  - Channels have learned spot-specific use if their own spatial pattern beyond noise exceeds the untrained
    network's by at least 0.03 (all layers).
  - A peak-based channel score is a candidate for x8 if, in the during-training measure, its top-6% share is at
    least 0.10 and at least 0.02 above the mean-based share.
  - If none of these holds, averaging over positions is not why the use trace is flat.
  - Per-stage results (positions 32×32 down to 4×4) are reported as descriptive.

## Next
1. Owner commits and pushes; the server pulls; the run starts in its own tmux session.

# 2026-12-31 — Result: a wider network does not make the use trace uneven
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: server · Commit: 3ca3615 · Runs: 20261231-1359-server-width, 20261231-1409-server-width-rerun

## Run
- Widths 40 and 80, seeds 930–932. In the first run, two of the three width-80 jobs ran out of GPU memory at
  the start (three width-80 networks do not fit in 8 GB; not checked before launch). They were rerun one at a time
  in 20261231-1409-server-width-rerun, unchanged. The first run's record says exit code 0 because the launch
  script logs failed jobs to `failed.txt` instead of failing; both failures are listed there.
- Analysis over the width-20 run and both width runs: `runs/20261231-1359-server-width/summary.md`. The x7
  control (seed 920, width 20) still matches exactly.

## Findings
Read by the rules fixed in the plan entry below (mean ± SD over seeds; width 20 is x7's network):
- The use trace's top 6% share: 0.079 ± 0.001 (width 20), 0.081 ± 0.000 (40), 0.088 ± 0.001 (80). Below 0.09 at
  every width and below the 0.10 mark at width 80; half of it sits in 43% of channels at width 80 (mark: < 35%).
  By the rule, width is not the cause in this range (up to 4×, wider than the standard ResNet-18).
- The rise is small but steady, with seed ranges that do not overlap, so by the rule there is a trend with width.
  It comes mostly from the dependence half (top 6% share 0.078, 0.080, 0.087); how often on rises a little too
  (0.064, 0.067, 0.073). No channel is on less than 10% or more than 90% of the time at any width.
- New-task accuracy rises with width (0.713, 0.726, 0.740).
- The batch-norm scale gets even flatter with width (coefficient of variation 0.017, 0.010, 0.006).
- Reading: neither batch norm nor the network's small size explains the flat use trace. In this setting a task
  relies on nearly every channel about equally at every width tried. Remaining candidates, not tested: the tasks
  themselves (natural images share low-level features, unlike permuted MNIST), scoring whole channels rather than
  positions, and short training (5 epochs).

## Next
1. Owner decides what x8 tests next (x8's Part A on x7's network; or the per-position or task-type checks; or
   protecting directions instead of channels).

# 2026-12-31 — Plan, before data: does the use trace become uneven in a wider network?
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: laptop · Commit: 8e30f7a · Runs: none

## Run
- Owner approved a server run of the width check. `experiments/x8_parts.py` gains `--width` (channels in stage 1,
  doubling per stage; 20 is x7's network) and an analysis with one column per width; re-running the analysis on
  the width-20 run gives the same numbers as before. Smoke-tested at width 40 on fake data.
- Runs: widths 40 and 80 (2× and 4× x7's), seeds 930, 931, 932; width 20 is taken from run
  20261231-1349-server-server-parts (same seeds). Everything else as x7: 5 epochs, learning rate 0.01, per-task
  batch norm, no protection. Width 80 has 16 times x7's compute per step.
- Measured as in the previous check, plus the share of channels holding half of a layer's use trace (even: 0.50).

## Findings
- None yet. How the results will be read, fixed now:
  - The use trace becomes uneven with width if, at width 80, its top 6% hold at least 0.10 of a layer's total, or
    half of the total sits in fewer than 35% of the channels.
  - A trend with width is claimed only if the top 6% share rises from 20 to 40 to 80 with the seed ranges not
    overlapping between neighbouring widths.
  - If the top 6% share stays below 0.09 at every width, width is not the cause in this range, and x8's main
    comparison stays on x7's network.
  - Which half changes is read from the top 6% shares of how often on and of dependence, as before.
  - New-task accuracy is reported per width: a wider network may learn each task better at these settings, which
    could change the spread for that reason alone.
  - Descriptive only; three seeds per width.

## Next
1. Owner commits and pushes the updated script; the server pulls; the run starts in its own tmux session.

# 2026-12-31 — Result: both parts of the use trace are flat; the batch-norm scale barely moves
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: server · Commit: 8e30f7a · Runs: 20261231-1349-server-server-parts

## Run
- `experiments/x8_parts.py run`, seeds 920, 930, 931, 932, 3 at a time on the RTX 2080; 4.4 minutes in all, exit
  code 0. Summary: `runs/20261231-1349-server-server-parts/summary.md` (from `x8_parts.py analyse ... --x7 ...`).
  The per-channel arrays (`parts_s*.pt`) are git-ignored and stay on the server.

## Findings
Read by the rules fixed in the plan entry below (mean ± SD over 4 seeds):
- Control passed: seed 920's use trace equals x7's saved one exactly (maximum relative difference 0).
- How often a channel is on is flat: coefficient of variation 0.088 ± 0.005 (< 0.2), and no channel is on less
  than 10% or more than 90% of the time. Directly after batch norm, channels are on 0.496 of the time on average,
  with an SD across channels of 0.047: every channel is on for about half of the positions.
- So by the rule, the batch-norm explanation is supported for this half. But it is flat after the shortcut add too
  (0.081), and without a run with no batch norm this shows consistency, not cause.
- The other half, how much the loss depends on the channel, carries most of the use trace's spread (variance of
  its log 0.032 against 0.009; Spearman with the use trace 0.79 against 0.38). It is itself nearly flat:
  coefficient of variation 0.166, top 6% share 0.078. Taking the on-fraction out would leave the trace as flat as
  it is (top 6% share 0.079 with it, 0.078 without).
- The batch-norm scale is not a candidate: its top 6% hold 0.058 (rule: ≥ 0.10), coefficient of variation 0.017.
  It barely moves from its starting value of 1 in 5 epochs at learning rate 0.01, and each task's row starts from
  the previous task's, so in this setting it carries almost no information about use.
- β: mean about 0; 61% of channels slightly negative.
- Reading: the flat spread is not mainly batch norm's doing. Batch norm evens out how often channels are on, but
  the use trace's spread comes from the dependence half, and that is flat too: in this network every channel
  matters to the loss about equally. That points to the network's small size (every channel is needed) as the
  more likely cause, which this check does not test.

## Next
1. Owner decides: test network width (same network, wider) as the remaining cheap check, or go to x8's Part A.

# 2026-12-31 — Plan, before data: where does the flat spread come from?
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: laptop · Commit: 9d7e2cf · Runs: none

## Run
- Owner's question: is the use trace flat because batch norm evens out how often channels switch on, and would a
  different reading of use (the batch-norm scale) be more uneven? Owner approved a server run of this check only.
- Script `experiments/x8_parts.py`: x7's plain-SGD stream unchanged (same network, data, schedule, 5 epochs,
  learning rate 0.01, per-task batch norm, no protection). Per task and channel it records the use trace and its two
  parts, computed in the same hook from the same tensors: how often the channel is on (fraction of positions with
  h > 0, averaged over training steps) and how much the loss depends on it (mean |dL/dh|, averaged over steps); plus
  the task's batch-norm scale |γ| and shift β on the channel's main path. Smoke-tested on fake data on the laptop
  (2 tasks, 1 epoch): runs end to end; the use trace equals steps × the two parts' product within 1e-5 there.
- Seeds: 920 (x7's, as a control) and 930, 931, 932 (x8's calibration seeds). 4 runs, 3 at a time, on the server GPU.
- Reported per unit layer, split into layers directly after batch norm and layers after the shortcut add: for
  each quantity, its coefficient of variation across channels and the share its top 6% hold; for how often on,
  its mean, SD and the share of channels on less than 10% or more than 90% of the time; Spearman of the use trace
  with each part and with |γ|; the variance of the log of each part; β's mean and share below 0.

## Findings
- None yet. How the results will be read, fixed now:
  - Control: seed 920's use trace must match x7's saved one (maximum relative difference ≤ 1e-3). Otherwise the
    script differs from x7 and nothing else is read until that is fixed.
  - "How often on" is flat if its coefficient of variation is < 0.2 and fewer than 5% of channels are on < 10% or
    > 90% of the time; uneven if its coefficient of variation is > 0.5.
  - The part whose log has the larger variance accounts for most of the use trace's spread.
  - The batch-norm explanation is supported if how often on is flat in layers directly after batch norm. It is
    against it if how often on is uneven there.
  - The batch-norm scale is a candidate score for x8 if its top 6% hold at least 0.10 of the layer's total
    (the use trace: 0.079).
  - Descriptive only; three seeds plus the control. No prediction is tested.

## Next
1. Owner commits and pushes; the server pulls; the run starts in its own tmux session.

# 2026-12-31 — Design check on x7's data: do tasks share channels?
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: laptop · Commit: 9d7e2cf · Runs: none

## Run
- No GPU; computed inline on the same x7 Part A arrays (plain SGD, 15 seeds), per layer, top 10% of channels by
  each task's use trace. Asked by the owner: is there a common path for common features across tasks, and can the
  use trace find it early?

## Findings
- A small shared core exists: 4.7% of a layer's channels are in the top 10% for at least half of the 16 tasks
  (random picks: about 0%). Few are top for nearly every task (0.6% for 12 or more of 16).
- A large never-used side: 44% of channels are never in any task's top 10% (random picks: 18.5%).
- Early tasks predict later ones: the mean use trace over tasks 1–4 ranks channels like the mean over tasks 5–16
  (Spearman 0.43); the untrained network's use trace does so only weakly (0.11), so this is learned, not wiring.
- Agreement fades with distance in the stream: next task 0.65, eight tasks later 0.33. Part of the sharing may be
  the same weights carrying over, not common features; plain SGD cannot separate the two.
- x7's A6 (already reported): top-10% overlap between tasks is 0.153 (random about 0.053), but more overlap went
  with less forward transfer (Spearman −0.24 [−0.41, −0.07]).

## Next
1. Put to the owner: a test of whether protecting the shared core early helps later tasks and keeps old ones.

# 2026-12-31 — Design check on x7's data: the use trace is spread almost evenly
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: laptop · Commit: 9d7e2cf · Runs: none

## Run
- No GPU. `experiments/x8_concentration.py` reads x7's Part A arrays (plain SGD stream, 15 seeds: 910–914 and
  920–929, all already unsealed and analysed in x7) and scores channels per residual group as x7's BudgetIso does.
  Output in `design/concentration.md`. This is a design check, not a result of x8: x8's own seeds are untouched.

## Findings
- A task's use trace is spread almost evenly over channels. 50% of it sits in 43% of a group's channels and 90% in
  87% (an even spread gives 50% and 90%). The top 6% of channels hold 7.9% of it; the top channel scores 1.5 times
  the mean (coefficient of variation 0.18). The same at every stream position and in every group.
- So Part B's coverage rule, as drafted, breaks: the first task takes about a share c of the whole network, and
  later tasks add almost nothing because earlier channels already hold a share c of their use (replay: final share
  ≈ c for every c; tasks 5–16 add 1–2 channels each against 54 for the even budget).
- Within a task, use and activation rank channels quite differently (Spearman 0.30 ± 0.02), and the trained and
  untrained use traces agree only weakly (0.31). In x7 the two rules still tied under isolation at the even
  budget: different channels, similar result. Together with the flat spread, this suggests that in this network
  many channel sets serve a task about equally well.
- Caveat: these traces come from the unprotected stream; under isolation each task trains on fewer channels.

## Next
1. Part B is redesigned or dropped before approval (options put to the owner).
2. Part A gains a check of how concentrated Taylor and Fisher are, to see whether the flat spread is the use
   trace's own or the network's.

# 2026-12-31 — Draft pre-registration: what the use trace adds, and sizing by coverage
Study: x8-use-trace-depth · Author: Dewmina Wijekoon · Host: laptop · Commit: 9d7e2cf · Runs: none

## Run
- No runs. The supervisor asked to dig deeper into the use trace after x7 closed.
- Checked x7's saved data first. The run files hold accuracies and readouts only. Part A's per-channel arrays
  (use trace, activation, fragility, damage on sampled channels) were written to `.pt` files on the server and not
  harvested. On a second try the server answered: the files are in `~/np_outputs` (5 exploration and 10
  confirmation seeds, about 1.3 MB each) and were copied into x7's run folders (git-ignored, `*.pt`). Per task and
  channel they hold the use trace, activation, fragility, drift after the next task and early use snapshots; damage
  on 128 sampled channels for tasks 1, 4 and 8; and the untrained use trace. Taylor
  importance, listed under x7's A1, was never saved by the code (exccl/x7.py records only use and activation), so
  use against Taylor or Fisher cannot be answered from x7.
- Checked earlier studies that compared the measures: x5 (two tasks, freezing: use, Taylor, Fisher and activation
  equal within noise, underpowered) and x4 (pretrained transformer: use map about ten times weaker than Taylor and
  Fisher).
- Drafted study.yaml: Part A compares eight scores under isolation at x7's budgets (plus four under freezing);
  Part B tests a coverage rule that sizes each task's protection from its use trace, against matched-random counts
  and a fixed-budget curve at the same final share. Seeds 930–959, disjoint from x7's.

## Findings
- None yet; the draft is for owner approval.

## Next
1. Owner reviews the draft (questions, arms, the coverage rule, seeds, compute of about 16–18 hours).
2. After approval: write exccl/x8.py and tests, then stage 0 on the calibration seeds.
