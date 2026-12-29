---
id: x7-what-to-protect
repo: Excitability-CL
title: 'What should a network protect: what it needs, what will break, or what cannot come back?'
workstream: W7
status: closed-positive
owner:
- Dewmina Wijekoon
started: '2026-12-28'
closed: '2026-12-29'
summary: A network that learns many tasks in a row has room to keep only a little of each. We measure,
  along a 16-task stream, which channels a task needs, which ones later learning actually breaks, and
  how much of a task comes back cheaply after it is forgotten. Then we protect channels chosen by each
  of these criteria, at the same budget, and compare them with random, magnitude and the closest published
  rules.
question: 'In a reduced ResNet-18 learning a 16-task Split CIFAR-100 stream with a small, fixed budget
  of protected channels per task, which criterion picks the channels worth protecting: need (use trace),
  need combined with fragility (how much a short probe of the next task changes them), connected paths
  of needed channels, or simpler rules (magnitude, activation, random, and need measured in an untrained
  network)? And how much does cheap recovery (head refit, short relearning) change the answer?'
hypothesis: "Evidence so far: - The use trace is lesion-valid (x1, x2, x5): it finds what a task needs\
  \ now. - Needing a channel is not the same as it being worth protecting. In this CNN, freezing chosen\
  \ channels protected no\n  better than freezing random ones (x5 A1, correlation 0.013), and protected\
  \ channels can drift through their inputs.\n- Forgotten knowledge often comes back: seen groups relearn\
  \ better than never-seen ones (x6: 0.69 against 0.50). - Prior work protects needed units with their\
  \ inputs closed (NISPA 2022, CLNP 2019) but never measures fragility,\n  the leak or recoverability,\
  \ and never tests selection against random connected paths or an untrained network.\nExpectations: whether\
  \ a channel is worth protecting depends on how much the task needs it, how much later learning would\
  \ change it, and how cheaply its function returns. Selection should matter most when the budget is tight\
  \ and least when recovery is allowed. Predictions recorded before any data (2026-12-28). They are not\
  \ tests and do not decide anything: - need predicts the damage actually done by leaving a channel free\
  \ (Spearman > 0.2): 0.6; - fragility measured by the probe adds to need in predicting that damage (partial\
  \ Spearman > 0.1): 0.45; - need × fragility beats need on old-task accuracy at the tight budget: 0.35;\
  \ - any selection rule beats random at the tight budget: 0.4; at the even budget: 0.25; - connected\
  \ paths of needed channels beat scattered needed channels: 0.3; - need measured in an untrained network\
  \ does no better than random: 0.6; - in the unprotected stream, more of a channel's change comes through\
  \ its inputs than through its own weights in\n  stages 3 and 4: 0.7;\n- highly needed channels are more\
  \ connected to each other than random sets of the same size: 0.55; more than in an\n  untrained network:\
  \ 0.4;\n- how much a new task reuses an old task's needed channels predicts its forward transfer: 0.4;\
  \ - seen tasks relearn at least 5 points better than never-seen ones (savings): 0.75; - at the tight\
  \ budget, short relearning brings old tasks within 3 points of the even budget without relearning: 0.35;\
  \ - at equal budget, partial protection with a shared readout keeps old tasks better than full isolation:\
  \ 0.4."
success_criterion: "DRAFT, for owner approval. A measurement study: no primary measure and no single pass/fail\
  \ criterion. Fixed in advance: the setting, every measurement, every arm, the analysis, and the rule\
  \ that turns a pattern into a finding.\nSetting (both parts): - Reduced ResNet-18 (width 20), random\
  \ initialisation. Task-incremental: each task has its own 5-way head and its\n  own batch-norm row (statistics\
  \ and affine), as in x5 stage B (exccl/x5b.py). The task identity is given at test\n  time.\n- Split\
  \ CIFAR-100 as 20 groups of 5 classes, with x6's fixed split per class: 350 training, 50 key-pool and\
  \ 100\n  validation images. The test split is not used.\n- Per seed, 16 groups form the stream in a\
  \ seeded random order. The other 4 (rotating across seeds) are never\n  trained and serve as never-seen\
  \ tasks.\n- Each task trains for E epochs, batch 64, SGD with momentum 0.9, x5's crop-and-flip augmentation.\
  \ E and the\n  learning rate come from the blind calibration rule in stage 0.\n- Units are the channels\
  \ of every unit layer. Channels joined by identity shortcuts share one owner (x5b's residual\n  groups).\n\
  \nPart A, measurement in the unprotected stream (plain SGD, per-task BN; plus a shared-BN twin run on\
  \ the same seeds for the batch-norm part of the leak). For tasks 1, 4 and 8 of each seed (and every\
  \ task where marked): - A1, need: per channel, the task's use-trace increment (x1 rule: u += fraction\
  \ active × mean |dL/dh|), Taylor\n  importance, mean activation and incoming-weight magnitude, at the\
  \ end of the task (every task).\n- A2, damage actually done: after 1, 4 and all later tasks, restore\
  \ one channel's incoming conv weights to their\n  end-of-task values and measure the drop in the old\
  \ task's validation loss (all other weights current). 32 channels\n  per stage, stratified by need quartile,\
  \ are sampled with a seeded generator.\n- A3, fragility probe: at the end of each task, a copy of the\
  \ network trains for 10% of a task's steps on the next\n  task's training data (fresh head, no protection);\
  \ per channel, fragility = 1 − Pearson correlation of its\n  activation maps on the old task's key-pool\
  \ images before and after the probe. The copy is discarded. Validity:\n  Spearman of probe fragility\
  \ with the drift actually seen after the next task, and of need × fragility with A2.\n- A4, the leak:\
  \ per channel, the change in its pre-activation on the old task's images is split exactly into an\n\
  \  own-weight part ((W_new − W_old)·x_old) and an input part (W_new·(x_new − x_old)), per stage. The\
  \ batch-norm part\n  is the shared-BN twin's extra forgetting, and how much of it restoring the old\
  \ task's statistics removes.\n- A5, connectedness: the share of contribution flow (|weight| × presynaptic\
  \ activation, eAFC's exact\n  between-layer maps) into the top 10% most-needed channels of a layer that\
  \ comes from the top 10% of the layer\n  before. Compared with random sets of the same sizes, and with\
  \ the same measure in the untrained network at\n  initialisation with recalibrated batch norm (e1's\
  \ control).\n- A6, reuse and forward transfer: the share of each later task's use increment that lands\
  \ on an old task's top-10%\n  needed channels (every pair of tasks), and the Jaccard overlap of top-10%\
  \ sets; each against the later task's\n  forward transfer, its accuracy in the stream minus a scratch\
  \ network trained on it alone with the same\n  initialisation seed and data order (every task).\n- A7,\
  \ when needs settle: Spearman of the need ranking after 10, 25 and 50% of a task's training with the\
  \ final\n  ranking (every task).\n- A8, recoverability: for every old task at checkpoints after tasks\
  \ 4, 8, 12 and 16, three readouts: (R1) its own\n  head as is; (R2) its head refitted in closed form\
  \ (ridge) on the current features of 10 key-pool images per\n  class; (R3) a copy relearned for 30 steps\
  \ on 5 key-pool images per class at learning rate 0.01 (x6's protocol).\n  Savings use one generic protocol\
  \ for seen and never-seen tasks alike (R2g, R3g), on a copy: the task's\n  batch-norm row takes the\
  \ latest task's affine parameters with statistics recalibrated on its 10 ridge images\n  per class,\
  \ and its head is fresh. Seen minus never-seen is the savings. R1, R2 and R3 also use the task's own\n\
  \  head and row.\n\nPart B, protection at equal budget. At the end of task t: select a budget of free\
  \ channels; close their inputs (weights from free channels into them are set to 0, as in NISPA and CLNP);\
  \ retrain task t for 2 epochs (x5b's recovery step, the same for every arm) with closed inputs held\
  \ at 0 and earlier owned channels frozen; from then on every incoming weight of the new channels is\
  \ frozen. Old-task accuracy right after closing, before recovery, is logged as its own readout, since\
  \ rules that pick low-activation channels pay a larger closing cost. Old task t keeps its own head and\
  \ batch-norm row and reads all channels, owned and free, so channels left free can still drift under\
  \ it: what was chosen decides what survives. This partial setting is this study's own. NISPA and CLNP\
  \ let an old task read only its protected units (full isolation), so full-isolation arms are run too.\
  \ Later tasks may read owned channels (reuse) but not change them. Residual groups share an owner, so\
  \ an owned channel's identity-shortcut input is owned too; downsampling 1×1 shortcut convs are closed\
  \ like any other conv. - Budgets, as a fraction of each residual group's channels per task (rounded,\
  \ at least 1 channel): tight 0.03 and\n  even 0.06 (about one 16th). The budget is fixed per group and\
  \ task. NISPA and CLNP instead choose how many units\n  to keep per task and layer (by cumulative activation\
  \ or an accuracy margin); that is not tested here.\n- Selection arms, each run at both budgets, identical\
  \ in everything except the scores:\n  - need: the task's use-trace increment;\n  - need_frag: need over\
  \ its layer mean × probe fragility (A3). The probe is this study's own construction. It\n    trains\
  \ a copy for 10% of a task's steps on the next task's training data, which the learner receives next\n\
  \    anyway, and the copy is discarded. The last task uses need alone;\n  - frag: probe fragility alone\
  \ (need at the last task);\n  - need_path: need combined with connection to what is already chosen.\
  \ Layer by layer from the input, a channel's\n    score is the square root of (need over its layer mean)\
  \ × the share of its incoming contribution flow that\n    comes from channels owned, or among the k\
  \ free channels of highest need, in the layer feeding it;\n  - activation: mean post-BN, post-ReLU activation,\
  \ i.e. NISPA's ranking at a matched budget (not NISPA itself:\n    no cumulative-activation threshold,\
  \ rewiring, re-initialisation or sparsity);\n  - magnitude: L1 norm of incoming weights;\n  - random:\
  \ seeded;\n  - untrained_need: need measured on the same data in the untrained network at initialisation\
  \ with recalibrated\n    batch norm.\n- References: sgd (budget 0); full isolation at both budgets (x5b's\
  \ ChannelIso: old tasks read only their own and\n  earlier owned channels, so they cannot forget), chosen\
  \ by need, activation and random.\n- Measured after every task: accuracy of every old task (R1), and\
  \ after closing; at checkpoints after tasks 4, 8,\n  12 and 16: R1, R2 and R3 (as in A8; for full isolation\
  \ with only owned channels active, without the generic\n  protocol); each new task's accuracy and its\
  \ forward transfer against scratch; channels owned; seconds per run.\n\nAnalysis, fixed now: - Every\
  \ summary is the mean over seeds with a 95% percentile bootstrap CI over seeds (10,000 resamples). Seeds\
  \ are\n  the unit of resampling; tasks, channels and checkpoints are averaged within a seed.\n- Part\
  \ A correlations are Spearman, computed within each seed and task, then averaged within the seed. -\
  \ Comparisons of interest, listed so none can be added quietly later, at each budget and under each\
  \ readout\n  (R1, R2, R3): need against random, magnitude, activation and untrained_need; need_frag\
  \ and frag against need;\n  need_path against need; partial protection against full isolation (need,\
  \ activation and random); every arm\n  against sgd. Arms get 2 extra recovery epochs per task that sgd\
  \ does not, so arm-against-sgd differences\n  include that; arm-against-arm differences do not.\n- Every\
  \ result is reported, including those that show nothing.\nTurning patterns into findings (exploration,\
  \ then confirmation): 1. Exploration seeds run first. Part B is analysed blind: arms appear as letters,\
  \ assigned by a seeded shuffle\n   stored in a sealed file that the analysis does not read.\n2. From\
  \ the exploration results, the owner and Claude write each pattern worth testing as a specific prediction,\n\
  \   with its measure, direction and minimum size, and log it in LOG.md with the commit hash. Then the\
  \ labels are\n   unsealed.\n3. The confirmation seeds then run unchanged. A pattern is a finding only\
  \ if it holds on them in the predicted\n   direction with its CI excluding 0. Patterns that do not hold\
  \ are reported as exploratory and unconfirmed.\n4. If nothing worth testing appears, the confirmation\
  \ seeds still run, and the study reports every measurement as\n   descriptive."
criterion: pre_registered
verdict: 'Confirmed on held-out seeds 920–929, analysed blind with the exploration key: 5 of 6 pre-registered
  predictions hold. How channels are protected matters far more than which are chosen. Full isolation
  of any selection, random included, beats the best partial-protection rule by 0.23–0.25 old-task accuracy
  at the same budget (P3), and costs new tasks nothing. Under partial protection, choosing by need beats
  random by 0.065 at the even budget (P1), and no rule helps at the tight budget (P2). Under isolation,
  activation and need beat random by 0.02–0.03 (P4). The probe predicts drift (P5b, 0.72). P5a fails narrowly:
  need''s correlation with damage is +0.047 [+0.024, +0.067], still near zero but outside the ±0.05 band.
  Exploratory: partial protection falls short because the old task''s head still reads the free channels,
  which keep changing (the protected channels themselves are fixed; a head refit recovers as much from
  sgd); fragility and connected paths add nothing to need; in plain SGD most of a channel''s change arrives
  through its inputs (input share 0.74–0.81 beyond stage 1). One network, one dataset, task-incremental:
  a second setting is needed before any general claim.'
key_results:
- label: 'P3: worst full-isolation arm minus best partial arm, even budget (iso_random - need)'
  value: 0.235
  unit: old-task accuracy
  split: val
  n_seeds: 10
  ci95:
  - 0.219
  - 0.251
  source:
    file: runs/20261229-0232-server-confirm/predictions_scored.json
    key: P3.even.diff.mean
- label: 'P3: worst full-isolation arm minus best partial arm, tight budget (iso_random - untrained_need)'
  value: 0.249
  unit: old-task accuracy
  split: val
  n_seeds: 10
  ci95:
  - 0.227
  - 0.269
  source:
    file: runs/20261229-0232-server-confirm/predictions_scored.json
    key: P3.tight.diff.mean
- label: 'P1: need minus random, partial protection, even budget'
  value: 0.065
  unit: old-task accuracy
  split: val
  n_seeds: 10
  ci95:
  - 0.05
  - 0.081
  source:
    file: runs/20261229-0232-server-confirm/predictions_scored.json
    key: P1.G_minus_C_even.mean
- label: 'P2: largest upper CI bound of a partial rule minus sgd, tight budget'
  value: 0.019
  unit: old-task accuracy
  split: val
  n_seeds: 10
  source:
    file: runs/20261229-0232-server-confirm/predictions_scored.json
    key: P2.max_upper
- label: 'P4: iso_activation minus iso_random, even budget'
  value: 0.028
  unit: old-task accuracy
  split: val
  n_seeds: 10
  ci95:
  - 0.022
  - 0.034
  source:
    file: runs/20261229-0232-server-confirm/predictions_scored.json
    key: P4.Q_minus_P_even.mean
- label: 'P5a: Spearman(need, damage from leaving a channel free), sgd'
  value: 0.047
  unit: rho
  split: val
  n_seeds: 10
  ci95:
  - 0.024
  - 0.067
  source:
    file: runs/20261229-0232-server-confirm/summary.json
    key: partA.a2_spearman_need.mean
- label: 'P5b: probe fragility vs actual drift (Pearson)'
  value: 0.721
  unit: r
  split: val
  n_seeds: 10
  ci95:
  - 0.709
  - 0.733
  source:
    file: runs/20261229-0232-server-confirm/summary.json
    key: partA.a3_probe_vs_actual_drift.mean
- label: 'A4: share of a channel''s change arriving through its inputs, plain SGD, stage 4 (exploratory)'
  value: 0.806
  unit: fraction
  split: val
  n_seeds: 10
  ci95:
  - 0.788
  - 0.824
  source:
    file: runs/20261229-0232-server-confirm/summary.json
    key: partA.a4_input_share_stage4.mean
runs:
- id: 20261228-1418-server-stage0a
  started: '2026-12-28T14:18:33+05:30'
  host: server
  seed: null
  commit: 2ad9374
  exit_code: 0
  backfilled: false
- id: 20261228-1536-server-stage0a-rerun
  started: '2026-12-28T15:36:59+05:30'
  host: server
  seed: null
  commit: 2ad9374
  exit_code: 0
  backfilled: false
- id: 20261228-1925-server-stage0b
  started: '2026-12-28T19:25:05+05:30'
  host: server
  seed: null
  commit: 2ad9374
  exit_code: 0
  backfilled: false
- id: 20261228-2003-server-explore
  started: '2026-12-28T20:03:24+05:30'
  host: server
  seed: null
  commit: 82e1ad1
  exit_code: 0
  backfilled: false
- id: 20261229-0232-server-confirm
  started: '2026-12-29T02:32:07+05:30'
  host: server
  seed: null
  commit: 8f4f9f0
  exit_code: 0
  backfilled: false
code_url: https://github.com/NeuroPulse-Co/Excitability-CL/tree/main/studies/x7-what-to-protect
---

<!-- Generated by record.py promote from studies/x7-what-to-protect/study.yaml and FINDINGS.md. Edit those files, not this one. -->

# x7-what-to-protect: findings

**Verdict: closed-positive, 2026-12-29.** Five of six pre-registered predictions held on held-out seeds.
- **How matters more than which.** At the same budget, fully isolating any channel selection, random included,
  keeps old tasks 0.23–0.25 more accurate than the best partial-protection rule, and costs new tasks nothing.
- **Which matters a little.** Under partial protection, choosing channels by need (the use trace) beats random by
  0.065 at the even budget; at the tight budget no rule helps.
- **Why partial protection falls short (exploratory):** the protected channels themselves do not change (their
  inputs from free channels are closed and their weights frozen), but the old task's head still reads every channel,
  and about 94% of them are free and keep changing. Isolation removes that dependence. Consistent with this, a head
  refit recovers as much from unprotected sgd as partial protection keeps.

Runs: exploration `20261228-2003-server-explore` (seeds 910–914, 125 runs) and confirmation
`20261229-0232-server-confirm` (seeds 920–929, 250 runs), on an RTX 2080, at commit 8f4f9f0 settings (5 epochs,
lr 0.01). All numbers are validation accuracy (5-way within a task, chance 0.2), mean over seeds with a 95% paired
bootstrap CI. The test split was not used.

## What we asked
A network learning 16 tasks in a row (reduced ResNet-18, Split CIFAR-100, per-task heads and BN rows, task identity
at test) can protect only a few channels per task. Which criterion picks the channels worth protecting: need (use
trace), fragility, need × fragility, connected paths of needed channels, or simple rules (activation, magnitude,
random, need in an untrained network)? And does protecting them partially (inputs closed, old task still reads every
channel) differ from full isolation (old task reads only its own channels)?

## How it was kept unbiased
- Exploration was analysed with arms as letters; the key was sealed (SHA-256 cc8db874…).
- Predictions were written from the letters only and committed (8f4f9f0) before the key was opened.
- Confirmation used the same key (`seal --reuse-key`, the fingerprint re-checked) and untouched seeds.
- A prediction holds only if its whole paired 95% CI is on the stated side.

## Pre-registered predictions

| # | Prediction | Result [95% CI] | Holds? |
|---|---|---|---|
| P1 | even: need and need_path beat random | +0.065 [+0.050, +0.081]; +0.060 [+0.049, +0.072] | yes |
| P2 | tight: no partial rule beats sgd by > 0.02 | highest upper bound +0.019 | yes (narrowly) |
| P3 | worst isolation arm beats best partial arm by > 0.15 | even +0.235 [+0.219, +0.251]; tight +0.249 [+0.227, +0.269] | yes |
| P4 | even: iso_activation and iso_need beat iso_random | +0.028 [+0.022, +0.034]; +0.023 [+0.017, +0.029] | yes |
| P5a | need does not predict damage (Spearman within ±0.05) | +0.047 [+0.024, +0.067] | no, narrowly |
| P5b | the fragility probe predicts real drift (> 0.6) | 0.721 [0.709, 0.733] | yes |

P5a's band was too narrow; the correlation is still near zero, far below the pre-data prior of > 0.2.

## Old-task accuracy at the end of the stream (confirmation, R1)

| Arm | tight 0.03 | even 0.06 |
|---|---|---|
| sgd (no protection) | 0.249 | 0.249 |
| need | 0.247 | 0.333 |
| need_path | 0.238 | 0.329 |
| need_frag | 0.241 | 0.320 |
| magnitude | 0.235 | 0.313 |
| activation | 0.245 | 0.310 |
| frag | 0.246 | 0.300 |
| untrained_need | 0.250 | 0.271 |
| random | 0.245 | 0.269 |
| iso_random | 0.499 | 0.568 |
| iso_activation | 0.513 | 0.595 |
| iso_need | 0.526 | 0.591 |

## Exploratory (not predicted)
- need beats untrained_need (+0.062) and activation, NISPA's ranking (+0.023 [+0.004, +0.043]); fragility and
  connected paths add nothing to need.
- Readouts: a ridge refit of the head (R2) brings sgd to 0.482, level with every partial arm; isolation is 0.05–0.07
  above. A 30-step relearn (R3) works best on sgd (0.554); protection makes relearning 0.07–0.15 worse.
- Partial protection at even costs new tasks 0.03–0.04 accuracy and halves forward transfer; isolation costs neither.
- Part A: the probe predicts drift (0.72); in plain SGD, most of a channel's change arrives through its inputs
  rather than its own weights (0.74–0.81 beyond stage 1); needed channels are no
  more connected than random; reuse does not predict forward transfer; the need ranking settles within 10–25% of
  training.
- The shared-BN twin keeps more old-task accuracy than per-task BN (+0.083 [+0.070, +0.096]); the exploration log
  stated this the wrong way round, corrected in LOG.md.

## Limits
One reduced ResNet-18, Split CIFAR-100, random initialisation, task-incremental with task identity at test. Protected
arms get 2 recovery epochs per task that sgd does not. Whether isolation's advantage survives without task identity
is open.

_Correction, 2026-12-29: an earlier version of this page said partial protection fails because protected channels
drift through their inputs. They cannot: their inputs from free channels are closed. The input-drift measurement
(A4) comes from the unprotected SGD stream. The explanation above replaces it; no number changed._
