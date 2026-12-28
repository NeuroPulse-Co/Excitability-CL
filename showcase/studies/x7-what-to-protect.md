---
id: x7-what-to-protect
repo: Excitability-CL
title: 'What should a network protect: what it needs, what will break, or what cannot come back?'
workstream: W7
status: running
owner:
- Dewmina Wijekoon
started: '2026-12-28'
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
code_url: https://github.com/NeuroPulse-Co/Excitability-CL/tree/main/studies/x7-what-to-protect
---

<!-- Generated by record.py promote from studies/x7-what-to-protect/study.yaml and FINDINGS.md. Edit those files, not this one. -->

*This study is still running. Results will appear here when it closes.*
