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
  at the same budget (P3), and costs new tasks nothing. Under partial protection, choosing by use trace
  beats random by 0.065 at the even budget (P1), and no rule helps at the tight budget (P2). Under isolation,
  activation and the use trace beat random by 0.02–0.03 (P4). The probe predicts drift (P5b, 0.72). P5a
  fails narrowly: the use trace''s correlation with damage is +0.047 [+0.024, +0.067], still near zero
  but outside the ±0.05 band. Exploratory: partial protection falls short because the old task''s head
  still reads the free channels, which keep changing (the protected channels themselves are fixed; a head
  refit recovers as much from plain SGD); fragility and connected paths add nothing to the use trace;
  in plain SGD most of a channel''s change arrives through its inputs (input share 0.74–0.81 beyond stage
  1). One network, one dataset, task-incremental: a second setting is needed before any general claim.'
key_results:
- label: 'P3: worst full-isolation arm minus best partial arm, even budget (isolation of random channels
    minus freezing by use trace)'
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
- label: 'P3: worst full-isolation arm minus best partial arm, tight budget (isolation of random channels
    minus freezing by use trace in an untrained network)'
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
- label: 'P1: use trace minus random, partial protection, even budget'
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
- label: 'P2: largest upper CI bound of a partial-protection rule minus plain SGD, tight budget'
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
- label: 'P5a: Spearman(use trace, damage from leaving a channel free), plain SGD'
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
evidence:
- type: chart
  title: How channels are protected matters far more than which are chosen (6% per task)
  caption: Each dot is one seed; 10 confirmation seeds. Within freezing, the use trace is highest, about
    6 points above random. But every isolation arm, random included, sits about 25 points above every
    freezing arm. Isolation was run for three rules only.
  kind: dots
  x: rule
  y: ACC
  y_label: Final accuracy over all 16 tasks (ACC)
  split: val
  series: protection
  reference:
    label: Plain SGD
    value: 0.281
  rows:
  - rule: use trace
    protection: freezing
    ACC: 0.3741
  - rule: use trace
    protection: freezing
    ACC: 0.3755
  - rule: use trace
    protection: freezing
    ACC: 0.3488
  - rule: use trace
    protection: freezing
    ACC: 0.3001
  - rule: use trace
    protection: freezing
    ACC: 0.35
  - rule: use trace
    protection: freezing
    ACC: 0.3739
  - rule: use trace
    protection: freezing
    ACC: 0.346
  - rule: use trace
    protection: freezing
    ACC: 0.3327
  - rule: use trace
    protection: freezing
    ACC: 0.3716
  - rule: use trace
    protection: freezing
    ACC: 0.3595
  - rule: use trace
    protection: isolation
    ACC: 0.5747
  - rule: use trace
    protection: isolation
    ACC: 0.6129
  - rule: use trace
    protection: isolation
    ACC: 0.6235
  - rule: use trace
    protection: isolation
    ACC: 0.599
  - rule: use trace
    protection: isolation
    ACC: 0.5919
  - rule: use trace
    protection: isolation
    ACC: 0.6115
  - rule: use trace
    protection: isolation
    ACC: 0.594
  - rule: use trace
    protection: isolation
    ACC: 0.5964
  - rule: use trace
    protection: isolation
    ACC: 0.6048
  - rule: use trace
    protection: isolation
    ACC: 0.606
  - rule: connected paths
    protection: freezing
    ACC: 0.3616
  - rule: connected paths
    protection: freezing
    ACC: 0.3745
  - rule: connected paths
    protection: freezing
    ACC: 0.3669
  - rule: connected paths
    protection: freezing
    ACC: 0.3445
  - rule: connected paths
    protection: freezing
    ACC: 0.338
  - rule: connected paths
    protection: freezing
    ACC: 0.3469
  - rule: connected paths
    protection: freezing
    ACC: 0.3351
  - rule: connected paths
    protection: freezing
    ACC: 0.3337
  - rule: connected paths
    protection: freezing
    ACC: 0.3349
  - rule: connected paths
    protection: freezing
    ACC: 0.3643
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.3435
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.3336
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.3043
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.371
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.3364
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.3401
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.3409
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.3405
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.3509
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.3514
  - rule: fragility
    protection: freezing
    ACC: 0.2446
  - rule: fragility
    protection: freezing
    ACC: 0.3109
  - rule: fragility
    protection: freezing
    ACC: 0.34
  - rule: fragility
    protection: freezing
    ACC: 0.3299
  - rule: fragility
    protection: freezing
    ACC: 0.3231
  - rule: fragility
    protection: freezing
    ACC: 0.3385
  - rule: fragility
    protection: freezing
    ACC: 0.3039
  - rule: fragility
    protection: freezing
    ACC: 0.342
  - rule: fragility
    protection: freezing
    ACC: 0.3381
  - rule: fragility
    protection: freezing
    ACC: 0.329
  - rule: activation
    protection: freezing
    ACC: 0.3048
  - rule: activation
    protection: freezing
    ACC: 0.3107
  - rule: activation
    protection: freezing
    ACC: 0.3528
  - rule: activation
    protection: freezing
    ACC: 0.3309
  - rule: activation
    protection: freezing
    ACC: 0.3294
  - rule: activation
    protection: freezing
    ACC: 0.3606
  - rule: activation
    protection: freezing
    ACC: 0.3344
  - rule: activation
    protection: freezing
    ACC: 0.3241
  - rule: activation
    protection: freezing
    ACC: 0.3285
  - rule: activation
    protection: freezing
    ACC: 0.3385
  - rule: activation
    protection: isolation
    ACC: 0.586
  - rule: activation
    protection: isolation
    ACC: 0.5999
  - rule: activation
    protection: isolation
    ACC: 0.6104
  - rule: activation
    protection: isolation
    ACC: 0.5986
  - rule: activation
    protection: isolation
    ACC: 0.596
  - rule: activation
    protection: isolation
    ACC: 0.6078
  - rule: activation
    protection: isolation
    ACC: 0.596
  - rule: activation
    protection: isolation
    ACC: 0.617
  - rule: activation
    protection: isolation
    ACC: 0.6269
  - rule: activation
    protection: isolation
    ACC: 0.6051
  - rule: weight magnitude
    protection: freezing
    ACC: 0.3349
  - rule: weight magnitude
    protection: freezing
    ACC: 0.3365
  - rule: weight magnitude
    protection: freezing
    ACC: 0.3851
  - rule: weight magnitude
    protection: freezing
    ACC: 0.3215
  - rule: weight magnitude
    protection: freezing
    ACC: 0.3146
  - rule: weight magnitude
    protection: freezing
    ACC: 0.3711
  - rule: weight magnitude
    protection: freezing
    ACC: 0.3185
  - rule: weight magnitude
    protection: freezing
    ACC: 0.3215
  - rule: weight magnitude
    protection: freezing
    ACC: 0.3336
  - rule: weight magnitude
    protection: freezing
    ACC: 0.3136
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2846
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2706
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2686
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2801
  - rule: untrained use trace
    protection: freezing
    ACC: 0.3346
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2986
  - rule: untrained use trace
    protection: freezing
    ACC: 0.3189
  - rule: untrained use trace
    protection: freezing
    ACC: 0.296
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2995
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2895
  - rule: random
    protection: freezing
    ACC: 0.301
  - rule: random
    protection: freezing
    ACC: 0.2991
  - rule: random
    protection: freezing
    ACC: 0.287
  - rule: random
    protection: freezing
    ACC: 0.2692
  - rule: random
    protection: freezing
    ACC: 0.2995
  - rule: random
    protection: freezing
    ACC: 0.2933
  - rule: random
    protection: freezing
    ACC: 0.3005
  - rule: random
    protection: freezing
    ACC: 0.3055
  - rule: random
    protection: freezing
    ACC: 0.2615
  - rule: random
    protection: freezing
    ACC: 0.3014
  - rule: random
    protection: isolation
    ACC: 0.5556
  - rule: random
    protection: isolation
    ACC: 0.5797
  - rule: random
    protection: isolation
    ACC: 0.5933
  - rule: random
    protection: isolation
    ACC: 0.5769
  - rule: random
    protection: isolation
    ACC: 0.5536
  - rule: random
    protection: isolation
    ACC: 0.5897
  - rule: random
    protection: isolation
    ACC: 0.5855
  - rule: random
    protection: isolation
    ACC: 0.5715
  - rule: random
    protection: isolation
    ACC: 0.598
  - rule: random
    protection: isolation
    ACC: 0.5776
  data: ../data/x7-what-to-protect/evidence-01-how-channels-are-protected-matters-far-more-than.csv
  source_url: https://github.com/NeuroPulse-Co/Excitability-CL/blob/main/studies/x7-what-to-protect/runs/20261229-0232-server-confirm/chart_rules.csv
- type: chart
  title: At the tight budget (3% per task), no way of choosing helps freezing
  caption: Each dot is one seed. Every freezing rule sits on the plain-SGD line, so choosing well cannot
    rescue freezing a small share. Isolation still gains about 25 points, and the use trace is its best
    rule here.
  kind: dots
  x: rule
  y: ACC
  y_label: Final accuracy over all 16 tasks (ACC)
  split: val
  series: protection
  reference:
    label: Plain SGD
    value: 0.281
  rows:
  - rule: use trace
    protection: freezing
    ACC: 0.244
  - rule: use trace
    protection: freezing
    ACC: 0.3055
  - rule: use trace
    protection: freezing
    ACC: 0.2914
  - rule: use trace
    protection: freezing
    ACC: 0.2738
  - rule: use trace
    protection: freezing
    ACC: 0.3023
  - rule: use trace
    protection: freezing
    ACC: 0.2641
  - rule: use trace
    protection: freezing
    ACC: 0.2692
  - rule: use trace
    protection: freezing
    ACC: 0.2796
  - rule: use trace
    protection: freezing
    ACC: 0.2678
  - rule: use trace
    protection: freezing
    ACC: 0.2855
  - rule: use trace
    protection: isolation
    ACC: 0.5114
  - rule: use trace
    protection: isolation
    ACC: 0.5539
  - rule: use trace
    protection: isolation
    ACC: 0.5484
  - rule: use trace
    protection: isolation
    ACC: 0.5206
  - rule: use trace
    protection: isolation
    ACC: 0.5354
  - rule: use trace
    protection: isolation
    ACC: 0.5363
  - rule: use trace
    protection: isolation
    ACC: 0.5309
  - rule: use trace
    protection: isolation
    ACC: 0.525
  - rule: use trace
    protection: isolation
    ACC: 0.53
  - rule: use trace
    protection: isolation
    ACC: 0.5464
  - rule: connected paths
    protection: freezing
    ACC: 0.2654
  - rule: connected paths
    protection: freezing
    ACC: 0.2999
  - rule: connected paths
    protection: freezing
    ACC: 0.2868
  - rule: connected paths
    protection: freezing
    ACC: 0.2807
  - rule: connected paths
    protection: freezing
    ACC: 0.2645
  - rule: connected paths
    protection: freezing
    ACC: 0.2605
  - rule: connected paths
    protection: freezing
    ACC: 0.239
  - rule: connected paths
    protection: freezing
    ACC: 0.2521
  - rule: connected paths
    protection: freezing
    ACC: 0.287
  - rule: connected paths
    protection: freezing
    ACC: 0.2686
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.2474
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.2629
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.2784
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.2659
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.3045
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.2744
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.262
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.2598
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.2894
  - rule: use trace × fragility
    protection: freezing
    ACC: 0.2751
  - rule: fragility
    protection: freezing
    ACC: 0.2556
  - rule: fragility
    protection: freezing
    ACC: 0.2856
  - rule: fragility
    protection: freezing
    ACC: 0.2732
  - rule: fragility
    protection: freezing
    ACC: 0.27
  - rule: fragility
    protection: freezing
    ACC: 0.2819
  - rule: fragility
    protection: freezing
    ACC: 0.265
  - rule: fragility
    protection: freezing
    ACC: 0.2927
  - rule: fragility
    protection: freezing
    ACC: 0.3115
  - rule: fragility
    protection: freezing
    ACC: 0.2638
  - rule: fragility
    protection: freezing
    ACC: 0.2915
  - rule: activation
    protection: freezing
    ACC: 0.2531
  - rule: activation
    protection: freezing
    ACC: 0.2926
  - rule: activation
    protection: freezing
    ACC: 0.2679
  - rule: activation
    protection: freezing
    ACC: 0.2756
  - rule: activation
    protection: freezing
    ACC: 0.3139
  - rule: activation
    protection: freezing
    ACC: 0.2535
  - rule: activation
    protection: freezing
    ACC: 0.2639
  - rule: activation
    protection: freezing
    ACC: 0.2835
  - rule: activation
    protection: freezing
    ACC: 0.3
  - rule: activation
    protection: freezing
    ACC: 0.2702
  - rule: activation
    protection: isolation
    ACC: 0.5038
  - rule: activation
    protection: isolation
    ACC: 0.5249
  - rule: activation
    protection: isolation
    ACC: 0.5299
  - rule: activation
    protection: isolation
    ACC: 0.5096
  - rule: activation
    protection: isolation
    ACC: 0.5294
  - rule: activation
    protection: isolation
    ACC: 0.5263
  - rule: activation
    protection: isolation
    ACC: 0.5151
  - rule: activation
    protection: isolation
    ACC: 0.5366
  - rule: activation
    protection: isolation
    ACC: 0.5289
  - rule: activation
    protection: isolation
    ACC: 0.5027
  - rule: weight magnitude
    protection: freezing
    ACC: 0.258
  - rule: weight magnitude
    protection: freezing
    ACC: 0.2781
  - rule: weight magnitude
    protection: freezing
    ACC: 0.2719
  - rule: weight magnitude
    protection: freezing
    ACC: 0.2589
  - rule: weight magnitude
    protection: freezing
    ACC: 0.2814
  - rule: weight magnitude
    protection: freezing
    ACC: 0.256
  - rule: weight magnitude
    protection: freezing
    ACC: 0.2481
  - rule: weight magnitude
    protection: freezing
    ACC: 0.2704
  - rule: weight magnitude
    protection: freezing
    ACC: 0.2675
  - rule: weight magnitude
    protection: freezing
    ACC: 0.2906
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2769
  - rule: untrained use trace
    protection: freezing
    ACC: 0.288
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2991
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2681
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2707
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2762
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2429
  - rule: untrained use trace
    protection: freezing
    ACC: 0.3425
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2936
  - rule: untrained use trace
    protection: freezing
    ACC: 0.2614
  - rule: random
    protection: freezing
    ACC: 0.2868
  - rule: random
    protection: freezing
    ACC: 0.2701
  - rule: random
    protection: freezing
    ACC: 0.3105
  - rule: random
    protection: freezing
    ACC: 0.2766
  - rule: random
    protection: freezing
    ACC: 0.2834
  - rule: random
    protection: freezing
    ACC: 0.2759
  - rule: random
    protection: freezing
    ACC: 0.2441
  - rule: random
    protection: freezing
    ACC: 0.2928
  - rule: random
    protection: freezing
    ACC: 0.2555
  - rule: random
    protection: freezing
    ACC: 0.2682
  - rule: random
    protection: isolation
    ACC: 0.5103
  - rule: random
    protection: isolation
    ACC: 0.4965
  - rule: random
    protection: isolation
    ACC: 0.527
  - rule: random
    protection: isolation
    ACC: 0.5271
  - rule: random
    protection: isolation
    ACC: 0.5015
  - rule: random
    protection: isolation
    ACC: 0.5176
  - rule: random
    protection: isolation
    ACC: 0.514
  - rule: random
    protection: isolation
    ACC: 0.4944
  - rule: random
    protection: isolation
    ACC: 0.4876
  - rule: random
    protection: isolation
    ACC: 0.4865
  data: ../data/x7-what-to-protect/evidence-02-at-the-tight-budget-3-per-task-no-way-of-choosin.csv
  source_url: https://github.com/NeuroPulse-Co/Excitability-CL/blob/main/studies/x7-what-to-protect/runs/20261229-0232-server-confirm/chart_rules.csv
- type: chart
  title: Old-task accuracy along the stream
  caption: Each dot is one seed. Plain SGD stays near 0.25 throughout. Freezing at 6% follows it until
    task 12 and only rises at the end, when almost every channel is frozen. Isolation climbs steadily,
    because tasks isolated later can read more of the earlier tasks' channels.
  kind: dots
  x: after
  y: old_acc
  y_label: Mean accuracy on the tasks learned so far (own head)
  split: val
  series: arm
  rows:
  - after: after task 4
    arm: plain SGD
    old_acc: 0.2487
  - after: after task 8
    arm: plain SGD
    old_acc: 0.2463
  - after: after task 12
    arm: plain SGD
    old_acc: 0.2327
  - after: after task 16
    arm: plain SGD
    old_acc: 0.2728
  - after: after task 4
    arm: plain SGD
    old_acc: 0.304
  - after: after task 8
    arm: plain SGD
    old_acc: 0.2414
  - after: after task 12
    arm: plain SGD
    old_acc: 0.2705
  - after: after task 16
    arm: plain SGD
    old_acc: 0.2216
  - after: after task 4
    arm: plain SGD
    old_acc: 0.2313
  - after: after task 8
    arm: plain SGD
    old_acc: 0.2703
  - after: after task 12
    arm: plain SGD
    old_acc: 0.2044
  - after: after task 16
    arm: plain SGD
    old_acc: 0.2549
  - after: after task 4
    arm: plain SGD
    old_acc: 0.352
  - after: after task 8
    arm: plain SGD
    old_acc: 0.2306
  - after: after task 12
    arm: plain SGD
    old_acc: 0.2731
  - after: after task 16
    arm: plain SGD
    old_acc: 0.2387
  - after: after task 4
    arm: plain SGD
    old_acc: 0.3087
  - after: after task 8
    arm: plain SGD
    old_acc: 0.3043
  - after: after task 12
    arm: plain SGD
    old_acc: 0.2415
  - after: after task 16
    arm: plain SGD
    old_acc: 0.2599
  - after: after task 4
    arm: plain SGD
    old_acc: 0.2827
  - after: after task 8
    arm: plain SGD
    old_acc: 0.2529
  - after: after task 12
    arm: plain SGD
    old_acc: 0.2287
  - after: after task 16
    arm: plain SGD
    old_acc: 0.2485
  - after: after task 4
    arm: plain SGD
    old_acc: 0.3087
  - after: after task 8
    arm: plain SGD
    old_acc: 0.2266
  - after: after task 12
    arm: plain SGD
    old_acc: 0.276
  - after: after task 16
    arm: plain SGD
    old_acc: 0.2423
  - after: after task 4
    arm: plain SGD
    old_acc: 0.3287
  - after: after task 8
    arm: plain SGD
    old_acc: 0.2746
  - after: after task 12
    arm: plain SGD
    old_acc: 0.218
  - after: after task 16
    arm: plain SGD
    old_acc: 0.2576
  - after: after task 4
    arm: plain SGD
    old_acc: 0.2053
  - after: after task 8
    arm: plain SGD
    old_acc: 0.2343
  - after: after task 12
    arm: plain SGD
    old_acc: 0.2569
  - after: after task 16
    arm: plain SGD
    old_acc: 0.244
  - after: after task 4
    arm: plain SGD
    old_acc: 0.2607
  - after: after task 8
    arm: plain SGD
    old_acc: 0.2677
  - after: after task 12
    arm: plain SGD
    old_acc: 0.2442
  - after: after task 16
    arm: plain SGD
    old_acc: 0.2489
  - after: after task 4
    arm: freezing by use trace, 6%
    old_acc: 0.2533
  - after: after task 8
    arm: freezing by use trace, 6%
    old_acc: 0.2337
  - after: after task 12
    arm: freezing by use trace, 6%
    old_acc: 0.28
  - after: after task 16
    arm: freezing by use trace, 6%
    old_acc: 0.3619
  - after: after task 4
    arm: freezing by use trace, 6%
    old_acc: 0.2167
  - after: after task 8
    arm: freezing by use trace, 6%
    old_acc: 0.2489
  - after: after task 12
    arm: freezing by use trace, 6%
    old_acc: 0.3015
  - after: after task 16
    arm: freezing by use trace, 6%
    old_acc: 0.3505
  - after: after task 4
    arm: freezing by use trace, 6%
    old_acc: 0.2613
  - after: after task 8
    arm: freezing by use trace, 6%
    old_acc: 0.2377
  - after: after task 12
    arm: freezing by use trace, 6%
    old_acc: 0.2225
  - after: after task 16
    arm: freezing by use trace, 6%
    old_acc: 0.3292
  - after: after task 4
    arm: freezing by use trace, 6%
    old_acc: 0.3373
  - after: after task 8
    arm: freezing by use trace, 6%
    old_acc: 0.2594
  - after: after task 12
    arm: freezing by use trace, 6%
    old_acc: 0.2531
  - after: after task 16
    arm: freezing by use trace, 6%
    old_acc: 0.2708
  - after: after task 4
    arm: freezing by use trace, 6%
    old_acc: 0.2647
  - after: after task 8
    arm: freezing by use trace, 6%
    old_acc: 0.28
  - after: after task 12
    arm: freezing by use trace, 6%
    old_acc: 0.2469
  - after: after task 16
    arm: freezing by use trace, 6%
    old_acc: 0.3225
  - after: after task 4
    arm: freezing by use trace, 6%
    old_acc: 0.194
  - after: after task 8
    arm: freezing by use trace, 6%
    old_acc: 0.2991
  - after: after task 12
    arm: freezing by use trace, 6%
    old_acc: 0.2773
  - after: after task 16
    arm: freezing by use trace, 6%
    old_acc: 0.3565
  - after: after task 4
    arm: freezing by use trace, 6%
    old_acc: 0.2947
  - after: after task 8
    arm: freezing by use trace, 6%
    old_acc: 0.2577
  - after: after task 12
    arm: freezing by use trace, 6%
    old_acc: 0.2931
  - after: after task 16
    arm: freezing by use trace, 6%
    old_acc: 0.3329
  - after: after task 4
    arm: freezing by use trace, 6%
    old_acc: 0.312
  - after: after task 8
    arm: freezing by use trace, 6%
    old_acc: 0.2769
  - after: after task 12
    arm: freezing by use trace, 6%
    old_acc: 0.2735
  - after: after task 16
    arm: freezing by use trace, 6%
    old_acc: 0.3129
  - after: after task 4
    arm: freezing by use trace, 6%
    old_acc: 0.244
  - after: after task 8
    arm: freezing by use trace, 6%
    old_acc: 0.2831
  - after: after task 12
    arm: freezing by use trace, 6%
    old_acc: 0.2575
  - after: after task 16
    arm: freezing by use trace, 6%
    old_acc: 0.3524
  - after: after task 4
    arm: freezing by use trace, 6%
    old_acc: 0.3233
  - after: after task 8
    arm: freezing by use trace, 6%
    old_acc: 0.2443
  - after: after task 12
    arm: freezing by use trace, 6%
    old_acc: 0.2749
  - after: after task 16
    arm: freezing by use trace, 6%
    old_acc: 0.3416
  - after: after task 4
    arm: isolation by use trace, 6%
    old_acc: 0.3513
  - after: after task 8
    arm: isolation by use trace, 6%
    old_acc: 0.4369
  - after: after task 12
    arm: isolation by use trace, 6%
    old_acc: 0.5271
  - after: after task 16
    arm: isolation by use trace, 6%
    old_acc: 0.5715
  - after: after task 4
    arm: isolation by use trace, 6%
    old_acc: 0.4033
  - after: after task 8
    arm: isolation by use trace, 6%
    old_acc: 0.4997
  - after: after task 12
    arm: isolation by use trace, 6%
    old_acc: 0.5567
  - after: after task 16
    arm: isolation by use trace, 6%
    old_acc: 0.5989
  - after: after task 4
    arm: isolation by use trace, 6%
    old_acc: 0.42
  - after: after task 8
    arm: isolation by use trace, 6%
    old_acc: 0.5157
  - after: after task 12
    arm: isolation by use trace, 6%
    old_acc: 0.5547
  - after: after task 16
    arm: isolation by use trace, 6%
    old_acc: 0.6133
  - after: after task 4
    arm: isolation by use trace, 6%
    old_acc: 0.458
  - after: after task 8
    arm: isolation by use trace, 6%
    old_acc: 0.5203
  - after: after task 12
    arm: isolation by use trace, 6%
    old_acc: 0.5642
  - after: after task 16
    arm: isolation by use trace, 6%
    old_acc: 0.5855
  - after: after task 4
    arm: isolation by use trace, 6%
    old_acc: 0.3793
  - after: after task 8
    arm: isolation by use trace, 6%
    old_acc: 0.4691
  - after: after task 12
    arm: isolation by use trace, 6%
    old_acc: 0.5425
  - after: after task 16
    arm: isolation by use trace, 6%
    old_acc: 0.5753
  - after: after task 4
    arm: isolation by use trace, 6%
    old_acc: 0.3607
  - after: after task 8
    arm: isolation by use trace, 6%
    old_acc: 0.526
  - after: after task 12
    arm: isolation by use trace, 6%
    old_acc: 0.5716
  - after: after task 16
    arm: isolation by use trace, 6%
    old_acc: 0.5985
  - after: after task 4
    arm: isolation by use trace, 6%
    old_acc: 0.4467
  - after: after task 8
    arm: isolation by use trace, 6%
    old_acc: 0.5106
  - after: after task 12
    arm: isolation by use trace, 6%
    old_acc: 0.5669
  - after: after task 16
    arm: isolation by use trace, 6%
    old_acc: 0.5915
  - after: after task 4
    arm: isolation by use trace, 6%
    old_acc: 0.368
  - after: after task 8
    arm: isolation by use trace, 6%
    old_acc: 0.494
  - after: after task 12
    arm: isolation by use trace, 6%
    old_acc: 0.5455
  - after: after task 16
    arm: isolation by use trace, 6%
    old_acc: 0.5853
  - after: after task 4
    arm: isolation by use trace, 6%
    old_acc: 0.3213
  - after: after task 8
    arm: isolation by use trace, 6%
    old_acc: 0.4691
  - after: after task 12
    arm: isolation by use trace, 6%
    old_acc: 0.5465
  - after: after task 16
    arm: isolation by use trace, 6%
    old_acc: 0.5961
  - after: after task 4
    arm: isolation by use trace, 6%
    old_acc: 0.3433
  - after: after task 8
    arm: isolation by use trace, 6%
    old_acc: 0.4743
  - after: after task 12
    arm: isolation by use trace, 6%
    old_acc: 0.5395
  - after: after task 16
    arm: isolation by use trace, 6%
    old_acc: 0.5936
  data: ../data/x7-what-to-protect/evidence-03-old-task-accuracy-along-the-stream.csv
  source_url: https://github.com/NeuroPulse-Co/Excitability-CL/blob/main/studies/x7-what-to-protect/runs/20261229-0232-server-confirm/chart_stream.csv
- type: chart
  title: Earlier tasks help new ones more as the stream goes on, except under freezing
  caption: Each dot is one seed. Under plain SGD and isolation, the head start from earlier tasks grows
    from about 4 to about 10 points along the stream. Freezing at 6% loses most of it on the last tasks,
    when little is left free to learn with.
  kind: dots
  x: position
  y: FWT
  y_label: New-task accuracy minus a network trained on that task alone
  split: val
  series: arm
  reference:
    label: No transfer
    value: 0
  rows:
  - position: tasks 2–6
    arm: plain SGD
    FWT: 0.02
  - position: tasks 7–11
    arm: plain SGD
    FWT: 0.0652
  - position: tasks 12–16
    arm: plain SGD
    FWT: 0.072
  - position: tasks 2–6
    arm: plain SGD
    FWT: 0.0504
  - position: tasks 7–11
    arm: plain SGD
    FWT: 0.0868
  - position: tasks 12–16
    arm: plain SGD
    FWT: 0.1208
  - position: tasks 2–6
    arm: plain SGD
    FWT: 0.0212
  - position: tasks 7–11
    arm: plain SGD
    FWT: 0.0816
  - position: tasks 12–16
    arm: plain SGD
    FWT: 0.1128
  - position: tasks 2–6
    arm: plain SGD
    FWT: 0.0504
  - position: tasks 7–11
    arm: plain SGD
    FWT: 0.082
  - position: tasks 12–16
    arm: plain SGD
    FWT: 0.0984
  - position: tasks 2–6
    arm: plain SGD
    FWT: 0.0652
  - position: tasks 7–11
    arm: plain SGD
    FWT: 0.0132
  - position: tasks 12–16
    arm: plain SGD
    FWT: 0.1268
  - position: tasks 2–6
    arm: plain SGD
    FWT: 0.0348
  - position: tasks 7–11
    arm: plain SGD
    FWT: 0.074
  - position: tasks 12–16
    arm: plain SGD
    FWT: 0.0992
  - position: tasks 2–6
    arm: plain SGD
    FWT: 0.0568
  - position: tasks 7–11
    arm: plain SGD
    FWT: 0.1624
  - position: tasks 12–16
    arm: plain SGD
    FWT: 0.1288
  - position: tasks 2–6
    arm: plain SGD
    FWT: 0.026
  - position: tasks 7–11
    arm: plain SGD
    FWT: 0.0592
  - position: tasks 12–16
    arm: plain SGD
    FWT: 0.106
  - position: tasks 2–6
    arm: plain SGD
    FWT: 0.0236
  - position: tasks 7–11
    arm: plain SGD
    FWT: 0.094
  - position: tasks 12–16
    arm: plain SGD
    FWT: 0.0864
  - position: tasks 2–6
    arm: plain SGD
    FWT: 0.0308
  - position: tasks 7–11
    arm: plain SGD
    FWT: 0.092
  - position: tasks 12–16
    arm: plain SGD
    FWT: 0.1096
  - position: tasks 2–6
    arm: freezing by use trace, 6%
    FWT: 0.04
  - position: tasks 7–11
    arm: freezing by use trace, 6%
    FWT: 0.0476
  - position: tasks 12–16
    arm: freezing by use trace, 6%
    FWT: 0.0308
  - position: tasks 2–6
    arm: freezing by use trace, 6%
    FWT: 0.0468
  - position: tasks 7–11
    arm: freezing by use trace, 6%
    FWT: 0.0464
  - position: tasks 12–16
    arm: freezing by use trace, 6%
    FWT: 0.0564
  - position: tasks 2–6
    arm: freezing by use trace, 6%
    FWT: 0.0456
  - position: tasks 7–11
    arm: freezing by use trace, 6%
    FWT: 0.052
  - position: tasks 12–16
    arm: freezing by use trace, 6%
    FWT: 0.0332
  - position: tasks 2–6
    arm: freezing by use trace, 6%
    FWT: 0.0612
  - position: tasks 7–11
    arm: freezing by use trace, 6%
    FWT: 0.0688
  - position: tasks 12–16
    arm: freezing by use trace, 6%
    FWT: 0.0484
  - position: tasks 2–6
    arm: freezing by use trace, 6%
    FWT: 0.0576
  - position: tasks 7–11
    arm: freezing by use trace, 6%
    FWT: 0.0312
  - position: tasks 12–16
    arm: freezing by use trace, 6%
    FWT: 0.0568
  - position: tasks 2–6
    arm: freezing by use trace, 6%
    FWT: 0.0324
  - position: tasks 7–11
    arm: freezing by use trace, 6%
    FWT: 0.052
  - position: tasks 12–16
    arm: freezing by use trace, 6%
    FWT: 0.014
  - position: tasks 2–6
    arm: freezing by use trace, 6%
    FWT: 0.066
  - position: tasks 7–11
    arm: freezing by use trace, 6%
    FWT: 0.118
  - position: tasks 12–16
    arm: freezing by use trace, 6%
    FWT: 0.0188
  - position: tasks 2–6
    arm: freezing by use trace, 6%
    FWT: 0.0172
  - position: tasks 7–11
    arm: freezing by use trace, 6%
    FWT: 0.0512
  - position: tasks 12–16
    arm: freezing by use trace, 6%
    FWT: 0.0108
  - position: tasks 2–6
    arm: freezing by use trace, 6%
    FWT: 0.0352
  - position: tasks 7–11
    arm: freezing by use trace, 6%
    FWT: 0.0848
  - position: tasks 12–16
    arm: freezing by use trace, 6%
    FWT: 0.034
  - position: tasks 2–6
    arm: freezing by use trace, 6%
    FWT: 0.0216
  - position: tasks 7–11
    arm: freezing by use trace, 6%
    FWT: 0.0572
  - position: tasks 12–16
    arm: freezing by use trace, 6%
    FWT: -0.008
  - position: tasks 2–6
    arm: isolation by use trace, 6%
    FWT: 0.0488
  - position: tasks 7–11
    arm: isolation by use trace, 6%
    FWT: 0.0444
  - position: tasks 12–16
    arm: isolation by use trace, 6%
    FWT: 0.0892
  - position: tasks 2–6
    arm: isolation by use trace, 6%
    FWT: 0.074
  - position: tasks 7–11
    arm: isolation by use trace, 6%
    FWT: 0.0976
  - position: tasks 12–16
    arm: isolation by use trace, 6%
    FWT: 0.1216
  - position: tasks 2–6
    arm: isolation by use trace, 6%
    FWT: 0.0336
  - position: tasks 7–11
    arm: isolation by use trace, 6%
    FWT: 0.0932
  - position: tasks 12–16
    arm: isolation by use trace, 6%
    FWT: 0.1036
  - position: tasks 2–6
    arm: isolation by use trace, 6%
    FWT: 0.07
  - position: tasks 7–11
    arm: isolation by use trace, 6%
    FWT: 0.1016
  - position: tasks 12–16
    arm: isolation by use trace, 6%
    FWT: 0.09
  - position: tasks 2–6
    arm: isolation by use trace, 6%
    FWT: 0.0736
  - position: tasks 7–11
    arm: isolation by use trace, 6%
    FWT: 0.0512
  - position: tasks 12–16
    arm: isolation by use trace, 6%
    FWT: 0.1336
  - position: tasks 2–6
    arm: isolation by use trace, 6%
    FWT: 0.0472
  - position: tasks 7–11
    arm: isolation by use trace, 6%
    FWT: 0.0664
  - position: tasks 12–16
    arm: isolation by use trace, 6%
    FWT: 0.0812
  - position: tasks 2–6
    arm: isolation by use trace, 6%
    FWT: 0.0372
  - position: tasks 7–11
    arm: isolation by use trace, 6%
    FWT: 0.1428
  - position: tasks 12–16
    arm: isolation by use trace, 6%
    FWT: 0.096
  - position: tasks 2–6
    arm: isolation by use trace, 6%
    FWT: 0.0328
  - position: tasks 7–11
    arm: isolation by use trace, 6%
    FWT: 0.0964
  - position: tasks 12–16
    arm: isolation by use trace, 6%
    FWT: 0.0756
  - position: tasks 2–6
    arm: isolation by use trace, 6%
    FWT: 0.03
  - position: tasks 7–11
    arm: isolation by use trace, 6%
    FWT: 0.1012
  - position: tasks 12–16
    arm: isolation by use trace, 6%
    FWT: 0.0872
  - position: tasks 2–6
    arm: isolation by use trace, 6%
    FWT: 0.024
  - position: tasks 7–11
    arm: isolation by use trace, 6%
    FWT: 0.0872
  - position: tasks 12–16
    arm: isolation by use trace, 6%
    FWT: 0.1084
  data: ../data/x7-what-to-protect/evidence-04-earlier-tasks-help-new-ones-more-as-the-stream-g.csv
  source_url: https://github.com/NeuroPulse-Co/Excitability-CL/blob/main/studies/x7-what-to-protect/runs/20261229-0232-server-confirm/chart_ft_position.csv
- type: chart
  title: What is left of old tasks, read three ways
  caption: Each dot is one seed. With its own head (R1), plain SGD keeps 0.25 and freezing 0.33. Refitting
    the head on 10 images per class (R2) brings both to about 0.48, so freezing mostly kept the head's
    fit, not extra information. Isolation keeps the most without any repair. A short relearn (R3) works
    best on unprotected SGD.
  kind: dots
  x: readout
  y: old_acc
  y_label: Accuracy on old tasks at the end of the stream
  split: val
  series: arm
  rows:
  - readout: 'R1: own head'
    arm: plain SGD
    old_acc: 0.2728
  - readout: 'R2: head refit'
    arm: plain SGD
    old_acc: 0.4885
  - readout: 'R3: 30-step relearn'
    arm: plain SGD
    old_acc: 0.5492
  - readout: 'R1: own head'
    arm: plain SGD
    old_acc: 0.2216
  - readout: 'R2: head refit'
    arm: plain SGD
    old_acc: 0.4729
  - readout: 'R3: 30-step relearn'
    arm: plain SGD
    old_acc: 0.5424
  - readout: 'R1: own head'
    arm: plain SGD
    old_acc: 0.2549
  - readout: 'R2: head refit'
    arm: plain SGD
    old_acc: 0.496
  - readout: 'R3: 30-step relearn'
    arm: plain SGD
    old_acc: 0.5683
  - readout: 'R1: own head'
    arm: plain SGD
    old_acc: 0.2387
  - readout: 'R2: head refit'
    arm: plain SGD
    old_acc: 0.4344
  - readout: 'R3: 30-step relearn'
    arm: plain SGD
    old_acc: 0.54
  - readout: 'R1: own head'
    arm: plain SGD
    old_acc: 0.2599
  - readout: 'R2: head refit'
    arm: plain SGD
    old_acc: 0.4977
  - readout: 'R3: 30-step relearn'
    arm: plain SGD
    old_acc: 0.5633
  - readout: 'R1: own head'
    arm: plain SGD
    old_acc: 0.2485
  - readout: 'R2: head refit'
    arm: plain SGD
    old_acc: 0.4912
  - readout: 'R3: 30-step relearn'
    arm: plain SGD
    old_acc: 0.5388
  - readout: 'R1: own head'
    arm: plain SGD
    old_acc: 0.2423
  - readout: 'R2: head refit'
    arm: plain SGD
    old_acc: 0.4856
  - readout: 'R3: 30-step relearn'
    arm: plain SGD
    old_acc: 0.5551
  - readout: 'R1: own head'
    arm: plain SGD
    old_acc: 0.2576
  - readout: 'R2: head refit'
    arm: plain SGD
    old_acc: 0.5099
  - readout: 'R3: 30-step relearn'
    arm: plain SGD
    old_acc: 0.5904
  - readout: 'R1: own head'
    arm: plain SGD
    old_acc: 0.244
  - readout: 'R2: head refit'
    arm: plain SGD
    old_acc: 0.4659
  - readout: 'R3: 30-step relearn'
    arm: plain SGD
    old_acc: 0.5508
  - readout: 'R1: own head'
    arm: plain SGD
    old_acc: 0.2489
  - readout: 'R2: head refit'
    arm: plain SGD
    old_acc: 0.4793
  - readout: 'R3: 30-step relearn'
    arm: plain SGD
    old_acc: 0.5377
  - readout: 'R1: own head'
    arm: freezing by use trace, 6%
    old_acc: 0.3619
  - readout: 'R2: head refit'
    arm: freezing by use trace, 6%
    old_acc: 0.4899
  - readout: 'R3: 30-step relearn'
    arm: freezing by use trace, 6%
    old_acc: 0.4128
  - readout: 'R1: own head'
    arm: freezing by use trace, 6%
    old_acc: 0.3505
  - readout: 'R2: head refit'
    arm: freezing by use trace, 6%
    old_acc: 0.4971
  - readout: 'R3: 30-step relearn'
    arm: freezing by use trace, 6%
    old_acc: 0.3879
  - readout: 'R1: own head'
    arm: freezing by use trace, 6%
    old_acc: 0.3292
  - readout: 'R2: head refit'
    arm: freezing by use trace, 6%
    old_acc: 0.4764
  - readout: 'R3: 30-step relearn'
    arm: freezing by use trace, 6%
    old_acc: 0.4264
  - readout: 'R1: own head'
    arm: freezing by use trace, 6%
    old_acc: 0.2708
  - readout: 'R2: head refit'
    arm: freezing by use trace, 6%
    old_acc: 0.4673
  - readout: 'R3: 30-step relearn'
    arm: freezing by use trace, 6%
    old_acc: 0.4017
  - readout: 'R1: own head'
    arm: freezing by use trace, 6%
    old_acc: 0.3225
  - readout: 'R2: head refit'
    arm: freezing by use trace, 6%
    old_acc: 0.4675
  - readout: 'R3: 30-step relearn'
    arm: freezing by use trace, 6%
    old_acc: 0.4368
  - readout: 'R1: own head'
    arm: freezing by use trace, 6%
    old_acc: 0.3565
  - readout: 'R2: head refit'
    arm: freezing by use trace, 6%
    old_acc: 0.4939
  - readout: 'R3: 30-step relearn'
    arm: freezing by use trace, 6%
    old_acc: 0.4007
  - readout: 'R1: own head'
    arm: freezing by use trace, 6%
    old_acc: 0.3329
  - readout: 'R2: head refit'
    arm: freezing by use trace, 6%
    old_acc: 0.4691
  - readout: 'R3: 30-step relearn'
    arm: freezing by use trace, 6%
    old_acc: 0.3961
  - readout: 'R1: own head'
    arm: freezing by use trace, 6%
    old_acc: 0.3129
  - readout: 'R2: head refit'
    arm: freezing by use trace, 6%
    old_acc: 0.4791
  - readout: 'R3: 30-step relearn'
    arm: freezing by use trace, 6%
    old_acc: 0.4255
  - readout: 'R1: own head'
    arm: freezing by use trace, 6%
    old_acc: 0.3524
  - readout: 'R2: head refit'
    arm: freezing by use trace, 6%
    old_acc: 0.4793
  - readout: 'R3: 30-step relearn'
    arm: freezing by use trace, 6%
    old_acc: 0.3607
  - readout: 'R1: own head'
    arm: freezing by use trace, 6%
    old_acc: 0.3416
  - readout: 'R2: head refit'
    arm: freezing by use trace, 6%
    old_acc: 0.4899
  - readout: 'R3: 30-step relearn'
    arm: freezing by use trace, 6%
    old_acc: 0.4097
  - readout: 'R1: own head'
    arm: isolation by use trace, 6%
    old_acc: 0.5715
  - readout: 'R2: head refit'
    arm: isolation by use trace, 6%
    old_acc: 0.5403
  - readout: 'R3: 30-step relearn'
    arm: isolation by use trace, 6%
    old_acc: 0.4611
  - readout: 'R1: own head'
    arm: isolation by use trace, 6%
    old_acc: 0.5989
  - readout: 'R2: head refit'
    arm: isolation by use trace, 6%
    old_acc: 0.5741
  - readout: 'R3: 30-step relearn'
    arm: isolation by use trace, 6%
    old_acc: 0.4687
  - readout: 'R1: own head'
    arm: isolation by use trace, 6%
    old_acc: 0.6133
  - readout: 'R2: head refit'
    arm: isolation by use trace, 6%
    old_acc: 0.5719
  - readout: 'R3: 30-step relearn'
    arm: isolation by use trace, 6%
    old_acc: 0.4857
  - readout: 'R1: own head'
    arm: isolation by use trace, 6%
    old_acc: 0.5855
  - readout: 'R2: head refit'
    arm: isolation by use trace, 6%
    old_acc: 0.5347
  - readout: 'R3: 30-step relearn'
    arm: isolation by use trace, 6%
    old_acc: 0.4177
  - readout: 'R1: own head'
    arm: isolation by use trace, 6%
    old_acc: 0.5753
  - readout: 'R2: head refit'
    arm: isolation by use trace, 6%
    old_acc: 0.5251
  - readout: 'R3: 30-step relearn'
    arm: isolation by use trace, 6%
    old_acc: 0.4348
  - readout: 'R1: own head'
    arm: isolation by use trace, 6%
    old_acc: 0.5985
  - readout: 'R2: head refit'
    arm: isolation by use trace, 6%
    old_acc: 0.5629
  - readout: 'R3: 30-step relearn'
    arm: isolation by use trace, 6%
    old_acc: 0.4835
  - readout: 'R1: own head'
    arm: isolation by use trace, 6%
    old_acc: 0.5915
  - readout: 'R2: head refit'
    arm: isolation by use trace, 6%
    old_acc: 0.5479
  - readout: 'R3: 30-step relearn'
    arm: isolation by use trace, 6%
    old_acc: 0.4727
  - readout: 'R1: own head'
    arm: isolation by use trace, 6%
    old_acc: 0.5853
  - readout: 'R2: head refit'
    arm: isolation by use trace, 6%
    old_acc: 0.5576
  - readout: 'R3: 30-step relearn'
    arm: isolation by use trace, 6%
    old_acc: 0.4803
  - readout: 'R1: own head'
    arm: isolation by use trace, 6%
    old_acc: 0.5961
  - readout: 'R2: head refit'
    arm: isolation by use trace, 6%
    old_acc: 0.5545
  - readout: 'R3: 30-step relearn'
    arm: isolation by use trace, 6%
    old_acc: 0.4703
  - readout: 'R1: own head'
    arm: isolation by use trace, 6%
    old_acc: 0.5936
  - readout: 'R2: head refit'
    arm: isolation by use trace, 6%
    old_acc: 0.5433
  - readout: 'R3: 30-step relearn'
    arm: isolation by use trace, 6%
    old_acc: 0.4417
  data: ../data/x7-what-to-protect/evidence-05-what-is-left-of-old-tasks-read-three-ways.csv
  source_url: https://github.com/NeuroPulse-Co/Excitability-CL/blob/main/studies/x7-what-to-protect/runs/20261229-0232-server-confirm/chart_readouts.csv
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
- **Which matters a little.** Under partial protection, choosing channels by the use trace beats random by
  0.065 at the even budget; at the tight budget no rule helps.
- **Why partial protection falls short (exploratory):** the protected channels themselves do not change (their
  inputs from free channels are closed and their weights frozen), but the old task's head still reads every channel,
  and about 94% of them are free and keep changing. Isolation removes that dependence. Consistent with this, a head
  refit recovers as much from unprotected SGD as partial protection keeps.

Runs: exploration `20261228-2003-server-explore` (seeds 910–914, 125 runs) and confirmation
`20261229-0232-server-confirm` (seeds 920–929, 250 runs), on an RTX 2080, at commit 8f4f9f0 settings (5 epochs,
lr 0.01). All numbers are validation accuracy (5-way within a task, chance 0.2), mean over seeds with a 95% paired
bootstrap CI. The test split was not used.

## What we asked
A network learning 16 tasks in a row (reduced ResNet-18, Split CIFAR-100, per-task heads and BN rows, task identity
at test) can protect only a few channels per task. Which criterion picks the channels worth protecting: the use
trace, fragility, use trace × fragility, connected paths of high-use-trace channels, or simple rules (activation,
magnitude, random, use trace in an untrained network)? And does protecting them partially (inputs closed, old task still reads every
channel) differ from full isolation (old task reads only its own channels)?

## How it was kept unbiased
- Exploration was analysed with arms as letters; the key was sealed (SHA-256 cc8db874…).
- Predictions were written from the letters only and committed (8f4f9f0) before the key was opened.
- Confirmation used the same key (`seal --reuse-key`, the fingerprint re-checked) and untouched seeds.
- A prediction holds only if its whole paired 95% CI is on the stated side.

## Pre-registered predictions

| # | Prediction | Result [95% CI] | Holds? |
|---|---|---|---|
| P1 | even budget: use trace and connected paths of use trace beat random | +0.065 [+0.050, +0.081]; +0.060 [+0.049, +0.072] | yes |
| P2 | tight budget: no freezing rule beats plain SGD by > 0.02 | highest upper bound +0.019 | yes (narrowly) |
| P3 | worst isolation arm beats best freezing arm by > 0.15 | even +0.235 [+0.219, +0.251]; tight +0.249 [+0.227, +0.269] | yes |
| P4 | even budget: isolation by activation and by use trace beat isolation of random channels | +0.028 [+0.022, +0.034]; +0.023 [+0.017, +0.029] | yes |
| P5a | the use trace does not predict damage (Spearman within ±0.05) | +0.047 [+0.024, +0.067] | no, narrowly |
| P5b | the fragility probe predicts real drift (> 0.6) | 0.721 [0.709, 0.733] | yes |

In the pre-registration (`study.yaml`) the use trace is called "need"; the meaning is the same. P5a's band was too
narrow; the correlation is still near zero, far below the pre-data prior of > 0.2.

## Old-task accuracy at the end of the stream (confirmation, R1)

| Arm | tight 0.03 | even 0.06 |
|---|---|---|
| plain SGD (no protection) | 0.249 | 0.249 |
| freezing by use trace | 0.247 | 0.333 |
| freezing by connected paths of use trace | 0.238 | 0.329 |
| freezing by use trace × fragility | 0.241 | 0.320 |
| freezing by weight magnitude | 0.235 | 0.313 |
| freezing by activation | 0.245 | 0.310 |
| freezing by fragility | 0.246 | 0.300 |
| freezing by use trace in an untrained network | 0.250 | 0.271 |
| freezing random channels | 0.245 | 0.269 |
| isolation, random channels | 0.499 | 0.568 |
| isolation by activation | 0.513 | 0.595 |
| isolation by use trace | 0.526 | 0.591 |

## Exploratory (not predicted)
- The use trace beats the use trace measured in an untrained network (+0.062) and activation, NISPA's ranking
  (+0.023 [+0.004, +0.043]); fragility and connected paths add nothing to the use trace.
- Readouts: a ridge refit of the head (R2) brings plain SGD to 0.482, level with every partial arm; isolation is 0.05–0.07
  above. A 30-step relearn (R3) works best on plain SGD (0.554); protection makes relearning 0.07–0.15 worse.
- Partial protection at even costs new tasks 0.03–0.04 accuracy and halves forward transfer; isolation costs neither.
- Part A: the probe predicts drift (0.72); in plain SGD, most of a channel's change arrives through its inputs
  rather than its own weights (0.74–0.81 beyond stage 1); high-use-trace channels are no more connected than
  random; reuse does not predict forward transfer; the use-trace ranking settles within 10–25% of training.
- The shared-BN twin keeps more old-task accuracy than per-task BN (+0.083 [+0.070, +0.096]); the exploration log
  stated this the wrong way round, corrected in LOG.md.

## All results (post-hoc, descriptive)

The tables below report every metric for every arm, including the standard continual-learning metrics used in other
papers. They were computed after the study closed by `experiments/x7_metrics.py` from the raw run files, so they are
descriptive: only the six predictions above were pre-registered. Per-run values are in `metrics_per_run.csv` and the
summaries in `metrics_summary.json`, in each run folder.

What the tables add to the findings above:
- **The use trace against every competitor (Tables 1 and 2).** On final accuracy it never lost to another way of
  choosing channels. With freezing at the even budget it beat random (+0.061), use trace in an untrained network (+0.059),
  fragility (+0.033), activation (+0.022) and weight magnitude (+0.018), and tied with connected paths and use
  trace × fragility. With freezing at the tight budget it tied with everything except weight magnitude (+0.010). With
  isolation it beat random at both budgets (+0.028, +0.023) and activation at the tight budget (+0.013), and tied
  with activation at the even budget. Whatever the rule, freezing lost to isolation by about 0.25.
- **Isolation never forgets and pays once.** Its BWT and forgetting are exactly 0. Its cost is the protection step:
  a task loses 0.136 (even budget) or 0.201 (tight) when it is cut down to its own and earlier tasks' channels.
- **Partial protection's recovery epochs erase the closing cost** (0.13–0.19 at the even budget before recovery,
  about 0 after), but the old tasks still forget.
- **Partial protection only starts to help late in the stream.** At the even budget, old-task accuracy stays near
  plain SGD's (about 0.26) up to task 12 and rises to 0.33 by task 16, when 96% of channels are owned and later
  tasks can change little. The same late tasks then learn worse: forward transfer on tasks 12–16 falls from 0.106
  (plain SGD) to 0.029.
- **Under isolation, old-task accuracy rises along the stream** (0.39 after task 4, 0.59 after task 16): tasks
  isolated later read more earlier channels, so the first tasks are the weakest.
- **Earlier tasks help new ones more as the stream goes on** (plain SGD: +0.038, +0.081, +0.106 over tasks 2–6,
  7–11, 12–16). Isolation keeps this; partial protection at the even budget loses most of it late.
- **Recovery:** a head refit (R2) brings plain SGD to 0.482, level with partial protection; isolation is higher
  (0.55). A short relearn (R3) works best on plain SGD (0.554); protection makes relearning worse. Savings (seen
  minus never-seen) are small, about 0 to +0.04.
- **Batch norm:** with shared batch norm, plain SGD keeps 0.078 more ACC than with per-task batch norm.

Words used in the tables:
- **Use trace**: how much a task used each channel while it trained (how often the channel was active × how strongly
  the loss depended on it). The channels with the highest use trace are the ones the task relies on.
- **Fragility**: how much a channel changes during a short trial run on the next task.
- **Connected paths of use trace**: use trace weighted by how strongly the channel is fed by channels already chosen
  in the layer below, so the chosen channels form connected paths.
- **Activation** (the ranking used by NISPA), **weight magnitude**: simpler rankings. **Random**: the control.
- **Use trace in an untrained network**: the same measure before any training; it shows whether a choice comes from
  what the task learned or from the network's wiring alone.
- **Freezing** (partial protection): the chosen channels' incoming weights stop changing and their inputs from
  unprotected channels are cut, but the old task's head still reads every channel, including the unprotected ones
  that keep changing.
- **Isolation**: the old task reads only its own and earlier tasks' channels, all of which are frozen, so nothing it
  uses can change.
- **Tight (3%) / even (6%)**: the share of each layer's channels one task may protect; by task 16, 48% or 96% of all
  channels are protected.
- **Plain SGD**: no protection.
- **Metrics**: ACC, final accuracy over all tasks; LA, accuracy on a task right after its own step; F (forgetting),
  best minus final; BWT, final minus LA; FWT (forward transfer), how much earlier tasks help a new one compared with a
  network trained on it alone; R1–R3, the three ways of reading old tasks (Table 6).

Seeds: 10. Validation split, 5-way accuracy within a task (chance 0.2). Mean [95% bootstrap CI over seeds]. Reference: a network trained on each task alone scores 0.664 [0.657, 0.671].

### Table 1. Scoreboard: the use trace against each competitor

Each cell compares the use trace with the competitor in that condition, on final accuracy over all tasks (ACC). **win**: the use trace is higher and the 95% CI of the paired difference excludes 0; **loss**: lower and excludes 0; **tie**: the CI includes 0. The number is the difference (use trace − competitor).

| Competitor | freezing, tight (3%) | freezing, even (6%) | isolation, tight (3%) | isolation, even (6%) |
|---|---|---|---|---|
| connected paths of use trace | tie (+0.008) | tie (+0.003) | — | — |
| use trace × fragility | tie (+0.006) | tie (+0.012) | — | — |
| fragility | tie (-0.001) | win (+0.033) | — | — |
| activation (NISPA's ranking) | tie (+0.001) | win (+0.022) | — | — |
| weight magnitude | win (+0.010) | win (+0.018) | — | — |
| use trace in an untrained network | tie (-0.004) | win (+0.059) | — | — |
| random | tie (+0.002) | win (+0.061) | — | — |
| isolation by use trace | loss (-0.256) | loss (-0.248) | — | — |
| plain SGD (no protection) | tie (-0.003) | win (+0.072) | win (+0.252) | win (+0.320) |
| isolation, by activation | — | — | win (+0.013) | tie (-0.003) |
| isolation, random | — | — | win (+0.028) | win (+0.023) |
| freezing by use trace | — | — | win (+0.256) | win (+0.248) |

**What it shows.** Among ways of choosing channels, the use trace is the best or tied-best in every condition and
never loses. At 3% the choice makes no difference. At 6% it beats the simple rules, and adding fragility or connected
paths does not improve it. The one large effect is how channels are protected: with any rule, freezing ends about
0.25 below isolation.

### Table 2. The use trace against each competitor, on every metric

Paired difference, use trace − competitor, mean [95% CI over seeds], with the verdict as in Table 1. For forgetting, lower is better, so a negative difference is a win.

**Use trace with freezing, tight (3%)**

| Competitor | ACC | forgetting | LA | FWT | R2 (head refit) | R3 (relearn) |
|---|---|---|---|---|---|---|
| connected paths of use trace | +0.008 [-0.004, +0.019] tie | -0.013 [-0.031, +0.005] tie | -0.005 [-0.013, +0.003] tie | -0.007 [-0.012, -0.003] loss | -0.006 [-0.018, +0.005] tie | -0.001 [-0.016, +0.015] tie |
| use trace × fragility | +0.006 [-0.004, +0.017] tie | -0.006 [-0.018, +0.006] tie | +0.001 [-0.005, +0.008] tie | -0.000 [-0.010, +0.008] tie | +0.004 [-0.007, +0.015] tie | +0.003 [-0.011, +0.019] tie |
| fragility | -0.001 [-0.011, +0.009] tie | -0.005 [-0.017, +0.007] tie | -0.005 [-0.011, -0.000] loss | -0.004 [-0.008, +0.001] tie | -0.007 [-0.017, +0.002] tie | -0.002 [-0.014, +0.011] tie |
| activation (NISPA's ranking) | +0.001 [-0.009, +0.010] tie | -0.003 [-0.016, +0.010] tie | -0.002 [-0.009, +0.006] tie | -0.003 [-0.009, +0.003] tie | -0.004 [-0.018, +0.008] tie | -0.016 [-0.028, -0.004] loss |
| weight magnitude | +0.010 [+0.002, +0.018] win | -0.015 [-0.026, -0.001] win | -0.004 [-0.010, +0.004] tie | -0.004 [-0.013, +0.004] tie | +0.009 [-0.001, +0.019] tie | +0.021 [+0.013, +0.030] win |
| use trace in an untrained network | -0.004 [-0.022, +0.013] tie | +0.001 [-0.019, +0.022] tie | -0.003 [-0.008, +0.003] tie | +0.001 [-0.004, +0.005] tie | +0.006 [-0.006, +0.018] tie | -0.004 [-0.012, +0.007] tie |
| random | +0.002 [-0.013, +0.015] tie | -0.007 [-0.022, +0.011] tie | -0.004 [-0.011, +0.002] tie | -0.002 [-0.007, +0.004] tie | +0.008 [-0.003, +0.018] tie | -0.001 [-0.010, +0.009] tie |
| isolation by use trace (same budget) | -0.256 [-0.262, -0.248] loss | +0.489 [+0.478, +0.501] loss | +0.203 [+0.194, +0.213] win | -0.001 [-0.006, +0.004] tie | -0.035 [-0.047, -0.022] loss | +0.055 [+0.043, +0.069] win |
| plain SGD (no protection) | -0.003 [-0.018, +0.011] tie | +0.006 [-0.011, +0.024] tie | +0.003 [-0.007, +0.012] tie | -0.000 [-0.007, +0.006] tie | -0.009 [-0.024, +0.006] tie | -0.089 [-0.101, -0.079] loss |

**What it shows.** At 3%, freezing by use trace is the same as no protection: it ties plain SGD on accuracy,
forgetting, LA and forward transfer, and ties almost every other rule. It only relearns worse than plain SGD (R3
−0.089). Isolation at the same budget learns each task less well (LA 0.203 lower) but forgets nothing, where freezing
forgets 0.489, so isolation ends 0.256 higher.

**Use trace with freezing, even (6%)**

| Competitor | ACC | forgetting | LA | FWT | R2 (head refit) | R3 (relearn) |
|---|---|---|---|---|---|---|
| connected paths of use trace | +0.003 [-0.011, +0.016] tie | -0.001 [-0.018, +0.017] tie | +0.002 [-0.008, +0.011] tie | +0.000 [-0.005, +0.005] tie | +0.004 [-0.004, +0.012] tie | -0.016 [-0.034, +0.000] tie |
| use trace × fragility | +0.012 [-0.010, +0.029] tie | -0.015 [-0.036, +0.011] tie | -0.002 [-0.010, +0.006] tie | -0.002 [-0.009, +0.004] tie | +0.010 [+0.000, +0.019] win | +0.007 [-0.008, +0.020] tie |
| fragility | +0.033 [+0.010, +0.061] win | -0.028 [-0.044, -0.010] win | +0.007 [-0.006, +0.026] tie | +0.015 [-0.004, +0.049] tie | +0.024 [+0.010, +0.036] win | -0.005 [-0.023, +0.013] tie |
| activation (NISPA's ranking) | +0.022 [+0.004, +0.040] win | -0.022 [-0.046, +0.001] tie | +0.001 [-0.007, +0.010] tie | +0.008 [-0.001, +0.017] tie | +0.021 [+0.010, +0.032] win | -0.019 [-0.035, -0.005] loss |
| weight magnitude | +0.018 [+0.001, +0.034] win | -0.021 [-0.037, -0.003] win | -0.002 [-0.006, +0.004] tie | -0.002 [-0.007, +0.004] tie | +0.001 [-0.013, +0.017] tie | +0.005 [-0.012, +0.022] tie |
| use trace in an untrained network | +0.059 [+0.040, +0.077] win | -0.060 [-0.081, -0.039] win | +0.003 [-0.004, +0.010] tie | +0.005 [-0.001, +0.011] tie | +0.052 [+0.038, +0.069] win | -0.002 [-0.020, +0.014] tie |
| random | +0.061 [+0.047, +0.076] win | -0.071 [-0.087, -0.056] win | -0.005 [-0.015, +0.004] tie | +0.006 [-0.003, +0.016] tie | +0.049 [+0.032, +0.066] win | -0.010 [-0.028, +0.005] tie |
| isolation by use trace (same budget) | -0.248 [-0.264, -0.233] loss | +0.372 [+0.355, +0.389] loss | +0.101 [+0.093, +0.108] win | -0.034 [-0.040, -0.028] loss | -0.070 [-0.078, -0.062] loss | -0.056 [-0.075, -0.035] loss |
| plain SGD (no protection) | +0.072 [+0.056, +0.087] win | -0.111 [-0.129, -0.092] win | -0.032 [-0.040, -0.024] loss | -0.031 [-0.039, -0.023] loss | -0.001 [-0.014, +0.012] tie | -0.148 [-0.160, -0.137] loss |

**What it shows.** At 6%, the use trace beats random, its untrained version, fragility and weight magnitude, all by
forgetting less (0.02–0.07); how well new tasks are learned (LA, FWT) is the same for all rules. Against plain SGD,
freezing forgets 0.111 less but learns new tasks worse (LA −0.032, FWT −0.031). After a head refit (R2), plain SGD
is level with it: what freezing keeps is mostly the head's fit, not extra information. Frozen networks relearn much
worse (R3 −0.148).

**Use trace with isolation, tight (3%)**

| Competitor | ACC | forgetting | LA | FWT | R2 (head refit) | R3 (relearn) |
|---|---|---|---|---|---|---|
| isolation, by activation | +0.013 [+0.005, +0.022] win | +0.000 [+0.000, +0.000] tie | +0.013 [+0.005, +0.022] win | +0.001 [-0.002, +0.005] tie | +0.013 [+0.003, +0.021] win | +0.007 [-0.005, +0.018] tie |
| isolation, random | +0.028 [+0.015, +0.040] win | +0.000 [+0.000, +0.000] tie | +0.028 [+0.015, +0.040] win | -0.001 [-0.006, +0.004] tie | +0.021 [+0.014, +0.029] win | +0.010 [-0.003, +0.023] tie |
| freezing by use trace (same budget) | +0.256 [+0.248, +0.262] win | -0.489 [-0.501, -0.478] win | -0.203 [-0.213, -0.194] loss | +0.001 [-0.004, +0.006] tie | +0.035 [+0.022, +0.047] win | -0.055 [-0.069, -0.043] loss |
| plain SGD (no protection) | +0.252 [+0.240, +0.265] win | -0.483 [-0.496, -0.469] win | -0.200 [-0.209, -0.192] loss | +0.001 [-0.006, +0.008] tie | +0.026 [+0.013, +0.038] win | -0.144 [-0.155, -0.134] loss |

**What it shows.** Under isolation nothing is forgotten (forgetting is 0 for every rule), so differences in final
accuracy come from LA: channels chosen by the use trace keep more of each task when it is cut down to them, 0.013
more than activation and 0.028 more than random. Against freezing and plain SGD, isolation ends about 0.25 higher.

**Use trace with isolation, even (6%)**

| Competitor | ACC | forgetting | LA | FWT | R2 (head refit) | R3 (relearn) |
|---|---|---|---|---|---|---|
| isolation, by activation | -0.003 [-0.010, +0.004] tie | +0.000 [+0.000, +0.000] tie | -0.003 [-0.010, +0.004] tie | -0.001 [-0.007, +0.006] tie | -0.000 [-0.009, +0.009] tie | -0.001 [-0.011, +0.009] tie |
| isolation, random | +0.023 [+0.017, +0.029] win | +0.000 [+0.000, +0.000] tie | +0.023 [+0.017, +0.029] win | +0.004 [-0.000, +0.010] tie | +0.018 [+0.011, +0.025] win | +0.026 [+0.014, +0.038] win |
| freezing by use trace (same budget) | +0.248 [+0.233, +0.264] win | -0.372 [-0.389, -0.355] win | -0.101 [-0.108, -0.093] loss | +0.034 [+0.028, +0.040] win | +0.070 [+0.062, +0.078] win | +0.056 [+0.035, +0.075] win |
| plain SGD (no protection) | +0.320 [+0.307, +0.332] win | -0.483 [-0.496, -0.469] win | -0.133 [-0.142, -0.123] loss | +0.003 [-0.004, +0.009] tie | +0.069 [+0.055, +0.083] win | -0.092 [-0.106, -0.079] loss |

**What it shows.** At 6%, the use trace ties activation on every metric and beats random by 0.023 (and on both
recovery readouts). Isolation keeps forward transfer: it ties plain SGD on FWT and beats freezing by 0.034, and it
ends 0.320 above plain SGD.

### Table 3. Standard continual-learning metrics

ACC: mean final accuracy over all 16 tasks. LA: accuracy on each task when its step ends (after any protection). BWT: final minus that. F: best minus final. FWT: new-task accuracy right after training minus a network trained on it alone. Protection step: accuracy lost by closing inputs or isolating, after the 2 recovery epochs.

| Arm | ACC | ACC, old tasks | LA | BWT | F | FWT | protection step |
|---|---|---|---|---|---|---|---|
| plain SGD (no protection) | 0.281 [0.274, 0.288] | 0.249 [0.240, 0.257] | 0.734 [0.726, 0.742] | -0.483 [-0.496, -0.469] | 0.483 [0.469, 0.496] | +0.075 [+0.066, +0.086] | 0.000 [0.000, 0.000] |
| plain SGD, shared batch norm | 0.359 [0.347, 0.374] | 0.332 [0.319, 0.346] | 0.734 [0.726, 0.742] | -0.400 [-0.417, -0.383] | 0.400 [0.383, 0.417] | +0.075 [+0.066, +0.086] | 0.000 [0.000, 0.000] |
| use trace, tight | 0.278 [0.267, 0.289] | 0.247 [0.236, 0.257] | 0.737 [0.729, 0.745] | -0.489 [-0.501, -0.478] | 0.489 [0.478, 0.501] | +0.075 [+0.068, +0.082] | -0.003 [-0.009, 0.004] |
| connected paths of use trace, tight | 0.271 [0.260, 0.281] | 0.238 [0.228, 0.249] | 0.742 [0.730, 0.751] | -0.503 [-0.517, -0.489] | 0.503 [0.489, 0.517] | +0.082 [+0.073, +0.092] | -0.001 [-0.008, 0.008] |
| use trace × fragility, tight | 0.272 [0.263, 0.282] | 0.241 [0.232, 0.251] | 0.736 [0.725, 0.746] | -0.495 [-0.503, -0.485] | 0.495 [0.485, 0.503] | +0.075 [+0.065, +0.085] | -0.002 [-0.010, 0.006] |
| fragility, tight | 0.279 [0.270, 0.289] | 0.246 [0.236, 0.257] | 0.742 [0.733, 0.751] | -0.494 [-0.507, -0.484] | 0.494 [0.484, 0.507] | +0.078 [+0.071, +0.086] | -0.005 [-0.011, 0.001] |
| activation (NISPA's ranking), tight | 0.277 [0.266, 0.289] | 0.245 [0.235, 0.257] | 0.739 [0.727, 0.751] | -0.492 [-0.504, -0.478] | 0.492 [0.478, 0.504] | +0.078 [+0.069, +0.089] | -0.002 [-0.011, 0.008] |
| weight magnitude, tight | 0.268 [0.261, 0.276] | 0.235 [0.228, 0.242] | 0.740 [0.729, 0.751] | -0.504 [-0.515, -0.492] | 0.504 [0.492, 0.515] | +0.079 [+0.070, +0.087] | -0.003 [-0.009, 0.004] |
| use trace in an untrained network, tight | 0.282 [0.268, 0.299] | 0.250 [0.234, 0.268] | 0.739 [0.731, 0.748] | -0.488 [-0.503, -0.470] | 0.488 [0.470, 0.503] | +0.074 [+0.065, +0.084] | -0.006 [-0.013, 0.001] |
| random, tight | 0.276 [0.265, 0.287] | 0.245 [0.234, 0.257] | 0.741 [0.731, 0.750] | -0.496 [-0.512, -0.481] | 0.496 [0.481, 0.512] | +0.076 [+0.067, +0.086] | -0.006 [-0.015, 0.003] |
| isolation, by use trace, tight | 0.534 [0.526, 0.541] | 0.526 [0.518, 0.533] | 0.534 [0.526, 0.541] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.076 [+0.067, +0.085] | 0.201 [0.193, 0.209] |
| isolation, by activation, tight | 0.521 [0.513, 0.527] | 0.513 [0.505, 0.519] | 0.521 [0.513, 0.527] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.075 [+0.066, +0.084] | 0.213 [0.205, 0.222] |
| isolation, random, tight | 0.506 [0.497, 0.515] | 0.499 [0.489, 0.510] | 0.506 [0.497, 0.515] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.077 [+0.068, +0.087] | 0.230 [0.218, 0.241] |
| use trace, even | 0.353 [0.338, 0.366] | 0.333 [0.316, 0.347] | 0.702 [0.693, 0.711] | -0.372 [-0.389, -0.355] | 0.372 [0.355, 0.389] | +0.044 [+0.036, +0.053] | 0.003 [-0.002, 0.011] |
| connected paths of use trace, even | 0.350 [0.341, 0.359] | 0.329 [0.319, 0.339] | 0.700 [0.692, 0.709] | -0.373 [-0.385, -0.363] | 0.373 [0.363, 0.385] | +0.044 [+0.035, +0.052] | 0.005 [-0.001, 0.011] |
| use trace × fragility, even | 0.341 [0.331, 0.351] | 0.320 [0.309, 0.330] | 0.704 [0.696, 0.714] | -0.387 [-0.400, -0.372] | 0.387 [0.372, 0.400] | +0.047 [+0.039, +0.055] | 0.004 [-0.002, 0.010] |
| fragility, even | 0.320 [0.300, 0.334] | 0.300 [0.284, 0.312] | 0.695 [0.669, 0.714] | -0.400 [-0.413, -0.388] | 0.400 [0.388, 0.413] | +0.029 [-0.006, +0.050] | -0.004 [-0.014, 0.004] |
| activation (NISPA's ranking), even | 0.332 [0.321, 0.342] | 0.310 [0.299, 0.321] | 0.701 [0.692, 0.710] | -0.395 [-0.410, -0.378] | 0.395 [0.378, 0.410] | +0.036 [+0.029, +0.047] | -0.004 [-0.008, 0.001] |
| weight magnitude, even | 0.335 [0.322, 0.351] | 0.313 [0.299, 0.330] | 0.704 [0.694, 0.714] | -0.393 [-0.409, -0.376] | 0.393 [0.376, 0.409] | +0.046 [+0.037, +0.056] | 0.003 [-0.003, 0.010] |
| use trace in an untrained network, even | 0.294 [0.283, 0.307] | 0.271 [0.258, 0.285] | 0.699 [0.691, 0.707] | -0.432 [-0.447, -0.417] | 0.432 [0.417, 0.447] | +0.039 [+0.033, +0.044] | 0.001 [-0.006, 0.008] |
| random, even | 0.292 [0.282, 0.300] | 0.269 [0.257, 0.278] | 0.707 [0.699, 0.716] | -0.443 [-0.456, -0.432] | 0.443 [0.432, 0.456] | +0.038 [+0.028, +0.049] | -0.008 [-0.014, -0.002] |
| isolation, by use trace, even | 0.602 [0.593, 0.609] | 0.591 [0.584, 0.598] | 0.602 [0.593, 0.609] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.078 [+0.071, +0.085] | 0.136 [0.127, 0.143] |
| isolation, by activation, even | 0.604 [0.598, 0.612] | 0.595 [0.589, 0.603] | 0.604 [0.598, 0.612] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.079 [+0.068, +0.089] | 0.133 [0.124, 0.141] |
| isolation, random, even | 0.578 [0.569, 0.587] | 0.568 [0.559, 0.577] | 0.578 [0.569, 0.587] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.073 [+0.067, +0.081] | 0.155 [0.145, 0.164] |

**What it shows.** Plain SGD learns each task well (LA 0.734) and then forgets most of it (F 0.483), ending at ACC
0.281. Freezing at 3% changes nothing. At 6% it forgets 0.37–0.44 instead of 0.48 but learns new tasks a little worse
(LA about 0.70; FWT about +0.04 instead of +0.075). Isolation forgets nothing (BWT and F exactly 0) and pays once, at
the protection step (0.13–0.16 at 6%, 0.20–0.23 at 3%), which is why its LA equals its ACC. The best arms (isolation
at 6%, 0.60) come within 0.06 of a network trained on each task alone (0.664). Shared batch norm raises plain SGD from
0.281 to 0.359.

### Table 4. Old-task accuracy over the stream (own head, R1)

| Arm | after task 4 | after task 8 | after task 12 | after task 16 |
|---|---|---|---|---|
| plain SGD (no protection) | 0.283 [0.256, 0.310] | 0.255 [0.241, 0.270] | 0.245 [0.230, 0.259] | 0.249 [0.240, 0.257] |
| plain SGD, shared batch norm | 0.399 [0.356, 0.440] | 0.362 [0.336, 0.381] | 0.321 [0.304, 0.338] | 0.332 [0.319, 0.346] |
| use trace, tight | 0.276 [0.248, 0.310] | 0.253 [0.243, 0.265] | 0.255 [0.245, 0.264] | 0.247 [0.236, 0.257] |
| connected paths of use trace, tight | 0.258 [0.232, 0.288] | 0.252 [0.243, 0.260] | 0.259 [0.247, 0.271] | 0.238 [0.228, 0.249] |
| use trace × fragility, tight | 0.284 [0.256, 0.314] | 0.257 [0.237, 0.278] | 0.258 [0.243, 0.273] | 0.241 [0.232, 0.251] |
| fragility, tight | 0.287 [0.261, 0.319] | 0.253 [0.241, 0.265] | 0.247 [0.237, 0.257] | 0.246 [0.236, 0.257] |
| activation (NISPA's ranking), tight | 0.272 [0.250, 0.293] | 0.256 [0.238, 0.274] | 0.249 [0.237, 0.261] | 0.245 [0.235, 0.257] |
| weight magnitude, tight | 0.278 [0.253, 0.302] | 0.254 [0.242, 0.266] | 0.249 [0.240, 0.259] | 0.235 [0.228, 0.242] |
| use trace in an untrained network, tight | 0.290 [0.267, 0.319] | 0.252 [0.238, 0.265] | 0.256 [0.246, 0.266] | 0.250 [0.234, 0.268] |
| random, tight | 0.288 [0.253, 0.325] | 0.244 [0.230, 0.258] | 0.241 [0.226, 0.256] | 0.245 [0.234, 0.257] |
| isolation, by use trace, tight | 0.360 [0.325, 0.392] | 0.443 [0.425, 0.459] | 0.494 [0.481, 0.507] | 0.526 [0.518, 0.533] |
| isolation, by activation, tight | 0.348 [0.337, 0.359] | 0.428 [0.411, 0.444] | 0.479 [0.468, 0.488] | 0.513 [0.505, 0.519] |
| isolation, random, tight | 0.340 [0.318, 0.365] | 0.431 [0.411, 0.448] | 0.472 [0.460, 0.484] | 0.499 [0.489, 0.510] |
| use trace, even | 0.270 [0.243, 0.297] | 0.262 [0.249, 0.275] | 0.268 [0.254, 0.281] | 0.333 [0.316, 0.347] |
| connected paths of use trace, even | 0.254 [0.230, 0.278] | 0.261 [0.245, 0.275] | 0.270 [0.258, 0.284] | 0.329 [0.319, 0.339] |
| use trace × fragility, even | 0.271 [0.244, 0.303] | 0.254 [0.241, 0.267] | 0.259 [0.245, 0.272] | 0.320 [0.309, 0.330] |
| fragility, even | 0.267 [0.247, 0.289] | 0.246 [0.233, 0.258] | 0.261 [0.247, 0.275] | 0.300 [0.284, 0.312] |
| activation (NISPA's ranking), even | 0.274 [0.253, 0.297] | 0.254 [0.237, 0.271] | 0.255 [0.240, 0.270] | 0.310 [0.299, 0.321] |
| weight magnitude, even | 0.262 [0.238, 0.288] | 0.248 [0.236, 0.261] | 0.259 [0.251, 0.269] | 0.313 [0.299, 0.330] |
| use trace in an untrained network, even | 0.262 [0.236, 0.292] | 0.253 [0.240, 0.264] | 0.245 [0.234, 0.256] | 0.271 [0.258, 0.285] |
| random, even | 0.266 [0.250, 0.283] | 0.244 [0.226, 0.260] | 0.252 [0.237, 0.267] | 0.269 [0.257, 0.278] |
| isolation, by use trace, even | 0.385 [0.359, 0.412] | 0.492 [0.474, 0.507] | 0.551 [0.543, 0.560] | 0.591 [0.584, 0.598] |
| isolation, by activation, even | 0.391 [0.369, 0.413] | 0.500 [0.483, 0.516] | 0.557 [0.545, 0.569] | 0.595 [0.589, 0.603] |
| isolation, random, even | 0.362 [0.342, 0.385] | 0.466 [0.448, 0.482] | 0.527 [0.516, 0.539] | 0.568 [0.559, 0.577] |

**What it shows.** Plain SGD and every freezing arm at 3% sit at about 0.25 from task 8 on. Freezing at 6% follows
them until task 12 and rises only by task 16 (to 0.27–0.33), when nearly all channels are frozen. Isolation rises
along the stream (0.34–0.39 after task 4, 0.57–0.60 after task 16): each later task reads more earlier channels and
keeps more, so the first tasks are the weakest. Shared batch norm helps plain SGD at every point (+0.08 to +0.12).

### Table 5. Forward transfer by position in the stream (new-task accuracy minus a network trained on that task alone)

| Arm | tasks 2–6 | tasks 7–11 | tasks 12–16 | share of tasks helped |
|---|---|---|---|---|
| plain SGD (no protection) | +0.038 [+0.029, +0.048] | +0.081 [+0.060, +0.104] | +0.106 [+0.095, +0.116] | 0.913 [0.873, 0.947] |
| plain SGD, shared batch norm | +0.038 [+0.029, +0.048] | +0.081 [+0.060, +0.104] | +0.106 [+0.095, +0.116] | 0.913 [0.873, 0.947] |
| use trace, tight | +0.050 [+0.039, +0.060] | +0.083 [+0.068, +0.099] | +0.091 [+0.081, +0.103] | 0.953 [0.927, 0.980] |
| connected paths of use trace, tight | +0.058 [+0.045, +0.071] | +0.086 [+0.068, +0.107] | +0.100 [+0.090, +0.110] | 0.933 [0.900, 0.967] |
| use trace × fragility, tight | +0.044 [+0.030, +0.058] | +0.088 [+0.070, +0.108] | +0.092 [+0.076, +0.109] | 0.907 [0.873, 0.940] |
| fragility, tight | +0.048 [+0.037, +0.058] | +0.092 [+0.078, +0.106] | +0.095 [+0.083, +0.109] | 0.933 [0.893, 0.973] |
| activation (NISPA's ranking), tight | +0.045 [+0.036, +0.056] | +0.091 [+0.072, +0.111] | +0.097 [+0.086, +0.109] | 0.927 [0.893, 0.960] |
| weight magnitude, tight | +0.054 [+0.043, +0.063] | +0.090 [+0.069, +0.113] | +0.092 [+0.079, +0.103] | 0.913 [0.860, 0.960] |
| use trace in an untrained network, tight | +0.045 [+0.037, +0.054] | +0.083 [+0.063, +0.105] | +0.093 [+0.080, +0.107] | 0.900 [0.867, 0.940] |
| random, tight | +0.046 [+0.035, +0.059] | +0.088 [+0.074, +0.107] | +0.094 [+0.081, +0.110] | 0.900 [0.853, 0.940] |
| isolation, by use trace, tight | +0.040 [+0.030, +0.052] | +0.083 [+0.062, +0.105] | +0.105 [+0.090, +0.119] | 0.873 [0.847, 0.900] |
| isolation, by activation, tight | +0.042 [+0.029, +0.053] | +0.081 [+0.068, +0.098] | +0.101 [+0.089, +0.115] | 0.947 [0.913, 0.973] |
| isolation, random, tight | +0.039 [+0.022, +0.053] | +0.083 [+0.065, +0.105] | +0.109 [+0.095, +0.123] | 0.907 [0.873, 0.940] |
| use trace, even | +0.042 [+0.033, +0.052] | +0.061 [+0.048, +0.077] | +0.029 [+0.017, +0.042] | 0.773 [0.727, 0.820] |
| connected paths of use trace, even | +0.042 [+0.030, +0.054] | +0.065 [+0.052, +0.080] | +0.025 [+0.009, +0.043] | 0.820 [0.760, 0.873] |
| use trace × fragility, even | +0.052 [+0.040, +0.066] | +0.062 [+0.044, +0.080] | +0.026 [+0.015, +0.036] | 0.833 [0.773, 0.873] |
| fragility, even | +0.040 [+0.034, +0.047] | +0.043 [-0.007, +0.078] | +0.002 [-0.053, +0.037] | 0.760 [0.660, 0.840] |
| activation (NISPA's ranking), even | +0.035 [+0.027, +0.044] | +0.053 [+0.036, +0.074] | +0.021 [+0.006, +0.034] | 0.727 [0.687, 0.760] |
| weight magnitude, even | +0.044 [+0.031, +0.056] | +0.065 [+0.046, +0.086] | +0.028 [+0.016, +0.040] | 0.807 [0.733, 0.873] |
| use trace in an untrained network, even | +0.042 [+0.031, +0.052] | +0.057 [+0.044, +0.069] | +0.017 [+0.005, +0.029] | 0.767 [0.713, 0.820] |
| random, even | +0.037 [+0.029, +0.048] | +0.058 [+0.037, +0.081] | +0.018 [+0.002, +0.032] | 0.787 [0.733, 0.833] |
| isolation, by use trace, even | +0.047 [+0.037, +0.059] | +0.088 [+0.072, +0.105] | +0.099 [+0.088, +0.110] | 0.940 [0.907, 0.973] |
| isolation, by activation, even | +0.047 [+0.035, +0.059] | +0.086 [+0.068, +0.106] | +0.102 [+0.090, +0.115] | 0.893 [0.853, 0.933] |
| isolation, random, even | +0.031 [+0.022, +0.039] | +0.087 [+0.072, +0.105] | +0.102 [+0.092, +0.114] | 0.913 [0.880, 0.947] |

**What it shows.** Learning earlier tasks first helps a new task in every arm (all values positive; 73–95% of tasks
helped), and the help grows along the stream: under plain SGD from +0.038 to +0.106. Isolation and freezing at 3% keep
this growth. Freezing at 6% loses most of it on tasks 12–16 (+0.002 to +0.029), when two-thirds or more of the
channels are frozen and a new task has little left to learn with; its share of tasks helped drops to 0.73–0.83.

### Table 6. Recovery readouts at the end of the stream (old tasks)

R1: own head as is. R2: head refitted in closed form on 10 images per class. R3: a copy relearned for 30 steps on 5 images per class. Savings: seen minus never-seen tasks under one generic protocol (not run for isolation).

| Arm | R1 | R2 | R3 | savings, R2 | savings, R3 |
|---|---|---|---|---|---|
| plain SGD (no protection) | 0.249 [0.240, 0.257] | 0.482 [0.469, 0.493] | 0.554 [0.545, 0.564] | +0.030 [+0.006, +0.054] | +0.025 [-0.001, +0.052] |
| plain SGD, shared batch norm | 0.332 [0.319, 0.346] | 0.554 [0.543, 0.564] | 0.560 [0.551, 0.570] | — | — |
| use trace, tight | 0.247 [0.236, 0.257] | 0.473 [0.462, 0.483] | 0.465 [0.452, 0.479] | +0.023 [+0.001, +0.048] | +0.017 [-0.020, +0.050] |
| connected paths of use trace, tight | 0.238 [0.228, 0.249] | 0.479 [0.471, 0.486] | 0.466 [0.458, 0.472] | +0.019 [-0.006, +0.046] | +0.024 [-0.005, +0.048] |
| use trace × fragility, tight | 0.241 [0.232, 0.251] | 0.469 [0.456, 0.481] | 0.462 [0.451, 0.472] | +0.022 [+0.006, +0.040] | +0.020 [-0.008, +0.049] |
| fragility, tight | 0.246 [0.236, 0.257] | 0.480 [0.471, 0.490] | 0.467 [0.458, 0.478] | +0.026 [-0.001, +0.056] | +0.023 [-0.010, +0.065] |
| activation (NISPA's ranking), tight | 0.245 [0.235, 0.257] | 0.477 [0.462, 0.492] | 0.481 [0.471, 0.493] | +0.033 [+0.007, +0.061] | +0.038 [+0.012, +0.062] |
| weight magnitude, tight | 0.235 [0.228, 0.242] | 0.464 [0.454, 0.475] | 0.444 [0.433, 0.453] | +0.023 [-0.004, +0.054] | +0.015 [-0.008, +0.036] |
| use trace in an untrained network, tight | 0.250 [0.234, 0.268] | 0.466 [0.455, 0.479] | 0.469 [0.461, 0.477] | +0.031 [+0.008, +0.055] | +0.011 [-0.017, +0.037] |
| random, tight | 0.245 [0.234, 0.257] | 0.465 [0.456, 0.474] | 0.466 [0.457, 0.476] | +0.018 [-0.004, +0.036] | +0.012 [-0.022, +0.047] |
| isolation, by use trace, tight | 0.526 [0.518, 0.533] | 0.508 [0.502, 0.513] | 0.410 [0.401, 0.419] | — | — |
| isolation, by activation, tight | 0.513 [0.505, 0.519] | 0.495 [0.486, 0.503] | 0.403 [0.393, 0.413] | — | — |
| isolation, random, tight | 0.499 [0.489, 0.510] | 0.487 [0.480, 0.495] | 0.400 [0.394, 0.406] | — | — |
| use trace, even | 0.333 [0.316, 0.347] | 0.481 [0.474, 0.487] | 0.406 [0.392, 0.418] | +0.038 [+0.017, +0.058] | +0.008 [-0.030, +0.043] |
| connected paths of use trace, even | 0.329 [0.319, 0.339] | 0.477 [0.466, 0.488] | 0.422 [0.411, 0.435] | +0.038 [+0.014, +0.065] | +0.026 [-0.002, +0.053] |
| use trace × fragility, even | 0.320 [0.309, 0.330] | 0.471 [0.464, 0.477] | 0.399 [0.390, 0.407] | +0.036 [+0.004, +0.067] | +0.028 [-0.004, +0.062] |
| fragility, even | 0.300 [0.284, 0.312] | 0.457 [0.448, 0.468] | 0.411 [0.401, 0.422] | +0.022 [-0.003, +0.046] | +0.009 [-0.019, +0.034] |
| activation (NISPA's ranking), even | 0.310 [0.299, 0.321] | 0.460 [0.450, 0.469] | 0.425 [0.415, 0.434] | +0.038 [+0.017, +0.062] | +0.007 [-0.018, +0.032] |
| weight magnitude, even | 0.313 [0.299, 0.330] | 0.480 [0.469, 0.491] | 0.401 [0.392, 0.410] | +0.029 [+0.008, +0.055] | +0.033 [+0.010, +0.057] |
| use trace in an untrained network, even | 0.271 [0.258, 0.285] | 0.428 [0.414, 0.440] | 0.408 [0.399, 0.417] | +0.024 [+0.002, +0.048] | +0.014 [-0.012, +0.043] |
| random, even | 0.269 [0.257, 0.278] | 0.432 [0.418, 0.446] | 0.416 [0.408, 0.423] | +0.016 [-0.002, +0.036] | -0.004 [-0.028, +0.012] |
| isolation, by use trace, even | 0.591 [0.584, 0.598] | 0.551 [0.542, 0.560] | 0.462 [0.447, 0.474] | — | — |
| isolation, by activation, even | 0.595 [0.589, 0.603] | 0.551 [0.544, 0.559] | 0.462 [0.455, 0.470] | — | — |
| isolation, random, even | 0.568 [0.559, 0.577] | 0.533 [0.524, 0.541] | 0.436 [0.422, 0.451] | — | — |

**What it shows.** Refitting the head on 10 images per class (R2) lifts plain SGD from 0.249 to 0.482 and every
freezing arm to 0.43–0.48. So most of what plain SGD loses is the head's fit to features that moved, not the features
themselves, and after a refit freezing keeps no more than plain SGD. Isolation is highest as it stands (0.57–0.60 at
6%); repairs on a few images only lower it. A short relearn (R3) helps plain SGD most (0.554) and frozen networks less
(0.40–0.48), since frozen channels cannot move. Savings are small (0 to +0.04): having seen a task before helps only a
little when relearning it.

### Table 7. Cost of the protection step, channels owned and run time

Closing cost (partial protection only): new-task accuracy lost the moment inputs from free channels into its protected channels are set to 0, before recovery. Protection step: what is still lost after the 2 recovery epochs (partial: closing; isolation: reading only its own and earlier tasks' channels).

| Arm | closing cost, before recovery | protection step, after recovery | share of channels owned at the end | minutes per run |
|---|---|---|---|---|
| plain SGD (no protection) | — | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 6.3 |
| plain SGD, shared batch norm | — | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4.6 |
| use trace, tight | 0.094 [0.086, 0.102] | -0.003 [-0.009, 0.004] | 0.480 [0.480, 0.480] | 6.1 |
| connected paths of use trace, tight | 0.088 [0.080, 0.097] | -0.001 [-0.008, 0.008] | 0.480 [0.480, 0.480] | 6.2 |
| use trace × fragility, tight | 0.082 [0.071, 0.091] | -0.002 [-0.010, 0.006] | 0.480 [0.480, 0.480] | 6.5 |
| fragility, tight | 0.059 [0.051, 0.067] | -0.005 [-0.011, 0.001] | 0.480 [0.480, 0.480] | 6.3 |
| activation (NISPA's ranking), tight | 0.064 [0.054, 0.074] | -0.002 [-0.011, 0.008] | 0.480 [0.480, 0.480] | 6.2 |
| weight magnitude, tight | 0.083 [0.073, 0.092] | -0.003 [-0.009, 0.004] | 0.480 [0.480, 0.480] | 6.1 |
| use trace in an untrained network, tight | 0.058 [0.048, 0.069] | -0.006 [-0.013, 0.001] | 0.480 [0.480, 0.480] | 6.7 |
| random, tight | 0.048 [0.042, 0.054] | -0.006 [-0.015, 0.003] | 0.480 [0.480, 0.480] | 6.1 |
| isolation, by use trace, tight | — | 0.201 [0.193, 0.209] | 0.480 [0.480, 0.480] | 5.1 |
| isolation, by activation, tight | — | 0.213 [0.205, 0.222] | 0.480 [0.480, 0.480] | 5.1 |
| isolation, random, tight | — | 0.230 [0.218, 0.241] | 0.480 [0.480, 0.480] | 5.1 |
| use trace, even | 0.184 [0.168, 0.199] | 0.003 [-0.002, 0.011] | 0.960 [0.960, 0.960] | 6.0 |
| connected paths of use trace, even | 0.191 [0.171, 0.215] | 0.005 [-0.001, 0.011] | 0.960 [0.960, 0.960] | 6.2 |
| use trace × fragility, even | 0.147 [0.134, 0.160] | 0.004 [-0.002, 0.010] | 0.960 [0.960, 0.960] | 6.2 |
| fragility, even | 0.129 [0.117, 0.142] | -0.004 [-0.014, 0.004] | 0.960 [0.960, 0.960] | 6.3 |
| activation (NISPA's ranking), even | 0.163 [0.145, 0.182] | -0.004 [-0.008, 0.001] | 0.960 [0.960, 0.960] | 6.2 |
| weight magnitude, even | 0.140 [0.122, 0.159] | 0.003 [-0.003, 0.010] | 0.960 [0.960, 0.960] | 6.1 |
| use trace in an untrained network, even | 0.140 [0.127, 0.154] | 0.001 [-0.006, 0.008] | 0.960 [0.960, 0.960] | 6.7 |
| random, even | 0.131 [0.120, 0.142] | -0.008 [-0.014, -0.002] | 0.960 [0.960, 0.960] | 6.1 |
| isolation, by use trace, even | — | 0.136 [0.127, 0.143] | 0.960 [0.960, 0.960] | 5.1 |
| isolation, by activation, even | — | 0.133 [0.124, 0.141] | 0.960 [0.960, 0.960] | 5.3 |
| isolation, random, even | — | 0.155 [0.145, 0.164] | 0.960 [0.960, 0.960] | 5.1 |

**What it shows.** Cutting the inputs of the chosen channels costs the new task 0.05–0.19 at first: more at 6% than
at 3%, and most for the use trace and connected paths, which cut the channels the task uses most. Two recovery epochs
remove this cost (about 0 after recovery). Isolation's cost stays: cutting a task down to its own and earlier tasks'
channels costs 0.13–0.16 at 6% and 0.20–0.23 at 3%, least when channels are chosen by the use trace or activation.
Isolation runs are about a minute faster.

### Table 8. Paired differences against plain SGD

| Arm − SGD | ACC | LA | BWT | F | FWT |
|---|---|---|---|---|---|
| plain SGD, shared batch norm | +0.078 [+0.066, +0.090] | +0.000 [+0.000, +0.000] | +0.083 [+0.070, +0.096] | -0.083 [-0.096, -0.070] | +0.000 [+0.000, +0.000] |
| use trace, tight | -0.003 [-0.018, +0.011] | +0.003 [-0.007, +0.012] | -0.006 [-0.024, +0.011] | +0.006 [-0.011, +0.024] | -0.000 [-0.007, +0.006] |
| connected paths of use trace, tight | -0.011 [-0.025, +0.005] | +0.007 [-0.001, +0.015] | -0.020 [-0.032, -0.005] | +0.020 [+0.005, +0.032] | +0.006 [+0.001, +0.011] |
| use trace × fragility, tight | -0.009 [-0.022, +0.002] | +0.002 [-0.008, +0.012] | -0.012 [-0.020, -0.004] | +0.012 [+0.004, +0.020] | -0.000 [-0.011, +0.012] |
| fragility, tight | -0.002 [-0.015, +0.009] | +0.008 [-0.001, +0.018] | -0.011 [-0.029, +0.007] | +0.011 [-0.007, +0.029] | +0.003 [-0.003, +0.009] |
| activation (NISPA's ranking), tight | -0.004 [-0.019, +0.012] | +0.004 [-0.006, +0.015] | -0.009 [-0.023, +0.006] | +0.009 [-0.006, +0.023] | +0.003 [-0.004, +0.010] |
| weight magnitude, tight | -0.013 [-0.023, -0.003] | +0.006 [-0.004, +0.015] | -0.021 [-0.030, -0.009] | +0.021 [+0.009, +0.030] | +0.004 [-0.005, +0.013] |
| use trace in an untrained network, tight | +0.001 [-0.014, +0.017] | +0.005 [-0.004, +0.014] | -0.005 [-0.021, +0.014] | +0.005 [-0.014, +0.021] | -0.001 [-0.008, +0.006] |
| random, tight | -0.005 [-0.013, +0.004] | +0.007 [-0.006, +0.019] | -0.013 [-0.027, +0.001] | +0.013 [-0.001, +0.027] | +0.001 [-0.007, +0.010] |
| isolation, by use trace, tight | +0.252 [+0.240, +0.265] | -0.200 [-0.209, -0.192] | +0.483 [+0.469, +0.496] | -0.483 [-0.496, -0.469] | +0.001 [-0.006, +0.008] |
| isolation, by activation, tight | +0.239 [+0.228, +0.249] | -0.213 [-0.224, -0.204] | +0.483 [+0.469, +0.496] | -0.483 [-0.496, -0.469] | -0.000 [-0.007, +0.007] |
| isolation, random, tight | +0.225 [+0.214, +0.236] | -0.228 [-0.242, -0.214] | +0.483 [+0.469, +0.496] | -0.483 [-0.496, -0.469] | +0.002 [-0.004, +0.009] |
| use trace, even | +0.072 [+0.056, +0.087] | -0.032 [-0.040, -0.024] | +0.111 [+0.092, +0.129] | -0.111 [-0.129, -0.092] | -0.031 [-0.039, -0.023] |
| connected paths of use trace, even | +0.069 [+0.058, +0.081] | -0.034 [-0.044, -0.025] | +0.110 [+0.094, +0.124] | -0.110 [-0.124, -0.094] | -0.031 [-0.040, -0.021] |
| use trace × fragility, even | +0.060 [+0.046, +0.073] | -0.030 [-0.039, -0.021] | +0.096 [+0.080, +0.113] | -0.096 [-0.113, -0.080] | -0.028 [-0.037, -0.020] |
| fragility, even | +0.039 [+0.015, +0.054] | -0.039 [-0.062, -0.022] | +0.083 [+0.075, +0.090] | -0.083 [-0.090, -0.075] | -0.046 [-0.077, -0.027] |
| activation (NISPA's ranking), even | +0.050 [+0.037, +0.061] | -0.033 [-0.039, -0.027] | +0.088 [+0.071, +0.104] | -0.088 [-0.104, -0.071] | -0.039 [-0.045, -0.033] |
| weight magnitude, even | +0.054 [+0.039, +0.070] | -0.031 [-0.040, -0.022] | +0.090 [+0.073, +0.107] | -0.090 [-0.107, -0.073] | -0.029 [-0.037, -0.021] |
| use trace in an untrained network, even | +0.013 [+0.000, +0.026] | -0.035 [-0.041, -0.029] | +0.051 [+0.038, +0.066] | -0.051 [-0.066, -0.038] | -0.036 [-0.044, -0.030] |
| random, even | +0.010 [+0.002, +0.019] | -0.027 [-0.034, -0.020] | +0.040 [+0.025, +0.055] | -0.040 [-0.055, -0.025] | -0.037 [-0.043, -0.030] |
| isolation, by use trace, even | +0.320 [+0.307, +0.332] | -0.133 [-0.142, -0.123] | +0.483 [+0.469, +0.496] | -0.483 [-0.496, -0.469] | +0.003 [-0.004, +0.009] |
| isolation, by activation, even | +0.323 [+0.312, +0.334] | -0.130 [-0.139, -0.122] | +0.483 [+0.469, +0.496] | -0.483 [-0.496, -0.469] | +0.004 [-0.005, +0.012] |
| isolation, random, even | +0.297 [+0.282, +0.310] | -0.156 [-0.164, -0.148] | +0.483 [+0.469, +0.496] | -0.483 [-0.496, -0.469] | -0.002 [-0.007, +0.004] |

**What it shows.** At 3%, no freezing rule differs much from plain SGD (all within 0.013; weight magnitude is
slightly worse). At 6%, every freezing arm keeps more than plain SGD (+0.010 to +0.072 ACC, forgetting 0.04–0.11 less)
but learns new tasks worse (LA 0.03–0.04 lower, FWT 0.03–0.05 lower). Isolation gains 0.23–0.32 ACC: it removes all
forgetting at a cost of 0.13–0.23 in LA, and leaves forward transfer unchanged.

### Table 9. Paired differences against random selection (same budget and family)

| Arm − random | ACC | LA | F | FWT |
|---|---|---|---|---|
| use trace, tight | +0.002 [-0.013, +0.015] | -0.004 [-0.011, +0.002] | -0.007 [-0.022, +0.011] | -0.002 [-0.007, +0.004] |
| connected paths of use trace, tight | -0.006 [-0.019, +0.008] | +0.000 [-0.010, +0.011] | +0.007 [-0.010, +0.023] | +0.005 [-0.002, +0.011] |
| use trace × fragility, tight | -0.004 [-0.019, +0.010] | -0.005 [-0.011, +0.001] | -0.001 [-0.015, +0.013] | -0.001 [-0.007, +0.006] |
| fragility, tight | +0.003 [-0.012, +0.018] | +0.001 [-0.005, +0.007] | -0.002 [-0.015, +0.012] | +0.002 [-0.003, +0.007] |
| activation (NISPA's ranking), tight | +0.001 [-0.016, +0.018] | -0.003 [-0.010, +0.004] | -0.004 [-0.022, +0.013] | +0.002 [-0.006, +0.010] |
| weight magnitude, tight | -0.008 [-0.020, +0.003] | -0.001 [-0.009, +0.006] | +0.008 [-0.006, +0.022] | +0.003 [-0.006, +0.011] |
| use trace in an untrained network, tight | +0.006 [-0.006, +0.020] | -0.002 [-0.008, +0.004] | -0.008 [-0.024, +0.006] | -0.002 [-0.008, +0.003] |
| isolation, by use trace, tight | +0.028 [+0.015, +0.040] | +0.028 [+0.015, +0.040] | +0.000 [+0.000, +0.000] | -0.001 [-0.006, +0.004] |
| isolation, by activation, tight | +0.015 [+0.003, +0.026] | +0.015 [+0.003, +0.026] | +0.000 [+0.000, +0.000] | -0.002 [-0.009, +0.004] |
| use trace, even | +0.061 [+0.047, +0.076] | -0.005 [-0.015, +0.004] | -0.071 [-0.087, -0.056] | +0.006 [-0.003, +0.016] |
| connected paths of use trace, even | +0.058 [+0.047, +0.069] | -0.007 [-0.019, +0.004] | -0.070 [-0.084, -0.058] | +0.006 [-0.004, +0.016] |
| use trace × fragility, even | +0.050 [+0.036, +0.066] | -0.004 [-0.013, +0.007] | -0.057 [-0.071, -0.045] | +0.009 [+0.000, +0.018] |
| fragility, even | +0.028 [+0.004, +0.048] | -0.012 [-0.038, +0.007] | -0.043 [-0.056, -0.030] | -0.009 [-0.040, +0.009] |
| activation (NISPA's ranking), even | +0.040 [+0.025, +0.054] | -0.006 [-0.017, +0.002] | -0.049 [-0.069, -0.031] | -0.002 [-0.011, +0.007] |
| weight magnitude, even | +0.043 [+0.026, +0.062] | -0.004 [-0.012, +0.004] | -0.050 [-0.069, -0.034] | +0.008 [+0.002, +0.015] |
| use trace in an untrained network, even | +0.002 [-0.011, +0.016] | -0.008 [-0.018, +0.002] | -0.011 [-0.028, +0.007] | +0.001 [-0.008, +0.009] |
| isolation, by use trace, even | +0.023 [+0.017, +0.029] | +0.023 [+0.017, +0.029] | +0.000 [+0.000, +0.000] | +0.004 [-0.000, +0.010] |
| isolation, by activation, even | +0.026 [+0.020, +0.033] | +0.026 [+0.020, +0.033] | +0.000 [+0.000, +0.000] | +0.005 [-0.002, +0.012] |

**What it shows.** At 3%, no freezing rule differs from random. At 6%, every rule computed on the trained network
beats random by 0.03–0.06, all by forgetting less (F 0.04–0.07 lower) with the same learning (LA and FWT about
equal). The use trace in an untrained network does not (+0.002), so the gain comes from what the task learned, not
from the network's wiring. Under isolation, the use trace and activation beat random by 0.015–0.028, all of it in LA:
they keep more of a task when it is cut down to them.

### Table 10. Isolation against partial protection, same selection rule and budget

| Rule, budget | ACC | LA | F | FWT |
|---|---|---|---|---|
| use trace, tight | +0.256 [+0.248, +0.262] | -0.203 [-0.213, -0.194] | -0.489 [-0.501, -0.478] | +0.001 [-0.004, +0.006] |
| activation (NISPA's ranking), tight | +0.243 [+0.233, +0.254] | -0.218 [-0.230, -0.208] | -0.492 [-0.504, -0.478] | -0.003 [-0.010, +0.003] |
| random, tight | +0.230 [+0.219, +0.242] | -0.235 [-0.251, -0.219] | -0.496 [-0.512, -0.481] | +0.001 [-0.005, +0.006] |
| use trace, even | +0.248 [+0.233, +0.264] | -0.101 [-0.108, -0.093] | -0.372 [-0.389, -0.355] | +0.034 [+0.028, +0.040] |
| activation (NISPA's ranking), even | +0.273 [+0.263, +0.283] | -0.097 [-0.105, -0.088] | -0.395 [-0.410, -0.378] | +0.042 [+0.033, +0.051] |
| random, even | +0.286 [+0.272, +0.302] | -0.129 [-0.138, -0.119] | -0.443 [-0.456, -0.432] | +0.035 [+0.028, +0.043] |

**What it shows.** Changing only how channels are protected, with the same rule and budget, adds 0.23–0.29 ACC. All
of it comes from removing forgetting (F 0.37–0.50 lower); isolation pays 0.10–0.24 in LA for it. At 6% isolation
also restores forward transfer (+0.03 to +0.04), which freezing loses on the late tasks.

### Table 11. Exploration seeds (910–914): standard metrics

ACC: mean final accuracy over all 16 tasks. LA: accuracy on each task when its step ends (after any protection). BWT: final minus that. F: best minus final. FWT: new-task accuracy right after training minus a network trained on it alone. Protection step: accuracy lost by closing inputs or isolating, after the 2 recovery epochs.

| Arm | ACC | ACC, old tasks | LA | BWT | F | FWT | protection step |
|---|---|---|---|---|---|---|---|
| plain SGD (no protection) | 0.271 [0.262, 0.280] | 0.238 [0.229, 0.246] | 0.728 [0.717, 0.740] | -0.487 [-0.498, -0.475] | 0.487 [0.475, 0.498] | +0.089 [+0.079, +0.101] | 0.000 [0.000, 0.000] |
| plain SGD, shared batch norm | 0.370 [0.333, 0.406] | 0.343 [0.307, 0.380] | 0.728 [0.717, 0.740] | -0.382 [-0.420, -0.344] | 0.382 [0.344, 0.420] | +0.089 [+0.079, +0.101] | 0.000 [0.000, 0.000] |
| use trace, tight | 0.273 [0.261, 0.287] | 0.241 [0.230, 0.254] | 0.735 [0.727, 0.740] | -0.492 [-0.510, -0.469] | 0.492 [0.469, 0.510] | +0.089 [+0.078, +0.099] | -0.006 [-0.015, 0.001] |
| connected paths of use trace, tight | 0.274 [0.258, 0.296] | 0.241 [0.226, 0.262] | 0.735 [0.731, 0.741] | -0.492 [-0.509, -0.474] | 0.492 [0.474, 0.509] | +0.088 [+0.078, +0.096] | -0.008 [-0.010, -0.005] |
| use trace × fragility, tight | 0.274 [0.267, 0.281] | 0.242 [0.234, 0.251] | 0.732 [0.725, 0.740] | -0.489 [-0.497, -0.480] | 0.489 [0.480, 0.497] | +0.083 [+0.074, +0.093] | -0.010 [-0.021, 0.003] |
| fragility, tight | 0.274 [0.255, 0.296] | 0.243 [0.222, 0.266] | 0.733 [0.729, 0.737] | -0.489 [-0.509, -0.467] | 0.489 [0.467, 0.509] | +0.088 [+0.079, +0.097] | -0.006 [-0.017, 0.005] |
| activation (NISPA's ranking), tight | 0.277 [0.261, 0.293] | 0.245 [0.231, 0.261] | 0.728 [0.722, 0.735] | -0.482 [-0.493, -0.470] | 0.482 [0.470, 0.493] | +0.088 [+0.078, +0.097] | -0.001 [-0.007, 0.005] |
| weight magnitude, tight | 0.284 [0.266, 0.301] | 0.252 [0.233, 0.268] | 0.734 [0.725, 0.742] | -0.481 [-0.494, -0.466] | 0.481 [0.466, 0.494] | +0.091 [+0.077, +0.102] | -0.004 [-0.015, 0.006] |
| use trace in an untrained network, tight | 0.278 [0.265, 0.290] | 0.245 [0.234, 0.256] | 0.733 [0.728, 0.738] | -0.486 [-0.503, -0.469] | 0.486 [0.469, 0.503] | +0.080 [+0.065, +0.092] | -0.014 [-0.021, -0.004] |
| random, tight | 0.264 [0.256, 0.271] | 0.232 [0.220, 0.243] | 0.740 [0.734, 0.745] | -0.508 [-0.518, -0.494] | 0.508 [0.494, 0.518] | +0.087 [+0.076, +0.097] | -0.013 [-0.023, -0.004] |
| isolation, by use trace, tight | 0.512 [0.499, 0.530] | 0.501 [0.485, 0.517] | 0.512 [0.499, 0.530] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.094 [+0.086, +0.105] | 0.221 [0.215, 0.227] |
| isolation, by activation, tight | 0.517 [0.510, 0.526] | 0.509 [0.499, 0.519] | 0.517 [0.510, 0.526] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.082 [+0.074, +0.093] | 0.204 [0.194, 0.215] |
| isolation, random, tight | 0.498 [0.488, 0.508] | 0.490 [0.477, 0.502] | 0.498 [0.488, 0.508] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.082 [+0.073, +0.091] | 0.224 [0.213, 0.235] |
| use trace, even | 0.359 [0.338, 0.379] | 0.338 [0.313, 0.360] | 0.697 [0.687, 0.707] | -0.361 [-0.376, -0.344] | 0.361 [0.344, 0.376] | +0.062 [+0.046, +0.077] | 0.006 [-0.006, 0.017] |
| connected paths of use trace, even | 0.346 [0.342, 0.351] | 0.325 [0.318, 0.331] | 0.694 [0.688, 0.700] | -0.370 [-0.377, -0.364] | 0.370 [0.364, 0.377] | +0.053 [+0.036, +0.067] | 0.000 [-0.012, 0.013] |
| use trace × fragility, even | 0.331 [0.305, 0.362] | 0.307 [0.277, 0.340] | 0.696 [0.688, 0.703] | -0.390 [-0.411, -0.357] | 0.390 [0.357, 0.411] | +0.051 [+0.037, +0.063] | -0.003 [-0.012, 0.006] |
| fragility, even | 0.322 [0.298, 0.346] | 0.298 [0.278, 0.319] | 0.700 [0.691, 0.708] | -0.403 [-0.433, -0.374] | 0.403 [0.374, 0.433] | +0.057 [+0.044, +0.069] | -0.002 [-0.010, 0.006] |
| activation (NISPA's ranking), even | 0.338 [0.323, 0.359] | 0.316 [0.300, 0.337] | 0.692 [0.682, 0.702] | -0.377 [-0.397, -0.358] | 0.377 [0.358, 0.397] | +0.051 [+0.047, +0.056] | 0.001 [-0.010, 0.012] |
| weight magnitude, even | 0.315 [0.291, 0.338] | 0.291 [0.271, 0.314] | 0.698 [0.692, 0.704] | -0.409 [-0.431, -0.381] | 0.409 [0.381, 0.431] | +0.049 [+0.041, +0.059] | -0.007 [-0.020, 0.006] |
| use trace in an untrained network, even | 0.304 [0.289, 0.327] | 0.281 [0.265, 0.303] | 0.701 [0.686, 0.715] | -0.423 [-0.444, -0.402] | 0.423 [0.402, 0.444] | +0.056 [+0.051, +0.061] | -0.004 [-0.017, 0.009] |
| random, even | 0.292 [0.264, 0.319] | 0.268 [0.235, 0.300] | 0.702 [0.690, 0.712] | -0.436 [-0.471, -0.407] | 0.436 [0.407, 0.471] | +0.059 [+0.047, +0.070] | -0.002 [-0.009, 0.005] |
| isolation, by use trace, even | 0.598 [0.592, 0.605] | 0.590 [0.584, 0.595] | 0.598 [0.592, 0.605] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.082 [+0.070, +0.094] | 0.123 [0.116, 0.131] |
| isolation, by activation, even | 0.600 [0.592, 0.608] | 0.591 [0.580, 0.603] | 0.600 [0.592, 0.608] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.090 [+0.082, +0.097] | 0.129 [0.124, 0.134] |
| isolation, random, even | 0.571 [0.554, 0.591] | 0.561 [0.544, 0.579] | 0.571 [0.554, 0.591] | +0.000 [+0.000, +0.000] | 0.000 [0.000, 0.000] | +0.083 [+0.072, +0.095] | 0.151 [0.132, 0.171] |

**What it shows.** The exploration seeds, on which the predictions were based, show the same overall pattern as
the confirmation seeds (Table 3): isolation 0.50–0.60, freezing 0.26–0.36, plain SGD 0.271. Differences between rules
within one family are small, and at 3% their order differs between the two seed sets.

## Limits
One reduced ResNet-18, Split CIFAR-100, random initialisation, task-incremental with task identity at test. Protected
arms get 2 recovery epochs per task that plain SGD does not. Whether isolation's advantage survives without task identity
is open.

_Correction, 2026-12-29: an earlier version of this page said partial protection fails because protected channels
drift through their inputs. They cannot: their inputs from free channels are closed. The input-drift measurement
(A4) comes from the unprotected SGD stream. The explanation above replaces it; no number changed._
