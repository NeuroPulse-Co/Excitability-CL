<!-- Lab log for study `x7-what-to-protect` (named x7-forward-transfer until 2026-12-28). Newest entry first.
     Add an entry with `record.py log x7-what-to-protect`; the format is in standards/RECORDS.md. -->

# 2026-12-29 — Plain names and an interpretation under every table
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop · Commit: f88f355 · Runs: 20261228-2003-server-explore, 20261229-0232-server-confirm

## Run
- Readers could not follow "need", the pre-registration's word for the use trace. `x7_metrics.py` labels, FINDINGS,
  the x7 post, the verdict and the key-result labels now say "use trace" and "plain SGD"; internal arm codes
  (need_path, iso_need, sgd) in FINDINGS are replaced by their names. The pre-registered text in study.yaml is left
  as written, and FINDINGS notes that "need" there means the use trace.
- FINDINGS gains a key to the words used in the tables and a short "What it shows" under each table.
- Tables and chart data were regenerated in both run folders; only labels changed.

## Findings
- No number, prediction or verdict changed.

## Next
1. Owner commits and pushes; then the site is redeployed.

# 2026-12-29 — All results as tables, with the standard continual-learning metrics (post-hoc)
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop · Commit: 1cc8c6b · Runs: 20261228-2003-server-explore, 20261229-0232-server-confirm

## Run
- The supervisor asked for every metric, including those used in other papers. New script
  `experiments/x7_metrics.py` reads the raw run files (after unsealing) and writes `metrics_per_run.csv`,
  `metrics_summary.json` and `results_tables.md` into each run folder. Same bootstrap as `x7_analyse` (10,000
  resamples over seeds).
- Metrics: ACC, LA, BWT and F from the accuracy matrix after each task's whole step (training, protection, recovery),
  as in Lopez-Paz and Ranzato (2017), Chaudhry et al. (2018) and Riemer et al. (2019); FWT as new-task accuracy right
  after training minus a network trained on the task alone (Continual World's definition); plus the protection
  step's cost, closing cost, old-task accuracy at checkpoints, forward transfer by stream position, readouts R1–R3,
  savings, channels owned and run time; paired differences against sgd, against random, and isolation against
  partial protection.
- The first version used accuracy before protection for LA and BWT, and mixed closing with ordinary forgetting in an
  old-task closing column. Fixed before anything was recorded: LA and BWT now use the accuracy after each task's
  step, the protection step is reported on its own, and the old-task closing column was dropped.

## Findings
- Post-hoc and descriptive; no prediction or verdict changes. Tables 1–11 are in FINDINGS.md: first a scoreboard and
  head-to-head tables of the use trace against every competitor, then the full tables.
- Isolation: BWT and F exactly 0; one-time protection step 0.136 [0.127, 0.143] (even) and 0.201 [0.193, 0.209]
  (tight).
- Partial protection at even helps only late: old-task R1 near sgd's up to task 12 (0.268 against 0.245), then 0.333
  at task 16 with 96% of channels owned; FWT on tasks 12–16 falls from 0.106 (sgd) to 0.029.
- Forward transfer grows along the stream under sgd (+0.038, +0.081, +0.106) and under isolation; 91% of tasks are
  helped under sgd.
- Reference: a network trained on each task alone scores 0.664 [0.657, 0.671]; isolation by need reaches ACC 0.602.

## Next
1. Owner commits the script, outputs and FINDINGS tables.
2. Standard baselines (EWC, SI, HAT, PackNet) and a joint-training upper bound in the same setting, in the planned
   soft-protection follow-up.

# 2026-12-29 — Correction: why partial protection falls short
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop · Commit: e4ca8f4 · Runs: none

## Run
- No new runs. A re-read of `exccl/x7.py` (`Protector.select` and `Protector.pairs`) while planning a follow-up.
- Under partial protection, inputs from free channels into owned channels are set to 0 and held there, and owned
  channels' incoming weights are frozen (bit-identical, checked by `Protector.check`). Residual groups share an
  owner. So an owned channel's output on an old task's images cannot change after it is owned.

## Findings
- The closing entry's sentence "Partial protection fails because protected channels drift through their free inputs
  (A4)" is wrong. A4's input share (0.50, 0.74, 0.79, 0.81 by stage) is measured in the unprotected sgd stream and
  describes channels in general, not owned channels under protection.
- Corrected explanation (exploratory, as before): under partial protection the old task's head reads every channel,
  and about 94% of them (at the even budget) are free and keep changing; the owned core is fixed. Full isolation
  removes the old task's dependence on the free channels. Consistent with this, a head refit (R2) recovers as much from
  sgd as partial protection keeps.
- No number, prediction or verdict changes. Corrected in FINDINGS.md, study.yaml (verdict and the A4 label), both
  showcase posts, and outside this repo.

## Next
1. Owner commits the correction.

# 2026-12-29 — Confirmation scored (seeds 920–929); study closed
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop+server · Commit: 8f4f9f0 · Runs: 20261229-0232-server-confirm

## Run
- 250/250 runs finished at about 10:55 server time, with no failures. Harvested. The 180 Part A `.pt` arrays
  (71 MB) stay on the host and were copied to the laptop only for the analysis.
- Sealed with `seal --reuse-key`. The key's SHA-256 printed at the seal is
  cc8db87449ab2806b1fc46e42945dc760942ec292afcd9ab694bf06549d48ab4, the logged one, and the key file was
  byte-identical before and after the seal.
- Analysed blind (`analyse --blind --arrays`) → `runs/20261229-0232-server-confirm/summary.json`. P3's worst-iso
  minus best-partial difference is not in the standard summary. It is computed with the same `run_metrics` and
  `boot` (paired per seed, 10,000 resamples) and saved, with every scored number, in `predictions_scored.json`.
- Rule (from the predictions entry): a prediction holds only if its whole paired 95% CI is on the stated side.

## Findings
- **Scored predictions** (old-task R1 unless stated):

  | # | Prediction | Result [95% CI] | Holds? |
  |---|---|---|---|
  | P1 | even: G − C > 0 and B − C > 0 | need − random +0.065 [+0.050, +0.081]; need_path − random +0.060 [+0.049, +0.072] | **yes** |
  | P2 | tight: every partial letter − sgd has upper bound < +0.02 | highest upper bound +0.019 (A, untrained_need); all means −0.014 to +0.001 | **yes** (A narrowly) |
  | P3 | worst iso − best partial > 0.15 at each budget | tight: P − A +0.249 [+0.227, +0.269]; even: P − G +0.235 [+0.219, +0.251] | **yes** |
  | P4 | even: Q − P > 0 and R − P > 0 | iso_activation − iso_random +0.028 [+0.022, +0.034]; iso_need − iso_random +0.023 [+0.017, +0.029] | **yes** |
  | P5a | A2 Spearman(need, damage) within ±0.05 | +0.047 [+0.024, +0.067] | **no**: the upper bound is above 0.05 |
  | P5b | A3 probe validity > 0.6 | 0.721 [0.709, 0.733] | **yes** |

  - P3 also holds per seed in its strictest form: min over iso letters − max over partial letters, +0.222
    [+0.213, +0.232] (even) and +0.227 [+0.210, +0.243] (tight).
  - P5a fails as written. The need–damage correlation is still near zero (0.047), but on these seeds it is small
    and positive, with a CI that excludes 0 and passes +0.05. On exploration it was −0.007. The substantive
    conclusion stands: need does not predict the damage done by leaving a channel free (the pre-data prior was
    > 0.2). The prediction's band was set too narrow.
- **Exploratory only** (not predicted; reported because the analysis plan lists them):
  - Selection at even: need − untrained_need +0.062 [+0.042, +0.082]; need − activation (NISPA's ranking) +0.023
    [+0.004, +0.043], now separable; need_frag − need −0.013 [−0.032, +0.010] (fragility adds nothing); need_path −
    need −0.004 [−0.018, +0.010].
  - Under isolation: iso_need ≈ iso_activation at even (−0.005 [−0.012, +0.003]); at tight iso_need is best
    (R − Q +0.013 [+0.005, +0.023], R − P +0.027 [+0.013, +0.041]).
  - Readouts: R2 (ridge refit of the head) for partial arms at even is within −0.054 to −0.001 of sgd's 0.482, never
    above it; iso is +0.051 to +0.069 above. R3 (30-step relearn) is highest for sgd (0.554); every protected arm is
    0.07–0.15 lower.
  - Cost to new tasks: partial protection at even lowers new-task accuracy by 0.027–0.043 and forward transfer from
    0.075 to about 0.04; iso changes neither (−0.001 to +0.003, CIs include 0). At tight, partial arms change
    neither.
  - Part A replicates: A3 0.72; A4 input share 0.50 (stage 1), 0.74, 0.79, 0.81 (stages 2–4); A5 connectedness
    ≤ 0.014; A6 reuse and overlap do not predict forward transfer; A7 ranking settles early (0.77 at 10% of
    training, 0.97 at 50%).
  - **Correction to the exploration entry:** the shared-BN twin line there says "per-task BN is worth +0.105". The
    measure is twin − per-task-BN sgd, so it is the other way round: the shared-BN twin keeps *more* old-task R1
    than the per-task-BN stream, +0.083 [+0.070, +0.096] here (+0.105 on exploration). Likely reading: each old
    task's frozen BN row keeps stale statistics while the convolutions under it drift, whereas shared statistics
    follow the drift. That fits A4 (drift arrives through inputs) but is not tested here.
- **Answer to the study question.** Which channels are protected matters a little (need beats random by about 6.5
  points at the even budget and nothing helps at the tight budget). How they are protected matters far more: full
  isolation of any selection, random included, beats the best partial rule by about 23–25 points at the same
  budget and costs new tasks nothing. Partial protection fails because protected channels drift through their free
  inputs (A4), and what it saves is mostly readout alignment: a head refit recovers as much from unprotected sgd.
  Neither fragility nor connected paths improve on need.
- Limits: one reduced ResNet-18, Split CIFAR-100, random initialisation, task-incremental with task identity at
  test. Protected arms get 2 recovery epochs per task that sgd does not. A second setting is needed before a
  general claim.

## Next
1. Owner commits this entry, the confirmation run and the closure.
2. Write up x5 and x7 together ("isolation beats selection").

# 2026-12-29 — Unsealed after the predictions were pushed; confirmation started on seeds 920–929
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop+server · Commit: 8f4f9f0 · Runs: 20261229-0232-server-confirm (running)

## Run
- Unsealed after the predictions commit 8f4f9f0 was pushed. Key SHA-256 printed at unseal:
  cc8db87449ab2806b1fc46e42945dc760942ec292afcd9ab694bf06549d48ab4 (matches the logged one).
- Mapping: A = untrained_need, B = need_path, C = random, D = magnitude, E = frag, F = need_frag, G = need,
  H = activation; P = iso_random, Q = iso_activation, R = iso_need.
- Confirmation launched at 02:32 on the server at 8f4f9f0: the exploration grid on seeds 920–929 (250 runs, 3 in
  parallel; launch script ~/np_outputs/launch/x7_confirm.sh, a copy of x7_explore.sh with only the seeds changed).
  Exploration took about 6 h 20 min for 125 runs, so about 12–13 h are expected.

## Findings
- What the predictions mean, with names (exploration only; nothing is confirmed yet):
  - P1: need (G) and need_path (B) beat random (C) at the even budget: +0.069 and +0.056 on exploration.
  - P2: at the tight budget no rule helps.
  - P3: full isolation of any selection beats every partial rule by a wide margin.
  - P4: iso_activation (Q) and iso_need (R) beat iso_random (P).
- Not predicted, so exploratory only whatever confirmation shows:
  - Ranking at even: need 0.338 > need_path 0.325 > activation 0.316 > need_frag 0.307 > frag 0.298 > magnitude
    0.291 > untrained_need 0.281 > random 0.268.
  - Adding fragility to need did not help: need_frag − need was −0.030 [−0.072, +0.024].
  - The trained need score beats the untrained one by +0.057 [+0.035, +0.079] (G − A), so training adds signal
    beyond architecture position.
  - need versus activation (NISPA's ranking): +0.021 [−0.003, +0.045], not separable on 5 seeds.

## Next
1. When confirmation finishes: harvest, seal with `--reuse-key` (fingerprint must match), analyse and score P1–P5.
2. Close x7 with the scored predictions and the Part A explanation.

# 2026-12-29 — Predictions logged before unsealing (letter-coded)
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop · Commit: 4628eef · Runs: none

## Run
- Predictions written from the blind exploration results only (seeds 910–914), at commit 4628eef. The key
  (SHA-256 cc8db87449ab2806b1fc46e42945dc760942ec292afcd9ab694bf06549d48ab4) has not been opened, and the
  harvested run files, whose names show the arms, have not been viewed.
- How they are tested:
  - Confirmation runs the same grid on untouched seeds 920–929, at the same commit settings (5 epochs, lr 0.01).
  - The confirmation runs are sealed with the exploration key (`seal --reuse-key`, added at this step with a test),
    so every letter names the same arm in both sets. The key's SHA-256 is printed again at that seal and must
    match.
  - The test is the paired 95% bootstrap CI over the 10 seeds. A prediction holds only if its whole CI is on the
    stated side of the threshold.
  - Measure: old-task R1 at the end of the stream unless stated otherwise.

## Findings
- **P1:** at the even budget, G beats C and B beats C (both differences > 0).
- **P2:** at the tight budget, no partial letter beats sgd by more than 0.02 (every upper CI bound of letter − sgd
  is below +0.02).
- **P3:** full isolation beats partial protection: at each budget, the worst full-isolation letter beats the best
  partial letter by more than 0.15.
- **P4:** under full isolation, Q and R each beat P, at the even budget.
- **P5:** Part A replicates on sgd:
  - P5a: the A2 Spearman of damage with need stays within ±0.05;
  - P5b: the A3 probe validity (Pearson of probed with actual drift) stays above 0.6.
- No guesses about which letter is which arm are made. Every pattern not listed here is reported as exploratory
  only, whatever the confirmation seeds show.

## Next
1. Unseal and record the letter-to-arm mapping.
2. Launch confirmation on seeds 920–929.

# 2026-12-29 — Exploration finished (125/125); sealed and analysed blind
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop+server · Commit: 82e1ad1 (runs) · Runs: 20261228-2003-server-explore

## Run
- All 125 exploration runs finished by 02:23 with no failures. Harvested; the Part A `.pt` arrays (over 2 MB) stay
  on the server and were copied to a local scratch folder outside the repo for analysis.
- Sealed with `x7_analyse.py seal`; the key is stored outside the blind folder.
  - **Key SHA-256: cc8db87449ab2806b1fc46e42945dc760942ec292afcd9ab694bf06549d48ab4**
- `x7_analyse.py analyse` ran on the blind folder only. The key has not been opened.

## Findings
- Letter-coded only; arm identities are unknown until the predictions are logged. Old-task R1 at the end, minus
  sgd (sgd 0.238), mean over 5 seeds with bootstrap CI:
  - **Tight budget (partial):** no letter clearly beats sgd (all within +0.014; best D +0.014 [+0.003, +0.025]).
  - **Even budget (partial):** every letter beats sgd, from C +0.030 [−0.001, +0.057] to G +0.099 [+0.075, +0.119]
    and B +0.087 [+0.076, +0.096]. Spread between letters is real: B−C +0.056 [+0.025, +0.091], G−C +0.069
    [+0.040, +0.115], A−H −0.036 [−0.040, −0.032].
  - The best partial letters also have the highest closing cost (B 0.183, G 0.192 versus 0.137–0.163).
  - **Full isolation:** far stronger than partial protection at the same budget (even: 0.56–0.59 versus
    0.27–0.34). P is below Q and R by about 0.03 (even) and 0.01–0.02 (tight).
  - Forward transfer: partial protection at even budget lowers it (about 0.05–0.06 versus sgd 0.089); full
    isolation does not (0.08–0.09).
- Part A (sgd, not blinded):
  - A2: damage on restoring a channel is not predicted by need (Spearman −0.007 [−0.037, +0.024]). Fragility and
    need × fragility have a small *negative* rank correlation with damage (−0.08).
  - A3: the 10% probe predicts real drift well (Pearson 0.72).
  - A4: most of the leak comes through inputs, not own weights: input share 0.50 at stage 1, 0.73–0.79 deeper.
  - A5: chosen channels are barely more connected than random (+0.006 to +0.013), untrained about 0.
  - A6: reuse and overlap do not predict forward transfer (CIs include 0); savings R2g/R3g about 0.
  - A7: the need ranking settles early (rank correlation 0.78 at 10% of training, 0.98 at 50%).
  - Shared-BN twin: per-task BN is worth +0.105 [+0.074, +0.137] old-task R1.

## Next
1. Write specific, letter-coded predictions with the owner and log them here with the commit hash.
2. Unseal, then launch confirmation on seeds 920–929 for the patterns that were predicted.

# 2026-12-28 — Blind analysis written and tested; exploration started on seeds 910–914
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop+server · Commit: 82e1ad1 (runs) · Runs: 20261228-2003-server-explore (running)

## Run
- Exploration launched at 20:03 on the server, at commit 82e1ad1, with 5 epochs and lr 0.01.
  - 125 runs: per seed, scratch, sgd with Part A, the shared-BN twin, 8 selection arms × 2 budgets and 3
    full-isolation arms × 2 budgets.
  - 3 runs in parallel; about 4 h expected.
- experiments/x7_analyse.py:
  - **seal:** copies the runs into a blind folder. Every arm except sgd becomes a letter (partial A–H, full
    isolation P–R; the family stays visible because full isolation cannot forget). Arm names and run times are
    removed, since probes make some arms slower. The key is written outside the blind folder, and its SHA-256 is
    printed for this log.
  - **analyse:** reads only the blind folder and the Part A arrays. It refuses to run if a key file is inside.
    Outputs:
    - Part B per letter and budget: old-task R1, R2 and R3, drop, new-task accuracy, forward transfer against
      scratch, closing cost and savings, each with bootstrap CIs over seeds, against sgd, and for every pair of
      letters;
    - the BN twin;
    - Part A: A2 Spearman of damage with need, fragility, need × fragility, untrained need, and fragility given
      need; A3 probe validity; A4 input share per stage; A5 connectedness minus random, trained and untrained; A6
      reuse and overlap against forward transfer; A7 rank settling.
  - **unseal:** maps letters back. It is run only after the predictions are logged.
- tests/test_x7_analyse.py: 5 tests pass. They cover:
  - blind files hold no arm names or run times;
  - a key inside the blind folder is refused, both when sealing and when analysing;
  - no function on the analysis path refers to the key (checked on the syntax tree);
  - the planted best arm is found by letter and mapped back correctly;
  - the statistics helpers.
- Smoke test on the stage 0 data (calibration seeds): all 24 Part A measures compute. No values were printed or
  viewed.
- study.yaml code list updated.

## Findings
- None yet. The analysis is fixed and committed before any exploration result exists.

## Next
1. When exploration finishes: harvest, copy the Part A arrays, seal (log the key hash here), analyse blind.
2. The owner and Claude write predictions from the blind results, then log them with the commit hash.
3. Unseal; run confirmation on seeds 920–929.

# 2026-12-28 — Stage 0 passed: every control holds on the GPU, A2 is measurable, and the full study fits in about 12 hours
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: server · Commit: 2ad9374 · Runs: 20261228-1925-server-stage0b

## Run
- 20261228-1925-server-stage0b, on seeds 900–902 at 5 epochs and lr 0.01, 3 runs in parallel, 24.7 min in all:
  - scratch;
  - sgd with Part A;
  - the shared-BN twin;
  - need at the tight budget;
  - full isolation (need, tight).
- Checked with design/x7_stage0.py controls over the three stage 0 runs. The Part A per-channel arrays (.pt,
  1.3 MB each) stay on the server under the run's outputs_dir. The check read copies of them.
- Status set to running; stage0 passed, naming the three runs.

## Findings
- Every stage 0 check passes:
  - **Scratch identity:** the weight hash after task 1 is identical to scratch on all 3 seeds, on the GPU.
  - **Measurements leave training untouched:** sgd with Part A (probe, untrained copies, restorations, leak
    split) ends with weights bit-identical to plain sgd on all 3 seeds.
  - **Leak split adds up:** worst relative error 2.9e-8 (limit 1e-4).
  - **Full isolation does not forget:** maximum logit drift 0.
  - **Equal budget:** identical counts on every seed. Final owned channels per residual group at the tight budget:
    16 in each 20- and 40-channel group, 32 in each 80-channel group, 80 in each 160-channel group. At the tight
    budget the 1-channel minimum means stage 1 ends 80% owned. The bound already notes this granularity.
  - **Frozen stays frozen:** asserted inside every run, and every run finished.
  - **A2 is measurable.** The damage from leaving one channel free (task 1, after the next task) has a
    seed-to-seed SD below its spread across channels in every stage:

    | Stage | Mean damage (nats) | Seed-to-seed SD | SD across channels |
    |---|---|---|---|
    | 1 | +0.022 | 0.019 | 0.099 |
    | 2 | −0.002 | 0.015 | 0.039 |
    | 3 | +0.008 | 0.007 | 0.026 |
    | 4 | +0.0002 | 0.0005 | 0.008 |

    The effects are small, and stage 4 single channels barely matter.
  - **Timing:** seconds per run with 3 in parallel are scratch 136, sgd with Part A 413, twin 243, selection arm
    370, full isolation 299. That projects to 12.3 h for 15 seeds (5 exploration and 10 confirmation), well within
    30 h.
  - **Precision:** the pilot's paired SD of 0.0147 needs 9 seeds for a ±1-point CI, so confirmation uses the default
    10 seeds.
- Nothing about the selection arms was compared. Calibration seeds are for stage 0 only, and no arm-against-arm
  number is read here.

## Next
1. Write the blind-label analysis (sealed letter coding, and a test that the analysis never reads the label file),
   before exploration.
2. Exploration: all arms at both budgets, sgd with Part A, the twin and scratch, on seeds 910–914 (about 4 h).

# 2026-12-28 — Stage 0 part 1 passed: calibration chose 5 epochs at lr 0.01, and random protection beats sgd by 7.4 points
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: server · Commit: 2ad9374 · Runs: 20261228-1418-server-stage0a, 20261228-1536-server-stage0a-rerun

## Run
- 20261228-1418-server-stage0a:
  - Blind calibration on the scratch learner, seeds 900–902, nine configurations each (about 26 min).
  - Then the pilot: sgd and random at the even budget, 3 seeds, all 6 runs in parallel.
  - Two pilot runs (sgd s900, random s902) hit CUDA out of memory, since 6 runs at about 1.4 GB each do not fit in
    8 GB.
- 20261228-1536-server-stage0a-rerun: the same two runs with the same code, settings and seeds, 2 in parallel.
- The pilot check was computed over the 3 paired seeds from both run folders.
- Run time: about 7 minutes per run with 6 in parallel, about 4 with 2.

## Findings
- Calibration: mean scratch accuracy (5-way, 3 seeds).

  | Epochs | lr 0.01 | lr 0.03 | lr 0.1 |
  |---|---|---|---|
  | 2 | 0.545 | 0.519 | 0.474 |
  | 5 | **0.666** | 0.635 | 0.573 |
  | 10 | 0.717 | 0.694 | 0.642 |

  The rule picks the smallest number of epochs that reaches 0.55, then its best learning rate: 5 epochs at 0.01.
  The room check (0.55–0.85) passes.
- Pilot: old-task R1 at the end of the stream, mean over 15 old tasks.

  | Seed | sgd | random, even budget | difference |
  |---|---|---|---|
  | 900 | 0.205 | 0.290 | +0.086 |
  | 901 | 0.240 | 0.298 | +0.058 |
  | 902 | 0.246 | 0.326 | +0.080 |

  - Mean difference +0.074. sgd's seed-to-seed SD is 0.022.
  - sgd's mean drop from just-learned accuracy is 0.493.
  - "Something to protect" passes (drop ≥ 0.10). "Protection moves the metric" passes (|difference| > SD).
- Forgetting under sgd is severe: old tasks end near chance (0.20). Random protection of 6% per task lifts them by
  about 7 points. The room for a selection rule to beat random is the space between about 0.30 and the just-learned
  level of about 0.70.
- Precision, first look: the paired differences have an SD of 0.015. A ±1-point CI on an arm-against-arm difference
  of similar spread needs about 9 seeds, so the default of 10 confirmation seeds looks sufficient. To be checked on
  the selection arms.

## Next
1. Stage 0 part 2, on seeds 900–902:
   - scratch;
   - sgd with Part A;
   - the shared-BN twin;
   - one selection arm (need, tight budget) and one full-isolation arm.

   It covers the remaining controls on the GPU (scratch identity, measurements leave training bit-identical, leak
   split, frozen weights, equal budget, full isolation), A2 measurability, timing and precision.

# 2026-12-28 — x7 approved; baselines read in full, design corrected, code written and all 21 CPU tests pass
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop · Commit: none · Runs: none

## Run
- The owner approved the design ("okay, lets go").
- Read in full: NISPA (ICML 2022), CLNP (2019), Suresh et al. 2026 (arXiv 2608.00630). Corrections made to
  study.yaml before any data:
  - Both baselines let an old task read only its protected units (full isolation). The partial setting with a
    shared readout is this study's own. Full-isolation arms now include activation (iso_need, iso_activation,
    iso_random).
  - The order is select, close inputs, 2-epoch recovery (equal for every arm), then freeze. Old-task accuracy right
    after closing is logged, since rules that pick low-activation channels pay a larger closing cost.
  - The activation arm is "NISPA's ranking at a matched budget", not NISPA. NISPA uses a cumulative-activation
    threshold, rewiring, re-initialisation and 10% density. The fixed per-group budget is stated as a restriction.
  - Suresh's look-ahead probe is long (up to 50 epochs), soft, on text, and measures new-task importance. Our
    fragility probe is our own construction, and the note no longer cites it to them.
  - The cheap pilot (sgd against random at the even budget) is now the first stage 0 check after calibration.
  - The savings protocol is spelled out, and the arm-against-sgd caveat (2 extra recovery epochs) added.
- Code:
  - exccl/x7.py: Protector (partial protection with closed inputs), BudgetIso (x5b's full isolation with a fixed
    budget), the eight selection scores, probe, readouts R1/R2/R3 and generic R2g/R3g, Part A measurements
    (A2 restoration, A4 leak split, A5 connectedness with untrained and random nulls, A7 snapshots), scratch runs.
  - experiments/x7_stream.py: driver (calib, scratch, run).
  - tests/test_x7.py: 21 CPU tests in 527 s, all passing. They cover:
    - scratch identity (bit-identical weights);
    - Part A and the probe leaving training bit-identical;
    - the leak split adding up;
    - protection off reproducing sgd;
    - equal budget across arms;
    - owned channels' maps for the old task staying bit-identical while free channels drift;
    - full isolation not forgetting;
    - the probe never reading validation data;
    - the driver.
  - design/x7_stage0.py: the calibration rule and the pilot check, smoke-tested on synthetic data.
- Not yet written: the blind-label analysis (needed before exploration, not for stage 0).

## Findings
- None yet (no data).

## Next
1. The owner commits and pushes. Suggested message: "x7: what-to-protect study, code and CPU tests".
2. On the server: blind calibration on seeds 900–902, then the pilot, then the rest of stage 0.

# 2026-12-28 — x7 rewritten from the beginning: what to protect (need, fragility, recoverability) over a 16-task stream
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop · Commit: none · Runs: none

## Run
- No runs. Third draft of study.yaml, rewritten from the beginning at the owner's request, before any data. The
  folder and id were renamed from x7-forward-transfer (never committed, no runs).
- The online use-trace gate design (second draft) is dropped. It would most likely behave like NPC and UPGD, which
  are already published, and it answers none of the supervisor's points directly.
- New question: which criterion picks the channels worth protecting? Need (use trace), need × fragility (a short
  probe of the next task), connected paths of needed channels, or simpler rules (activation as in NISPA, magnitude,
  random, need in an untrained network). And how much do head refit and short relearning change the answer?
- Setting: task-incremental, 16-task Split CIFAR-100 stream plus 4 never-seen tasks, reduced ResNet-18, per-task
  heads and BN rows. Reuses x5 stage B's ownership code (exccl/x5b.py), x6's split and relearning protocol, and
  eAFC's between-layer contribution maps.
- Part A measures the unprotected stream:
  - need;
  - damage actually done (per-channel restoration);
  - probe fragility and its validity;
  - the leak split (own weights against inputs, plus batch norm);
  - connectedness against random sets and an untrained network;
  - reuse against forward transfer;
  - when needs settle;
  - recoverability (head refit, relearning, savings against never-seen tasks).
- Part B protects at two equal budgets (0.03 and 0.06 of channels per task), with inputs closed and a shared
  readout, so that the choice decides what survives. Eight selection arms; references: SGD and full isolation.
- The analysis, the explore-then-confirm rule, the controls, the stage 0 checks and twelve non-deciding predictions
  are all fixed in study.yaml.

## Findings
- The study maps onto the supervisor's three points:
  - fragility is what shows after the next task trains;
  - recoverability answers "retraining may learn from the beginning";
  - reuse is measured against forward transfer.
- Novelty (research_notes/novelty-aware-path-protection.md): the closest work is NISPA and CLNP. Fragility-based
  selection is partly new (closest: Suresh et al. 2026). Selection by recoverability looks like the clearest gap.
  The leak and connectedness measurements and the untrained-network control were not found in continual learning.
- Excluded on purpose: the "aware controller" (shrink, reinforce, release decided online). It only makes sense if
  fragility or recoverability turns out to matter here.

## Next
1. The owner approves or edits the design.
2. Read the full texts of NISPA, CLNP and Suresh et al. 2026 before the design is locked.
3. Write exccl/x7.py, experiments/x7_stream.py and tests/test_x7.py, with CPU tests for every control.
4. Stage 0 on seeds 900–902.

# 2026-12-28 — Novelty search: aware path protection (possible reshape of x7)
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop · Commit: none · Runs: none

## Run
- No runs. Literature search only, at the owner's request, before deciding whether x7 is reshaped.
- Idea searched: over a 20-task stream, protect connected paths (use-trace unit need plus eAFC's exact cross-layer
  contribution edges). An "aware" policy watches need, connectedness, reuse, drift and free capacity, and decides
  to shrink, reinforce, close, release or grow.
- Two web searches: adaptive protection policies; path selection and reuse.
- Full note: knowledge-base/research_notes/novelty-aware-path-protection.md.

## Findings
- Closest paper: NISPA (ICML 2022). Same benchmark (task-incremental CIFAR-100, 20 tasks). It already protects
  "stable paths" and cuts plastic-to-stable inputs to stop the leak. CLNP (2019) already does the minimal
  sufficient subnetwork and the static input cut.
- Prior art: path protection as a framing, the leak fix, shrink, grow, attribution-flow unit selection, random-mask
  controls.
- Possibly new:
  - measuring the leak per protected unit (free versus protected sources);
  - testing whether important units are connected;
  - Taylor plus weight x activation path tracing in CNN continual learning;
  - an untrained-network path control;
  - overlap of traced paths versus forward transfer;
  - protection scaled by measured reuse;
  - release under capacity pressure;
  - closing only the inputs that leak, triggered by drift.
- Negative precedents for selection: Frankle et al. 2021, and a 2026 preprint where density-matched random masks
  beat attribution masks.
- Under per-task masks the leak is zero by construction. It only exists in a shared forward pass.

- Second search, the same day, on three of our own ideas:
  - **Need x fragility:** partly new. The closest paper (Suresh et al. 2026) probes the new task but measures new-task
    importance, not old-task loss.
  - **Protect for fast relearning:** possibly new, the clearest gap. No paper found that selects what to protect by
    relearning cost. OSAKA targets fast remembering, but by meta-learning.
  - **Use trace as a reuse detector:** partly new and thin; mostly framing over accumulated-importance methods.
  - Details are in the same note, under "Our own extra ideas".

## Next
1. The owner decides whether x7 stays as drafted or is reshaped toward path measurement and protection with NISPA
   and CLNP as baselines.
2. Verify the 2025-2026 preprints by hand before citing any.

# 2026-12-28 — x7 drafted: use-trace gate, online CNN stream, measurement study of transfer (explore, then confirm)
Study: x7-what-to-protect · Author: Dewmina Wijekoon · Host: laptop · Commit: none · Runs: none

## Run
- No runs. Draft of study.yaml for the owner's approval.
- Second draft, the same day, before any data. The owner asked for no primary measure, everything needed to see
  whether knowledge transfers along the way, and an unbiased design. Changes:
  - The pass/fail checks are dropped. In their place: nine measurements (M1–M9) fixed in advance, including
    readiness for the next group and for never-seen groups, measured before training on them.
  - All arm-vs-arm comparisons are listed in advance, and all results are reported.
  - Explore, then confirm: blind exploration on seeds 910–914 with letter-coded arms. Patterns are written as
    specific predictions and logged before the labels are unsealed. Confirmation on untouched seeds 920–929; only
    patterns that hold there count as findings.
  - Tuning is equal for every arm, with an objective fixed now, on calibration seeds only.
  - Two head-only readouts added to M5, at the owner's request (the proposal's recovery step), before any data:
    - a closed-form ridge head refitted on 5 key-pool images per class;
    - a streaming LDA head with no stored images.
    Both only read the network; the existing controls would catch any interference with training.

## Findings
- Why this study:
  - The supervisor asked for the use trace on CNNs. x5 tested only hard freezing of chosen channels, because the
    soft gate sat in stage B, which the A2 stopping rule cut.
  - The supervisor also suggested that the value of what a network keeps may only show when later tasks train on
    it. That is why forward transfer is the primary measure.
  - The owner set this as the last exploratory study of the use-trace line; after it, the work converges on a
    write-up.
- Design choices made before any data:
  - Online and task-free, single head: the gate needs no task boundaries, the setting where it has a built-in
    advantage over boundary-based methods.
  - The scratch reference shares the stream's initialisation, data order and SGD settings, so for SGD the first
    group's forward transfer is exactly 0. This is a known-answer check of the pipeline.
  - Two shuffled controls. x5's control re-permutes the gate every step, so over time each channel gets about the
    layer's average gate. That tests "how much", not "which". x7 adds a fixed permutation, which tests "which
    channels".
  - Experience replay is a reference only, since it is outside the supervisor's stated scope (regularisation and
    architecture methods).
- Code to reuse:
  - exccl/x5.py: GatedReLU, search spaces, augmentation;
  - exccl/layers.py: NPCReLU, ExcController;
  - UPGD;
  - exccl/x6.py: split and key pool.
  - New: exccl/x7.py and experiments/x7_online.py.

## Next
1. Read in full before the criteria are locked: NPC (paper itself, beyond the card), TFCL (Aljundi et al. 2019),
   SDMLP (ICLR 2023), "Rapid Adaptation in Online Continual Learning: Are We Evaluating It Right?" (ICCV 2023).
2. The owner approves or edits the criteria, the arms and the measurements.
3. Write the code with CPU tests (no task leak, gate off = SGD, scratch identity, shuffle preserves values).
4. Stage 0 on seeds 900–902.
