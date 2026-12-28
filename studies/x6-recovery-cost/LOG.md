<!-- Lab log for study `x6-recovery-cost`. Newest entry first.
     Add an entry with `record.py log x6-recovery-cost`; the format is in standards/RECORDS.md. -->

# 2026-12-18 — x6 closed: abandoned at stage 0
Study: x6-recovery-cost · Author: Dewmina Wijekoon · Host: laptop · Commit: none · Runs: none

## Run
- No runs. Status set to `abandoned`. The standard allows a closed-* status only after stage 0 passes or is waived,
  and here it failed.
- Wrote the verdict and FINDINGS.md. `record.py check` reports 0 errors.

## Findings
- The owner chose to close instead of amending the keys. The anchored-key fix is known work (task vectors, delta
  compression) with a predictable result.
- The exploratory findings stand as recorded in FINDINGS.md and are labelled as pilot evidence, not a verdict.

## Next
- Cross-study synthesis: what x1–x6, e1/e1b, R0/S2 and the ASF-S reproduction say about where memory lives and what
  selective methods can do. It goes in knowledge-base for the owner's review before anything reaches the supervisors.

# 2026-12-18 — Stage 0 failed (wrong-key control); stored parameter keys recover nothing, examples win at 50 KB
Study: x6-recovery-cost · Author: Dewmina Wijekoon · Host: server · Commit: a1eb4f8 · Runs: 20261218-2055-server-stage0

## Run
- One recorded run (163 min, RTX 2080):
  - calibration on seeds 700–702;
  - 6 streams (3 seeds × weight decay 0 / 5e-4, 3 in parallel, about 80 min each);
  - the `stage0` analysis.
- Launch script outside the repo: `~/np_outputs/launch/x6_stage0.sh` on the server.
- Calibration chose the first config in the search order: width 20, 150 steps, lr 0.01. First-visit accuracy was
  0.64 for the worst condition and 0.76 on average. lr 0.03 also passed, with a lower mean (0.73).
- Summary tables below come from `design/x6_summary.py` over the run's JSON files. These are calibration seeds, so
  every number here is exploratory and not a verdict.

## Findings
- **Stage-0 checks:**
  - wrong-key control: **failed**;
  - forgetting: passed (0.57 of gap 5–10 pairs lost ≥ 0.2; 0.48 with weight decay 0 alone);
  - random delta: passed;
  - planted memory: passed (R = 1.00);
  - byte audit: passed;
  - timing: passed (8.9 h projected for the 20 confirmation runs);
  - power: 10 seeds per arm suffice (sd of the leader-vs-second difference 0.04).
- **Why the wrong-key control failed:** it was meant to catch a leak (a wrong key helping). Instead wrong keys hurt
  (R −0.02 to −0.85), and the right keys hurt or do nothing too. The additive key stores the visit's change, which
  the network already contains. Adding it again cannot undo what later visits changed. R is about 0 even at gaps 1–3,
  so this is a key design flaw from the start, not staleness and not a code bug.
- **Mean R by gap since the last visit** (scored pairs: 403 with weight decay 0, 509 with 5e-4).
  Each cell is weight decay 0 / 5e-4.

  | key | bytes | gap 1–3 | 4–9 | 10–19 | 20+ |
  |---|---|---|---|---|---|
  | replace full body | 1.09 MB | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
  | replace stage 4 | 1.09 MB tier | 0.31 / 0.27 | 0.31 / 0.29 | 0.32 / 0.27 | 0.25 / 0.11 |
  | replace all BN | 6 KB | −0.51 / −0.83 | −0.77 / −0.78 | −0.74 / −0.85 | −0.79 / −0.80 |
  | additive low-rank r8 stage 4 | 50 KB | 0.06 / −0.08 | 0.02 / −0.02 | 0.02 / −0.01 | −0.03 / −0.01 |
  | additive sparse | 50 KB | −0.05 / −0.08 | −0.04 / −0.04 | −0.04 / −0.06 | −0.03 / −0.06 |
  | replay, 16 images | 50 KB | 0.38 / 0.37 | 0.33 / 0.33 | 0.30 / 0.33 | 0.31 / 0.29 |
  | relearn, 3 per class | about 46 KB | 0.44 / 0.39 | 0.38 / 0.39 | 0.41 / 0.38 | 0.44 / 0.42 |
  | relearn, 5 per class | about 77 KB | 0.53 / 0.50 | 0.48 / 0.48 | 0.51 / 0.48 | 0.54 / 0.52 |
  | relearn, 20 per class | about 300 KB | 0.71 / 0.70 | 0.66 / 0.66 | 0.67 / 0.66 | 0.68 / 0.68 |
  | additive low-rank r4 body + 10 repair steps | 50 KB | 0.40 / 0.32 | 0.40 / 0.37 | 0.40 / 0.37 | 0.38 / 0.36 |

- **What the table shows:**
  - At about 50 KB, only methods that take gradient steps on stored examples recover anything (R 0.3–0.44).
  - A stored key adds nothing to repair steps: repair 0.40 vs relearn n=3 0.41.
  - BN keys hurt: stored statistics do not fit the current convolution weights.
  - Nothing goes stale with gap, except the stage-4 replace key with weight decay at gaps 20+ (0.27 to 0.11).
- **Hidden memory, from the never-seen control:** after relearning with 5 per class and 30 steps, seen conditions
  reach 0.69 and never-seen conditions 0.50 (0.48 with weight decay). The gap is about 0.2, it is stable over gaps,
  and it does not decay. how-networks-forget saw their relearning advantage fall from 0.68 to 0.32 over lags 1–5;
  the difference in setting is not yet explained.
  - Caveat: the never-seen conditions are other classes (4 held out, rotating by seed), and the seen value
    averages scored pairs only.
- **Planned but not implemented:** per-key FLOPs and wall-clock (study.yaml measurement list). It can be computed
  from step counts, and device latency needs a separate benchmark.
- **Novelty of the obvious fix:** a fixed anchor plus a compressed snapshot is known work (task vectors, BitDelta,
  DeltaZip), and its result is predictable: between relearning at 50 KB and the full body at 1.09 MB.

## Next
1. The owner decides: close x6 at stage 0 (design failure plus exploratory findings) or amend the keys and rerun.
   Recommendation: close.
2. If closed, write a cross-study synthesis of x2–x6 (local vs distributed memory) as the first evidence-backed
   piece for the supervisors.

# 2026-12-18 — x6 approved; code and CPU tests written; clarifications fixed before any data
Study: x6-recovery-cost · Author: Dewmina Wijekoon · Host: laptop · Commit: none · Runs: none

## Run
- The owner approved the criteria, the outcome classes and the design block.
- Code: `exccl/x6.py` covers data split, schedule, keys, int8 serialisation, byte audit, apply and recovery.
  `experiments/x6_stream.py` provides `calibrate`, `run`, `stage0` and `smoke`.
- `tests/test_x6.py`: 10 tests pass on CPU (112 s). They cover:
  - split sizes;
  - the schedule (held-out conditions never shown, no immediate repeats);
  - the byte tiers, with low-rank stage-4 values equal to 23,680 as in BOUND.md;
  - low-rank exactness, sparse bytes, and restoring the body;
  - norm-matched random keys;
  - the R arithmetic;
  - a synthetic smoke stream with planted memory equal to acc_end, plus the stage-0 analysis.

## Findings
These clarifications were made in code before any data, so none is a post-hoc choice:
1. Per class: 350 train / 50 key pool / 100 val (the study said 400 train). The key pool gives replay and relearning
   images never used in training.
2. Tiers are in KiB: 4 / 12 / 50 / 180 / 1100. The smallest is 4 KiB, not 3 KB, so the int8 stage-4 BN key fits.
   Each key is assigned to the smallest tier it fits. The sparse key fills its budget (≈ 0.93% at 50 KiB).
3. Replace keys are stored int8. The planted-memory control loads the fp32 snapshot, so it must equal acc_end.
4. Repairs run on every additive key ≤ 50 KiB, so no "best key" is chosen after seeing data.
5. Interference is measured on 4 random other seen conditions, for every restore key plus replay_b50_k30 and
   relearn_n5_k30.
6. Calibration uses weight decay 0 and the first 16 segments only, with fixed search order (width 20 before 32,
   steps ascending). Selection rule: first config whose worst condition reaches seed-mean first-visit accuracy ≥ 0.5.
7. Checkpoints every 5 segments, starting at segment 20.

## Next
1. The owner commits and pushes. The server pulls.
2. Stage 0 on the server: calibrate (seeds 700–702), then 6 runs (3 seeds × wd 0 / 5e-4), then `stage0`.

# 2026-12-18 — x6 re-centred on the recovery cost curve; byte bound written; second draft awaits approval
Study: x6-recovery-cost · Author: Dewmina Wijekoon · Host: laptop · Commit: none · Runs: none

## Run
- No runs. The folder was renamed from `x6-recurrence-savings` (no runs, unpublished).
- Byte counts from `exccl/resnet.py`, via `design/count_bytes.py`, agree exactly with a hand calculation.

## Findings
- Why re-centred: the owner asked whether the savings question adds real value. A memory-matched recovery cost curve
  answers a decision that edge practitioners face. The savings measurement survives inside it, as the relearn keys.
- Novelty (`knowledge-base/research_notes/cost-curve-novelty.md`):
  - the byte-matched curve under recurrence is open;
  - staleness of stored deltas on a backbone that keeps learning is open;
  - which layers carry the memory is partly known (Chaudhury: 92/71/50% by stitch stage);
  - NSR uses a frozen backbone, so it is no threat.
- Byte bound (`design/BOUND.md`), width-20 body 1,093,140 parameters:
  - stage-4 BN 3.2 KB; all BN 6 KB; rank-4 Δ of stage 4 24 KB; 1% sparse Δ 55 KB; full body 1.09 MB (int8);
  - raw image 3,072 B; latent stage-3 sample 5 KB (more than a raw image, so dropped on CIFAR).
  - **The decisive budget is 50 KB:** a compressed Δ, ≈ 3-shot replay and 3-shot relearning compete there.
- Replace keys stay valid but interfere; additive keys may go stale. Both are measured.

## Next
1. The owner approves or edits C1, C2, the outcome classes A–E and the design block.
2. Write `exccl/x6.py` (keys, serialisation, byte audit, R and interference) and `experiments/x6_stream.py`
   (resumable stream), with CPU tests.
3. Stage 0 on seeds 700–702.

# 2026-12-18 — x6 opened as a draft under the new design gates; criteria await approval, stage 0 comes first
Study: x6-recovery-cost · Author: Dewmina Wijekoon · Host: laptop · Commit: none · Runs: none

## Run
- No runs. Study scaffolded with `record.py new`.
- `study.yaml` filled as a draft: question, hypothesis with priors, success criterion C1 and C2, and the design
  block.
- This is the first study under record standard v1.2: design gates §3a, recomputed numbers §3b.

## Findings
- Why this question: the retrieval line was re-centred after the full audit of how-networks-forget
  (knowledge-base/research_notes/hnf-repo-audit.md).
  - They already have the never-seen control and the probe-overstatement result, and the label-budget sweep is their
    stated next step.
  - In the CNN, the damage is in the body: restoring the body recovers 0.97–1.00, while BN recalibration gives about
    0.
  - Memory survives mainly as savings: a low-rate fine-tune kept 0.68 to 0.32 over lags 1 to 5.
- What is open: savings measured against the never-seen control, in a recurring stream, as a function of time since
  last seen, with weight decay as a factor.
- The design block holds:
  - the bound (binomial SE 2.2 points; S needs a starting advantage ≥ 0.15; ceiling rule);
  - the power rule (CI half-width ≤ 0.08 from the pilot's spread; shrink the setup rather than trim the check);
  - the inference limits;
  - four known-answer controls: sham, planted memory, planted erasure, matched random erasure;
  - disjoint calibration and confirmation seeds;
  - five stage-0 checks.

## Next
1. The owner approves or edits the success criterion and the design block.
2. Write `exccl/x6.py` and `experiments/x6_stream.py`, with CPU tests:
   - the S and advantage arithmetic;
   - the controls on a toy model;
   - a resumable stream.
3. Stage-0 pilot on calibration seeds 700–702 (blind rule); record it with `record.py run`, then set
   `stage0.status`.
