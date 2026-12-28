# x6-recovery-cost: findings (abandoned at stage 0)

**Status:** abandoned at stage 0 on 2026-12-18. No confirmation run was made. Every number below comes from the stage-0
pilot (calibration seeds 700–702, run `20261218-2055-server-stage0`). The numbers are exploratory and are not a
verdict. Rebuild the tables with `python design/x6_summary.py runs/20261218-2055-server-stage0`.

## Question
A network keeps learning, and a condition (a 5-class task) comes back. What is the cheapest way to recover the
accuracy it lost? The options, matched on stored bytes, were:
- a stored piece of the network (a key);
- replaying stored images;
- relearning from a few labelled images;
- doing nothing.

## Setting
- Reduced ResNet-18 at width 20 (1.09 M body parameters), with shared batch normalisation and one head per condition.
- CIFAR-100: 20 conditions of 5 classes. 16 are seen, 4 are held out as never-seen controls (rotating by seed).
- A stream of 100 segments with random recurrence. Calibration chose 150 steps per visit and lr 0.01.
- Measurement every 5 segments from segment 20, on every seen condition that had lost at least 0.2 accuracy.
- Recovery R = (accuracy with the method − accuracy doing nothing) / (accuracy at the end of the last visit − accuracy
  doing nothing).

## Why stage 0 failed
The wrong-key control (limit |R| ≤ 0.15) failed in both arms, with R between −0.02 and −0.85.

The cause is in the design, not the code. An additive key stores the visit's change Δ_A = weights after the visit −
weights before it. When condition A returns, the network already contains Δ_A plus everything learned since. Adding
Δ_A again cannot undo the later changes, so R is about 0 even one segment later.

The obvious fix is to store each key as the difference from a fixed anchor, so that restoring means anchor +
compressed(snapshot − anchor). That is known work (task vectors, BitDelta, DeltaZip), and its outcome is predictable:
somewhere between relearning at 50 KB and the full body at 1.09 MB. The owner closed the study instead of amending
it.

All other stage-0 checks passed:
- forgetting: 0.57 of gap 5–10 pairs lost ≥ 0.2;
- random delta: R ≈ 0;
- planted memory: R = 1.00;
- byte audit;
- timing: 8.9 h projected for the 20 confirmation runs;
- power: 10 seeds per arm.

## Exploratory results
Mean R by gap since the last visit. Each cell is weight decay 0 / 5e-4. There are 403 / 509 scored pairs over
3 seeds; the seed-to-seed sd of the leader-vs-second difference is 0.04.

| method | bytes | gap 1–3 | 4–9 | 10–19 | 20+ |
|---|---|---|---|---|---|
| replace full body | 1.09 MB | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| replace stage 4 (75% of parameters) | 1.09 MB tier | 0.31 / 0.27 | 0.31 / 0.29 | 0.32 / 0.27 | 0.25 / 0.11 |
| replace all BN | 6 KB | −0.51 / −0.83 | −0.77 / −0.78 | −0.74 / −0.85 | −0.79 / −0.80 |
| additive low-rank r8, stage 4 | 50 KB | 0.06 / −0.08 | 0.02 / −0.02 | 0.02 / −0.01 | −0.03 / −0.01 |
| additive sparse | 50 KB | −0.05 / −0.08 | −0.04 / −0.04 | −0.04 / −0.06 | −0.03 / −0.06 |
| replay, 16 images, 30 steps | 50 KB | 0.38 / 0.37 | 0.33 / 0.33 | 0.30 / 0.33 | 0.31 / 0.29 |
| relearn, 3 labelled per class, 30 steps | about 46 KB | 0.44 / 0.39 | 0.38 / 0.39 | 0.41 / 0.38 | 0.44 / 0.42 |
| relearn, 5 per class | about 77 KB | 0.53 / 0.50 | 0.48 / 0.48 | 0.51 / 0.48 | 0.54 / 0.52 |
| relearn, 20 per class | about 300 KB | 0.71 / 0.70 | 0.66 / 0.66 | 0.67 / 0.66 | 0.68 / 0.68 |
| additive low-rank r4 body + 10 repair steps | 50 KB | 0.40 / 0.32 | 0.40 / 0.37 | 0.40 / 0.37 | 0.38 / 0.36 |

1. **At about 50 KB, stored examples plus a few gradient steps beat every stored parameter key.** Adding a key before
   the repair steps adds nothing.
2. **Partial restores fail:**
   - stage 4 holds 75% of the parameters but gives back about 0.3;
   - old BN values hurt, because they do not fit the current convolution weights;
   - only the whole body gives everything back.

   The memory is spread across the body, and a piece only works together with its matching rest.
3. **No staleness.** Recovery does not fade with gap. The exception is the stage-4 replace key with weight decay at
   gaps 20+.
4. **Hidden memory exists and is stable.** With 5 labelled images per class and 30 steps, seen conditions reach 0.69
   and never-seen conditions 0.50 / 0.48.
   - Caveats: never-seen conditions are different classes, and seen values average scored pairs only.
   - how-networks-forget saw their relearning advantage fall from 0.68 to 0.32 over lags 1–5. The difference in
     setting is unexplained.

## Not done
- Per-method FLOPs and wall-clock were planned but not implemented. FLOPs follow from step counts. Device latency
  needs a separate benchmark.
- Part B (CORe50) was not run.
