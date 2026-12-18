# x6 byte bound: what each recovery key costs, and where the options compete

Written 2026-12-18, before any x6 data.
- Counts come from `exccl/resnet.py` (`ReducedResNet18`, one 5-way head), computed by `design/count_bytes.py` and
  checked by hand (both agree exactly).
- Bytes assume int8 (1 byte per value) unless marked fp16 (2 bytes).
- A raw CIFAR image is 32 × 32 × 3 uint8 = 3,072 bytes.

## Model size (parameters)

| Part | Width 20 | Width 32 |
|---|---|---|
| Stem | 580 | 928 |
| Stage 1 | 14,560 | 37,120 |
| Stage 2 | 51,600 | 131,712 |
| Stage 3 | 205,600 | 525,568 |
| Stage 4 | 820,800 (75% of body) | 2,099,712 |
| **Body** | **1,093,140** | **2,795,040** |
| One 5-way head | 805 | 1,285 |
| BN channels, all stages | 1,500 | 2,400 |

## Recovery keys for one condition (width 20)

**Stored parameter keys.** "Replace" puts the stored values back. "Additive" adds the stored change Δ, made during the
condition's last visit, onto the current weights.

| Key | Values | int8 | fp16 |
|---|---|---|---|
| Head only (already stored in task-incremental setups) | 805 | 0.8 KB | 1.6 KB |
| Stage-4 BN (affine + running statistics) | 3,200 | 3.2 KB | 6.4 KB |
| All BN (affine + running statistics) | 6,000 | 6 KB | 12 KB |
| Low-rank Δ, rank 4, stage 4 | 23,680 | 24 KB | 47 KB |
| Low-rank Δ, rank 4, whole body | 44,828 | 45 KB | 90 KB |
| Low-rank Δ, rank 8, stage 4 | 47,360 | 47 KB | 95 KB |
| Low-rank Δ, rank 8, whole body | 89,656 | 90 KB | 179 KB |
| Sparse Δ, top 1% of body (value + 4-byte index) | 10,931 | 55 KB | 66 KB |
| Sparse Δ, top 5% of body | 54,657 | 273 KB | 328 KB |
| Full stage 4 | 820,800 | 0.82 MB | 1.64 MB |
| Full body (the "restore body" upper bound) | 1,093,140 | 1.09 MB | 2.19 MB |

**Data keys.**

| Key | Per stored sample | Note |
|---|---|---|
| Raw image replay | 3,072 B | Labels are stored with it (negligible bytes) |
| Latent replay at the stage-3 output, which trains stage 4 + head | 5,120 values: 5 KB int8 | **Larger than a raw image on CIFAR.** Latent replay only pays off on larger inputs: a 128×128 CORe50 frame is 49 KB raw |
| Latent replay of pooled features, which trains the head only | 160 values: 160 B | Re-fits the head only. In the same setup the head carries about none of the loss (how-networks-forget H6: restoring the head ≈ 0), so it is expected to fail |
| Relearning from fresh labelled samples | 0 stored bytes | Costs n labels per class (5 classes) and k training steps |

## The budget ladder: what fits per condition (int8)

| Budget | Stored-parameter options | Replay options | Expected tension |
|---|---|---|---|
| ~3 KB | Stage-4 BN | 1 image (useless for 5 classes) | Low: BN-only was ≈ 0 in H6 when recalibrated from images. A *stored learned* BN key is untested, but small recovery is expected |
| ~12 KB | All BN | 4 images (< 1 per class) | Low |
| **~50 KB** | Rank-4 Δ (stage 4 or whole body); 1% sparse Δ | **16 images (≈ 3 per class)** | **High: a compressed Δ, ≈ 3-shot replay and 3-shot relearning (0 bytes) all compete here. We cannot predict the winner** |
| ~180 KB | Rank-8 Δ, whole body | 60 images (12 per class) | Medium: replay should improve a lot here |
| ~1.1 MB | Full body | 350 images (70 per class) | Low: full replace ≈ 1 for the condition (H6: 0.97–1.00 at lags 1–5); the cost is interference with the others |

**Device scale.** At 50 KB per condition, 20 conditions cost 1 MB: about one model's own size in int8. That fits a
phone or wearable-class device, but not a microcontroller (≤ 512 KB RAM).

## What the bound implies for the design
1. **Budgets to test: 3, 12, 50, 180 and 1,100 KB.** 50 KB is the decisive budget. Every key is serialised and its
   real size checked against the budget, as an assertion.
2. **Two restore modes behave differently over time.**
   - *Replace* (put stored values back) stays valid for the condition at any gap (H6: restoring the body stays ≈ 1 at
     every lag). Its cost is **interference**: what the replaced part had learned since is lost.
   - *Additive Δ* keeps what was learned since, but can **go stale**, because Δ was computed on an older backbone.
   - So the staleness question applies to additive keys, and the interference question to replace keys. Both are
     measured.
3. **On CIFAR, latent replay is dominated by raw replay**, so the stage-3 latent buffer is dropped from the main grid.
   Latent replay belongs in the real-data replication (CORe50, larger frames).
4. **Pooled-feature replay and head-only keys are expected near 0.** They are kept as cheap negative references, not
   as contenders.
5. **The ratio metric needs room.** Lost accuracy (end-of-visit accuracy minus the stored head's current accuracy)
   must be ≥ 0.2 for a (condition, gap) pair to enter the analysis. Pairs below that are reported but not scored.
   Accuracy on 500 images has a binomial SE ≤ 2.2 points, so a recovered fraction on a 0.2 loss is noisy per pair,
   and seeds × pairs must average it down. Stage 0 measures the spread.
