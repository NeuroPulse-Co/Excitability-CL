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
