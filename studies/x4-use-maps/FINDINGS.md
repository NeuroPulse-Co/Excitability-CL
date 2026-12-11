# x4-use-maps: findings

**Verdict: NARROW (closed-inconclusive), 2026-12-11.**
- The use map computed from Pythia-160M's own pretraining data is valid (well above random) and stable across data samples.
- It is about ten times weaker than the activation, Taylor and Fisher scores at marking the neurons general ability depends on.
- The x1 use trace does not carry over to a pretrained transformer as a general-ability map.

Run: `20261211-1713-server-maps`.
- 104 minutes on the RTX 2080, shared with another project's job.
- Exit code 0.
- Three disjoint map samples of 2M Pile tokens each.
- Evaluation: 200k tokens of Pile validation text, plus ARC-Easy, SciQ and PIQA validation sets (500 each).

No test split was read.

## What we asked
Does a per-neuron use map (firing rate × mean |dL/dh|, the trace that passed lesion checks in x1 and x2), accumulated on the model's own pretraining corpus, mark the feed-forward neurons general language ability depends on?
- Is it better than random?
- Is it at least as good as activation-based (NeuPAT-style), Taylor and Fisher scores?
- Is it stable across data samples?

## Intact model
- Pile-validation loss: 3.293 nats per token.
- Accuracy: ARC-Easy 46.2, SciQ 76.6, PIQA 63.0 (mean 61.9).

## Pre-registered checks (top 2% of neurons per layer, mean-ablated)

| Map seed | Use damage | Random mean (max) | Taylor | Activation | Fisher-neuron | L1 (≥ 3× random and > max) | L2 (≥ 0.9× best) |
|---|---|---|---|---|---|---|---|
| 0 | 0.205 | 0.054 (0.066) | 1.611 | 2.284 | 1.019 | yes (3.8×) | no (0.09×) |
| 1 | 0.206 | 0.053 (0.060) | 1.468 | 2.295 | 1.185 | yes (3.9×) | no (0.09×) |
| 2 | 0.197 | 0.063 (0.109) | 1.703 | 2.284 | 2.129 | yes (3.1×) | no (0.09×) |

Damage is the increase in Pile-validation loss, in nats per token.

**L3:** Spearman correlation of use maps between seeds is 0.924 (seeds 0–1), 0.992 (0–2) and 0.925 (1–2). All are at least 0.8, so L3 passes.

L1 and L3 pass and L2 fails, so the locked rule gives **NARROW**.

## The whole picture (means over seeds; random is the mean over 30 draws)

| Score | k = 1%: loss | k = 1%: zero-shot drop | k = 2%: loss | k = 2%: zero-shot drop | k = 5%: loss | k = 5%: zero-shot drop |
|---|---|---|---|---|---|---|
| activation (RMS × output norm) | 1.540 | 6.5 | **2.287** | **9.9** | 3.434 | 13.6 |
| Taylor (mean \|h·dL/dh\|) | 0.765 | 2.2 | 1.594 | 5.2 | 2.785 | 10.3 |
| Fisher-neuron | 1.061 | 4.4 | 1.444 | 7.0 | 2.281 | 11.8 |
| **use (rate × mean\|dL/dh\|)** | 0.126 | 1.1 | 0.202 | 2.5 | 0.468 | 5.1 |
| random | 0.029 | 0.2 | 0.057 | 0.5 | 0.170 | 1.2 |

Loss is the Pile-loss increase in nats per token; the zero-shot drop is in accuracy points. The ranking is the same at every k and on both kinds of damage: activation, then Taylor and Fisher, then use, then random.

## Why we think the use map is weak here (hypotheses, not tested in this study)
- **It ignores how large an activation is.**
  - The use trace multiplies how *often* a neuron is positive by how sensitive the loss is to it. Taylor multiplies the activation's *size* by the sensitivity, and the activation score is about size alone.
  - The two scores that include size are 8–11× stronger.
  - Pretrained transformers are known to have a few neurons with very large activations, and silencing those is very damaging. A rate-based trace can't see them.
  - In x1/x2 the networks were small ReLU networks trained from scratch, where rate and size are probably much more closely related.
- **"Firing" is less meaningful for GELU.** Pythia uses GELU, which passes small negative values. "h > 0" is a weaker notion of being active than with ReLU.
- **Over a broad text distribution,** a neuron that fires often on everything may be generic, while the rarely active, high-magnitude neurons carry what matters.

## Other observations
- **Seeds 0 and 2 agree unusually closely** (0.99, against 0.92 for the other pairs). The samples are disjoint by construction (stream index mod 3). We have not explained this; checking it would mean comparing the sample contents.
- **Mean-ablation** replaces a neuron by its mean on the map sample. A score that rewards large but constant activations would be penalised by this. The activation score still wins, so its neurons vary a lot, not just sit high.

## Limits
- One model (Pythia-160M) and one checkpoint, with lesions limited to MLP neurons.
- Fisher is at batch level, not per example.
- Damage uses mean-ablation only; zero-ablation and a global top-k were not run (exploratory items left out).

## What this means
- **For the use trace:** it is a good importance signal in small ReLU MLPs trained from scratch (x1, x2), but not in a pretrained transformer. The claim that "the use trace is special" is dropped for language models.
- **For use maps (H-use-maps):** by the locked rule, stage 2 (protection during fine-tuning) may go ahead with the best-scoring map. That is the activation score, which is NeuPAT's measure, so our novelty would rest on:
  - lesion validation;
  - computing the map on the pretraining corpus;
  - a head-to-head against 1% replay.

  The owner decides whether stage 2 is worth it.
- **A broader lesson:** in a pretrained transformer, simple magnitude-aware scores (activation × output norm) mark critical neurons best. That matches what pruning work on large language models has found (for example Wanda's |W|·‖x‖), and it is worth keeping as a baseline everywhere.
