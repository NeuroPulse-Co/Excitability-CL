---
id: x4-use-maps
repo: Excitability-CL
title: Does a use map computed from a language model's own pretraining data mark the neurons its general
  ability depends on?
workstream: W7
status: closed-inconclusive
owner:
- Dewmina Wijekoon
started: '2026-12-11'
closed: '2026-12-11'
summary: 'We run Pythia-160M over a sample of the text it was trained on and give every neuron of its
  feed-forward layers a "use" score: how active it is times how much the loss depends on it. Then we silence
  the highest-scoring neurons and check whether the model''s general language ability suffers far more
  than when random neurons are silenced, and at least as much as for other ways of scoring neurons. Only
  a map that passes this test is worth using to protect a model during later fine-tuning.'
question: In Pythia-160M, does a per-neuron use map accumulated on a sample of the Pile (the model's own
  pretraining corpus) identify the feed-forward neurons whose removal most damages general language modelling,
  more than random neurons and at least as well as activation-based (NeuPAT-style) and Fisher-based neuron
  scores, and is the map stable across data samples?
hypothesis: 'In x1 and x2 the use trace (firing rate times mean absolute gradient) marked the units a
  multilayer perceptron depended on: silencing them cost 60 to 80 points against 6 to 12 for random units.
  The trace measures how much the loss relies on a unit during real use, so on the pretraining distribution
  it should mark the neurons that carry general ability. Activation-only scores (NeuPAT) ignore whether
  the output depends on the activity, so they should do no better. This is stage 1 of H-use-maps; protection
  during fine-tuning (stage 2) is pre-registered separately and only if this stage passes.'
success_criterion: "Written 2026-12-11 before any x4 code or result existed. Approved by the owner as\
  \ written on 2026-12-11 (\"go\"); locked.\nModel: Pythia-160M deduped at its final checkpoint (step143000),\
  \ weights frozen (no training in this study). Units: the 12 x 3,072 = 36,864 feed-forward neurons (inputs\
  \ of each layer's output projection, dense_4h_to_h).\nMap data: three disjoint samples (map seeds 0,\
  \ 1, 2) of 2 million tokens each from the deduplicated Pile training data, documents chunked to 512\
  \ tokens. Evaluation data, never used for maps or means: 200,000 tokens from the Pile validation split,\
  \ plus zero-shot accuracy on up to 500 examples each of LAMBADA (last word), ARC-Easy, SciQ and PIQA\
  \ (whichever load; the set is fixed before the first run and recorded in the LOG), scored by log-likelihood.\n\
  Scores per neuron, each accumulated on the same map sample with the next-token loss: - use: mean over\
  \ tokens of firing rate (activation > 0, GELU positive part) times mean |dL/dh| (x1's trace); - Taylor:\
  \ mean |h * dL/dh|; - activation (NeuPAT-style): root mean square of h times the L2 norm of the neuron's\
  \ output-weight column; - Fisher-neuron: sum over the neuron's incoming and outgoing weights of the\
  \ squared batch gradient (a neuron-level\n  sum of the diagonal empirical Fisher used by EWC);\n- random:\
  \ 10 independent draws. Lesion: within each layer, the top k% of neurons by a score are mean-ablated\
  \ (replaced by their mean activation on the map sample), for k in {1, 2, 5}. Damage = increase in Pile-validation\
  \ loss (nats per token) over the intact model; secondary damage = drop in mean zero-shot accuracy.\n\
  Primary checks (on each of the three map seeds): (L1) Validity: at k = 2%, the use map's damage is at\
  \ least 3 times the mean damage of the 10 random draws, and larger than the largest random draw. (L2)\
  \ Competitive: at k = 2%, the use map's damage is at least 0.9 times the largest damage among Taylor,\
  \ activation and Fisher-neuron. (L3) Reliability: the Spearman correlation between use maps from different\
  \ map seeds is at least 0.8 for every pair of seeds.\nVerdict rules (they cover every outcome): - GO\
  \ (closed-positive): L1, L2 and L3 all hold on every map seed. Stage 2 (protection) is pre-registered\
  \ with the\n  use map.\n- NARROW (closed-inconclusive): L1 and L3 hold but L2 fails. Gradient-free or\
  \ Fisher scores mark general ability at\n  least as well; stage 2 may proceed with the best-scoring\
  \ map, and the claim that the use trace is special in\n  language models is dropped.\n- NO-GO (closed-negative):\
  \ L1 or L3 fails. A use map from pretraining data does not reliably mark what general\n  ability depends\
  \ on; H-use-maps is closed in its neuron form.\n\nExploratory only, not part of the verdict: k = 1%\
  \ and 5%; the zero-shot damage; a global (not per-layer) top-k; where the top neurons sit by layer;\
  \ overlap between scores; zero-ablation instead of mean-ablation; the test split of any benchmark is\
  \ not read."
criterion: pre_registered
verdict: 'NARROW: the use map is valid and stable but much weaker than the other scores. Silencing the
  top 2% of neurons per layer by the use map raises Pile-validation loss by 0.20 nats per token, 3.1 to
  3.9 times the random mean on every map seed (L1 passes), and use maps from disjoint Pile samples agree
  at Spearman 0.92 to 0.99 (L3 passes). But the same lesion by the activation score (NeuPAT-style) costs
  2.29 nats, by Taylor 1.59 and by Fisher-neuron 1.44, so the use map reaches only 9% of the best alternative
  (L2 needed 90%). The x1 use trace does not transfer to a pretrained transformer as a general-ability
  map: scores that include activation magnitude mark far more critical neurons. Following the locked rule,
  stage 2 may proceed with the best-scoring map, and the claim that the use trace is special in language
  models is dropped.'
key_results:
- label: 'L1: Pile loss increase, top 2% per layer by the use map (mean of 3 map seeds)'
  value: 0.202
  unit: nats per token
  split: val
  n_seeds: 3
  compare:
    label: random 2% per layer (mean of 30 draws)
    value: 0.057
- label: 'L2: same lesion by the activation score (NeuPAT-style), the best alternative'
  value: 2.287
  unit: nats per token
  split: val
  n_seeds: 3
  compare:
    label: use map
    value: 0.202
- label: 'L2: same lesion by Taylor |h dL/dh|'
  value: 1.594
  unit: nats per token
  split: val
  n_seeds: 3
- label: 'L3: Spearman correlation of use maps between map seeds (lowest pair)'
  value: 0.924
  unit: Spearman rho
  split: val
  n_seeds: 3
- label: Zero-shot accuracy drop (ARC-Easy, SciQ, PIQA mean), top 2% by activation
  value: 9.87
  unit: accuracy points
  split: val
  n_seeds: 3
  compare:
    label: use map
    value: 2.49
runs:
- id: 20261211-1713-server-maps
  started: '2026-12-11T17:13:06+05:30'
  host: server
  seed: null
  commit: b14a5e4
  exit_code: 0
  backfilled: false
code_url: https://github.com/NeuroPulse-Co/Excitability-CL/tree/main/studies/x4-use-maps
---

<!-- Generated by record.py promote from studies/x4-use-maps/study.yaml and FINDINGS.md. Edit those files, not this one. -->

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
