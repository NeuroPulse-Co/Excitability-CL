<!-- Lab log for study `x4-use-maps`. Newest entry first.
     Add an entry with `record.py log x4-use-maps`; the format is in standards/RECORDS.md. -->

# 2026-12-11 — x4 scored: NARROW (use map valid and stable, about 10× weaker than activation, Taylor and Fisher)
Study: x4-use-maps · Author: Dewmina Wijekoon · Host: server · Commit: b14a5e4 · Runs: 20261211-1713-server-maps

## Run
| What | Command or run id | Result |
|---|---|---|
| Full run | `record.py run x4-use-maps --tag maps -- experiments/run_x4.sh` → 20261211-1713-server-maps | 17:13 to 18:57, exit code 0 (started automatically after the x3 pilot in tmux `x3`) |
| Harvest | `record.py harvest x4-use-maps` | lesion table, intact scores and verdict copied to `results/`; the map files (.pt) stay on the server |
| Scoring | `experiments/x4_analyse.py` (part of the run) | L1 true, L2 false, L3 true → NARROW |

## Findings
- **Intact model:** Pile-validation loss 3.293; ARC-Easy 46.2, SciQ 76.6, PIQA 63.0.
- **At 2% per layer, damage** (increase in Pile loss, nats per token, mean of 3 seeds):
  - use 0.202
  - random 0.057
  - Taylor 1.594
  - Fisher-neuron 1.444
  - activation 2.287
- **L1 passes** on every seed (3.1–3.9× random). **L2 fails** on every seed (use is 0.09× the best). **L3 passes** (Spearman 0.92–0.99).
- The ranking (activation > Taylor ≈ Fisher > use > random) holds at k = 1, 2 and 5%, and for the zero-shot drop.
- **Hypothesis, untested:** the use trace ignores activation magnitude, and pretrained transformers have a few high-magnitude neurons that matter most.
- **Unexplained:** seeds 0–2 agree at 0.99 against 0.92 for the other pairs.

## Next
- [x] FINDINGS.md, study.yaml set to closed-inconclusive, check passes.
- [ ] Owner decides whether stage 2 (protection, with the activation map, against 1% replay) is worth pre-registering. Novelty would rest on lesion validation, the pretraining corpus and the replay comparison.

# 2026-12-11 — Code written; evaluation set fixed before the first run
Study: x4-use-maps · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: none

## Run
| What | Command | Result |
|---|---|---|
| Dataset check on the server | `load_dataset` probes in `.venv-lm` | Pile training data: `EleutherAI/the_pile_deduplicated` (streaming). Pile validation: `monology/pile-uncopyrighted` `val.jsonl.zst` (needed `zstandard`, installed in the venv). ARC-Easy, SciQ and PIQA (`baber/piqa`; `ybisk/piqa` is a script dataset and no longer loads) validation splits all load. LAMBADA (`EleutherAI/lambada_openai`) has only a test split |
| Code | `exccl/lm/evals.py`, `experiments/x4_maps.py`, `experiments/x4_analyse.py`, `experiments/run_x4.sh`; `neurons.py` now also records the mean squared and the signed mean activation | maps from one gradient pass with frozen weights; per-layer top-k and random lesions; checks L1–L3 exactly as locked |
| Tests (laptop CPU) | `.venv-lm/bin/python -m pytest -q` | 78 passed (11 language-model tests: evaluation scoring against full logits, block chunking, map shapes and signs, frozen weights after mapping, per-layer top-k and random selection, verdict rules over all 8 outcomes, a GO example) |

## Findings
- **Evaluation set, fixed before the first run** (the criteria say "whichever load"):
  - ARC-Easy, SciQ and PIQA, validation splits, the first 500 examples each, scored by summed log-likelihood with lm-evaluation-harness prompts.
  - **LAMBADA is excluded.** Its only split is the test split, and the locked criteria say no test split is read.
- **Map seeds** are disjoint by construction: seed s takes the Pile documents whose stream index is s mod 3. Each map uses 2M tokens in 512-token blocks; the Pile validation sample uses 200k tokens.
- **Fisher-neuron** is the summed squared batch gradient (batch of 4 × 512 tokens) of the neuron's incoming row, bias and outgoing column. That is the empirical Fisher at batch level, not per example. This is fixed here, before the first run.
- **Estimated run time:** about 15 minutes of mapping plus about 40 minutes of lesion evaluations (126 conditions). It runs after the x3 pilot on the shared GPU.

## Next
- [ ] Owner commits and pushes. Then, on the server, the x3 pilot runs, followed by `record.py run x4-use-maps --tag maps -- experiments/run_x4.sh` in the same tmux session.

# 2026-12-11 — Criteria approved as written and locked
Study: x4-use-maps · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: none

## Run
| What | Command | Result |
|---|---|---|
| Owner review | chat, 2026-12-11 | "go", taken as approval of the draft criteria as written |

## Findings
- L1 (validity, 3× random at 2% per layer), L2 (at least 0.9× the best alternative score) and L3 (Spearman ≥ 0.8 between map seeds) are locked, together with the verdict rules. No x4 code existed when they were approved.

## Next
- [ ] Implement `experiments/x4_maps.py` and its tests; fix the evaluation dataset set in the LOG before the first run.

# 2026-12-11 — Draft pre-registration: is a pretraining-data use map lesion-valid in Pythia-160M?
Study: x4-use-maps · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: none

## Run
| What | Command | Result |
|---|---|---|
| Study scaffolded | `record.py new x4-use-maps --workstream W7` | study.yaml with the draft criteria (L1 validity, L2 competitive, L3 reliability) and verdict rules |

## Findings
- The criteria are a DRAFT, written before any x4 code or result exists. They are locked on the owner's approval.
- **Novelty basis:** knowledge-base H-use-maps (private).
  - The closest prior work is NeuPAT (arXiv:2608.08107): an activation-based neuron map from general text, not lesion-checked.
  - The other close work is parameter-level Fisher from pretraining-style data.
  - Both are arms here: "activation" and "Fisher-neuron".
- This is stage 1 only: maps and lesions, with no training. Stage 2 (protection during fine-tuning, against 1% replay and other baselines) gets its own pre-registration, and only if stage 1 passes.

## Next
- [ ] Owner approves or edits the criteria.
- [ ] Implement `experiments/x4_maps.py` (maps, means, lesions, evaluation), plus tests on the tiny model.
- [ ] Check which Pile and zero-shot datasets load on the server, and fix the set in the LOG before the first run.
