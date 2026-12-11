<!-- Lab log for study `x3-lm-forgetting`. Newest entry first.
     Add an entry with `record.py log x3-lm-forgetting`; the format is in standards/RECORDS.md. -->

# 2026-12-11 — Pilot done: forgetting is clearly measurable (gate passes)
Study: x3-lm-forgetting · Author: Dewmina Wijekoon · Host: server · Commit: b14a5e4 · Runs: 20261211-1700-server-pilot

## Run
| What | Command or run id | Result |
|---|---|---|
| Pilot | `record.py run x3-lm-forgetting --tag pilot -- experiments/run_x3_pilot.sh` → 20261211-1700-server-pilot | 17:00 to 17:13, exit code 0; about 3.5 min per learning rate; peak GPU memory 3.26 GB |

## Findings
Order O1 (dbpedia → amazon → yahoo → ag), seed 0, validation accuracy:

| Learning rate | Zero-shot before | Just after learning | Final | Mean forgetting (first 3 tasks) |
|---|---|---|---|---|
| 1e-5 | dbp 62.3, amz 20.0, yah 43.6, ag 58.5 | 97.9 / 51.6 / 69.4 / 91.0 | 97.1 / 42.8 / 38.8 / 91.0 | 13.4 |
| 3e-5 | same | 98.6 / 48.0 / 66.2 / 89.0 | 90.9 / 36.8 / 27.0 / 89.0 | 19.4 |
| 1e-4 | same | 96.4 / 44.0 / 62.0 / 86.0 | 38.1 / 29.6 / 18.2 / 86.0 | 38.8 |

- **Forgetting is clearly measurable** at every learning rate, and grows with the learning rate. The gate passes.
- Some old tasks fall *below* their zero-shot accuracy: at 1e-4, yahoo drops from 43.6 to 18.2. So this is more than just losing the fine-tuning gain.
- **At 1e-5, DBpedia is barely forgotten** (97.9 → 97.1) while Yahoo loses 30.6. Forgetting is very uneven across tasks, which is useful for a forgetting map.
- One seed and one order: this is a pilot, not evidence for any claim.

## Next
- [ ] Draft the x3 pre-registration (maps of what each task depends on, the spurious-forgetting probe control, three orders × seeds), informed by x4: include the activation and Taylor scores, not only the use trace.

# 2026-12-11 — Study opened; tooling, data loaders and the forgetting pilot prepared
Study: x3-lm-forgetting · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: none

## Run
| What | Command | Result |
|---|---|---|
| Tooling (written 10 Dec, back-filled here) | `exccl/lm/neurons.py`, `exccl/lm/tasks.py` | hooks on every MLP neuron (activation, rate, gradient, Taylor and use-trace statistics), zero and mean ablation, weight change per neuron, label-word scoring |
| Data loaders | `exccl/lm/data.py` | AG News, DBpedia, Yahoo Answers and Amazon 5-star reviews (`SetFit/amazon_reviews_multi_en`, since `amazon_review_full` is no longer on the Hub); the three standard orders (O-LoRA Table 7); class-balanced, seeded, disjoint train and validation from each training split; test splits untouched |
| Label words | Pythia tokenizer check on the server | all single tokens, so scoring is one forward pass with no length bias. "Athlete", "Politician" and "Computers" were two tokens, so "Player", "Official" and "Computer" replace them |
| Tests (laptop CPU) | `.venv-lm/bin/python -m pytest -q tests/test_lm.py` | 8 passed (7 earlier plus the balanced sampler) |
| Server environment | `~/NeuroPulseCo/Excitability-CL/.venv-lm` | torch 2.6.0+cu124 on the RTX 2080 (transformers 5.20 needs torch ≥ 2.6; driver 535 runs CUDA 12.4 wheels), 7 tests passed before the sampler test was added |

## Findings
- **Server smoke test (commit abc4a43) ran out of GPU memory.**
  - Evaluation built full vocabulary logits (64 × 256 × 50k ≈ 3.3 GB).
  - Another project's process (Radiance, same account) holds about 3 GB of the GPU, so x3 has to fit in about 4.8 GB.
  - Fix: `lm_loss` and `label_scores` now project only the positions they need through the output layer.
  - New test: both match the full-logit computation exactly (9 tests pass).
  - The training step still ran out of memory (weights, gradients and Adam state take about 2.6 GB). The pilot now uses gradient checkpointing, an evaluation batch of 32, and `expandable_segments`.
  - The smoke run (64 examples, 1 epoch, run from a temporary copy and deleted, not evidence) completes, with a peak of 3.26 GB.
- **Novelty checks** (knowledge base, private): H-forgetting-map, H-forgetting-forecast and H-use-maps. None is killed; each is narrowed. The closest prior work is Leng & Xiong 2024 (task neurons with a lesion check) and NeuPAT 2026 (an activation-based neuron map from general text, not lesion-checked).
- **Pilot design.** The approved x3 plan (10 Dec) says the pilot measures forgetting only.
  - Pythia-160M deduped at the final checkpoint (step143000), order O1, seed 0.
  - 1,000 training examples per task, 50 validation examples per class.
  - Two epochs, AdamW, linear warm-up (6%) and decay, gradient clipping at 1.0, batch 8, fp32.
  - Learning rates 1e-5, 3e-5 and 1e-4.
  - Output: accuracy on every task before training and after each task, forgetting, run time and GPU memory.
  - No lesion, no importance measure and no use map is computed, so nothing can inform the criteria.

## Next
- [ ] The owner commits and pushes; the server pulls; then `record.py run x3-lm-forgetting --tag pilot -- experiments/run_x3_pilot.sh`.
- [ ] While it runs: draft the pre-registration for the use-map lesion check (H-use-maps first study) for the owner's approval.
- [ ] Pilot gate: forgetting must be clearly measurable. If it is not, redesign the stream before any pre-registration.
