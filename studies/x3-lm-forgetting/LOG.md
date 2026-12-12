<!-- Lab log for study `x3-lm-forgetting`. Newest entry first.
     Add an entry with `record.py log x3-lm-forgetting`; the format is in standards/RECORDS.md. -->

# 2026-12-12 — x3 closed NO-GO: maps are real, but forgetting is a readout effect they don't see
Study: x3-lm-forgetting · Author: Dewmina Wijekoon · Host: laptop · Commit: 561ec85 (run) · Runs: 20261212-0220-server-main

## Run
| What | Command or run id | Result |
|---|---|---|
| Main run | 20261212-0220-server-main | Finished 04:10, exit code 0, 109.3 min. 9 runs at 648–717 s each, with no retries. The recovery test and layer probes added about 3× the pilot's 213 s per run, not the estimated 30–40% |
| Harvest | `uv run tools/record.py harvest x3-lm-forgetting --from yutharsan@intellisense08-ewispro9900g:/home/yutharsan/np_outputs` | JSONs and results copied. The `.pt` maps and change tensors (>2 MB) stay on the server |
| Analysis | `x3_analyse.py` (run by `run_x3.sh`) | `results/x3_verdict.json` and `results/x3_pairs.csv` copied to `studies/x3-lm-forgetting/results/` |

## Findings
- **M passes.** The primary map is Fisher-neuron: lesion-valid in 27/27 cases, with a mean drop of 20.6 points. The others: activation 26/27 (18.6), Taylor 27/27 (16.5), use 25/27 (6.6).
- **P1 fails:** +0.013 [−0.025, 0.059]. **P2 fails:** +0.015 [−0.024, 0.062]. Spearman(W, F) is 0.289, against 0.276 for overall change and 0.274 for random maps. **Verdict: NO-GO** (closed-negative).
- **Exploratory (defined before the run):**
  - Mean forgetting 7.17 points: 4.12 comes back after a 25-step re-tune and 3.05 does not, which is within the re-tune's own floor of 1.3–4.2 on pairs with no forgetting.
  - 10 of 54 pairs carry 72% of forgetting. 9 of them are AG News ↔ Yahoo, and 87% of their loss comes back.
  - Probe forgetting is 0.28 at the last layer and 0.86 at the best layer.
  - Probes before any fine-tuning are already near their post-training level (DBpedia 97.2 → 98.4, AG 86.2 → 89.5).
- **Interpretation:** in this benchmark, fine-tuning teaches a label readout on top of pretrained features, and forgetting is that readout being re-pointed by a task with overlapping label words. It matches the prior written before the run (GO ≈ 30%) and Zheng 2025.
- **Post hoc, within each task:** Spearman(W, F) ≈ Spearman(A, F) (DBpedia 0.42/0.39, Amazon 0.52/0.49, Yahoo 0.19/0.19, AG 0.14/0.26).
- **Closed** with study.yaml (status, verdict, key_results) and FINDINGS.md. `record.py check` passes.

## Next
- [ ] Owner decides the next study (FINDINGS, "What this means"):
  - (a) replicate the readout finding on Pythia-410M;
  - (b) a benchmark with genuinely new knowledge, to test overwriting where it can occur;
  - (c) localise the readout loss (x5, lost-alignment branch).

# 2026-12-12 — GPU free; smoke test passed; main x3 run started
Study: x3-lm-forgetting · Author: Dewmina Wijekoon · Host: server · Commit: 561ec85 · Runs: 20261212-0220-server-main

## Run
| What | Command or run id | Result |
|---|---|---|
| GPU check (02:17) | `nvidia-smi` | 15 MiB used; the other project's job had finished |
| Smoke test (real model, not recorded) | `x3_maps.py --order O1 --seed 0 --lr 1e-5 --n-train 40 --val-per-class 5 --rec-n 16 --out /tmp/x3_smoke` | All code paths ran in 75 s. Recovery is recorded after every stage, with the pretrained baseline. The layer probe has 13 entries (embeddings + 12 layers). Peak GPU 3.26 GB. The accuracy numbers at this size mean nothing. Output deleted |
| Main run | 20261212-0220-server-main: `record.py run x3-lm-forgetting --tag main -- bash experiments/run_x3.sh` (tmux `x3`) | Started 02:20; clean checkout (dirty: false). 9 runs (O1–O3 × seeds 0–2), then `x3_analyse.py` |

## Findings
- No results yet. The prediction entry (2026-12-11) and the exploratory additions were both written before this run started.

## Next
- [ ] Harvest when the run finishes. Score M, P1 and P2 as locked; report the recovery split and the best-layer probe as exploratory; log the measured run time.

# 2026-12-11 — Exploratory recovery test and best-layer probe added before any x3 result
Study: x3-lm-forgetting · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: none

## Run
| What | Command or run id | Result |
|---|---|---|
| Code | `experiments/x3_maps.py` (`recover`, `layer_features`, `--rec-n`, `--no-recovery`, `--no-layer-probe`), `experiments/x3_analyse.py` (`explore_recovery`) | Owner approved the addition. Added before any x3 map, lesion, change or probe result existed |
| Tests (laptop CPU) | `.venv-lm/bin/python -m pytest -q tests/` | 82 passed. The 2 new tests check that recovery restores weights, `requires_grad`, mode and checkpointing exactly and leaves the global RNGs untouched; that layer features match the final features; and the arithmetic of the recovery split |

## Findings
- **Locked parts unchanged.** M, P1, P2, the verdict rules, the training procedure and the original final-layer probe are as locked. The main run's random sequence is untouched, because recovery uses its own RNG and restores the model exactly.
- **Recovery test** (after Zheng 2025):
  - **When and how:** after each stage s, every earlier task t is fine-tuned from a copy of the current weights. The fine-tune covers all parameters, for one epoch on a fixed set of 200 of t's training examples (25 steps, batch 8, constant lr 1e-5, clipping 1.0). Then t's validation accuracy is measured, and the model is restored.
  - **Baseline:** the same test is run from the pretrained model ("before"). This is how much the brief fine-tune teaches by itself.
  - **Split:**
    - F_recov = recovered − current accuracy (the part that comes back);
    - F_resid = accuracy right after t − recovered accuracy (the part that does not come back);
    - rec_adv = recovered − pretrained-model recovery (what survives beyond relearning).
  - Each run gets 10 recoveries (4 baseline + 6 pairs).
- **Best-layer probe** (after Luo 2026): the same logistic probe is fitted on the last-token hidden state of the embeddings and each of the 12 layers, at every stage. The best-layer forgetting is max over layers at t minus max over layers at s. Choosing the maximum on validation data is optimistic, so it is reported as exploratory.
- **Exploratory analysis:** P1/P2 are recomputed on F_resid, F_recov and the best-layer probe forgetting, with the same bootstrap. All of it is outside the verdict.
- **Expected cost:** about +30–40% run time (≈250 extra fine-tune steps per run, plus 13-layer probes). This is an estimate, to be measured on the first run.

## Next
- [ ] Wait for the GPU (owner's instruction). Then pull on the server, run a short real-model smoke test of the new code paths, and start `run_x3.sh`.

# 2026-12-11 — Closest papers read in full: none does x3; all four predict trouble for P1/P2
Study: x3-lm-forgetting · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: none

## Run
| What | Command or run id | Result |
|---|---|---|
| Full-text reading (agent, arXiv HTML incl. appendices) | Zheng 2025, Luo 2026, Jiang 2025, Leng & Xiong 2024 | Cards in knowledge-base/papers updated to `verified: read` (agent; figures seen as captions only) |

## Findings
- **None of the four does x3**, which maps each task right after training and tests whether later change to its lesion-validated neurons predicts its forgetting. Leng & Xiong come closest: lesion-validated feed-forward neurons on **the same four datasets and O-LoRA orders** (Llama-2-7b, sequential fine-tuning 47.1, NCFT 71.3, O-LoRA 76.1). But they use the neurons for isolation and assume the interference premise rather than testing it.
- **All four point away from "forgetting = overwriting important MLP neurons":**

  | Paper | Where it puts the loss |
  |---|---|
  | Zheng | the early loss is alignment, undone in the first ~150 steps and located in the bottom layers and embeddings; EWC's Fisher importance does not flag it |
  | Luo | fast behavioural suppression, followed by slow, untargeted drift driven by noise |
  | Jiang | attention-head routing (under q/v LoRA); global L2 change is a weak predictor |

  This matches the prior written earlier today.
- **Our probe is weaker than the standard.** Zheng measures knowledge by recovery: a short fine-tune on half of the old task's data, tested on the other half. Luo probes every layer and takes the best. Our final-layer probe can under-count retained knowledge.

## Next
- [ ] **Owner decision.** Add two exploratory measures to x3 before it runs; they are outside the verdict, and the locked criteria are unchanged:
  - (a) Zheng-style recovery accuracy for each (t, s) pair;
  - (b) the best-layer probe.
  - These would split each forgetting score into a recoverable part and an erased part, with P1/P2 recomputed on each as exploratory analysis.

# 2026-12-11 — Prediction written before any x3 result: x3 tests our premise (overwriting vs lost alignment)
Study: x3-lm-forgetting · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: none

## Run
| What | Command or run id | Result |
|---|---|---|
| none | — | Written while x3 waits for the GPU. No x3 map, lesion, change or probe result exists yet |

## Findings
- **The premise under test.** Every direction so far (PGI, AFC, eAFC, excitability, the cascade, the edge gate, and x3's P1/P2) assumes that forgetting means important units get overwritten.
  - Three papers we hold only at abstract level say that in pretrained language models most forgetting is lost alignment or routing, with the knowledge intact: Zheng 2025 (spurious forgetting), Luo 2026 (fast suppression, slow drift) and Jiang 2025 (function vectors).
  - The pilot fits that view. Forgetting is concentrated on AG and Yahoo, which share label words and the "Topic:" cue, and Yahoo partly recovers.
- **Our priors** (subjective; written so the result can surprise us):

  | Check | Prior | Reason |
  |---|---|---|
  | M | ≈ 80% | x4 found activation strongly lesion-valid in the same model |
  | P1 | ≈ 35% | |
  | P2 | ≈ 40% | |
  | GO | ≈ 30% | |
  | Probe | lower than accuracy forgetting in most pairs | forgetting is mainly readout competition |

- **A known confound,** for interpreting the result; the locked criteria are unchanged.
  - With 4 tasks per order, most of the spread in F comes from task identity (the AG/Yahoo pairs). So P1 and P2 can pass or fail depending on where two or three task maps sit, and not on localisation in general.
  - Any within-task or within-pair breakdown will be reported as post hoc.
- **Both outcomes are worth having:**
  - *GO:* forgetting in a pretrained model tracks change to lesion-identified neurons beyond overall change, which justifies a neuron-level protection study.
  - *NO-GO with the probe intact:* the forgetting here is mostly lost readout or alignment that neuron-level importance cannot see, which is causal neuron-level evidence for spurious forgetting.

## Next
- [ ] Read Zheng 2025, Luo 2026, Jiang 2025 and Leng & Xiong 2024 in full, and mark their cards `read`.
- [ ] Run x3 when the GPU is free.

# 2026-12-11 — x3 is now the hinge of the thesis spine; GPU still blocked
Study: x3-lm-forgetting · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: none

## Run
| What | Command or run id | Result |
|---|---|---|
| Server GPU check (20:06) | `nvidia-smi` | 6,460 of 8,192 MiB used and 99% utilisation, from another project's process. x3 training needs about 3.3 GB, so it cannot start on the GPU |

## Findings
- **Owner decision:** the project converges on one question, *which importance measures are causally real, in which networks, and why* (private `knowledge-base/ROADMAP-importance.md`).
  - x3 is the next study. Either verdict feeds the importance benchmark, so x3 cannot leave the plan without a result.
  - The locked criteria are unchanged.

## Next
- [ ] The user pushes Excitability-CL; the server pulls.
- [ ] Start `experiments/run_x3.sh` in tmux `x3`, on the GPU if memory is free, otherwise on the CPU (`CUDA_VISIBLE_DEVICES=`). The CPU run time is unknown; measure it on the first run and log it. Finished runs are skipped on restart, so switching device midway is safe.

# 2026-12-11 — Learning-rate rule applied (1e-5); x3 code written and tested
Study: x3-lm-forgetting · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: 20261211-1915-server-pilot-orders

## Run
| What | Command or run id | Result |
|---|---|---|
| Pilot extension (forgetting only) | 20261211-1915-server-pilot-orders | at 1e-5: O2 mean forgetting 14.24 (dbpedia 2.4, amazon 8.8, ag 31.5); O3 7.73 (yahoo 14.2, amazon 6.0, ag 3.0). At 3e-5, O2: 20.74. O3 at 3e-5 was still running |
| Code | `experiments/x3_maps.py`, `experiments/x3_analyse.py`, `experiments/run_x3.sh` | as locked: four task maps on label-token positions, top 2% per layer and 10 random lesions, per-neuron change since each mapped task, accuracy and linear probe on every task at every stage; checks M, P1, P2 with a 10,000-resample cluster bootstrap |
| Tests (laptop CPU) | `.venv-lm/bin/python -m pytest -q tests/test_lm.py` | 13 passed (new: maps restore the training state, per-neuron change is exact, probe learns a separable set, verdict rules over all 8 outcomes, a synthetic GO case) |

## Findings
- **Learning-rate rule:** both O2 and O3 forget at least 5 points at 1e-5, so the rate stays **1e-5**, as the locked rule says.
- **Implementation choices, fixed before the first run:**
  - Random maps for R are 10 random permutations of the primary map across neurons, which keeps the score distribution.
  - "Lesion-valid" is applied literally as drop ≥ 3 × mean random drop.
  - The probe is logistic regression (Adam, 300 full-batch steps, weight decay 1e-3) on standardised last-token final hidden states.
- **Run time:** about 7 minutes per run is expected, so about 1 hour for 9 runs.
- **Pilot extension finished** (exit 0, harvested). O3 at 3e-5: mean forgetting 9.4 (yahoo 21.0, amazon 5.2, ag 2.0).
  - **Pattern across all pilot runs (observation, not a test):** most forgetting is between AG News and Yahoo. Learning AG drops Yahoo (O2 1e-5: 35.6 → 21.2; O3: 65.6 → 36.4), and learning Yahoo drops AG (O2: 89.0 → 57.5).
  - These two tasks share label words ("Sports", "Business") and the "Topic:" cue. DBpedia ("Category:", its own labels) is barely forgotten.
  - Yahoo partly recovers in O3 after DBpedia is learned (36.4 → 53.2).
  - So much of this forgetting may be competition at the output between overlapping label sets rather than lost knowledge. The probe measured alongside in x3 is the check for this; the locked criteria are unchanged.
- **Shared GPU.** The other project's process grows over time: about 3.0 GB earlier today, 4.4 GB at 19:32. Our runs peak at about 3.3 GB on the 7.8 GB card.
  - `run_x3.sh` now skips runs that already have results and retries a failed run after a 10-minute pause, up to 6 times.
  - Runs are seeded, so a retry repeats the same experiment.
  - Checked with a stand-in script that fails twice: retried, finished, and the analysis ran. A second call skipped all 9 runs.

## Next
- [ ] Owner commits and pushes. Then `record.py run x3-lm-forgetting --tag maps -- experiments/run_x3.sh` in tmux `x3`.

# 2026-12-11 — Criteria approved as written and locked
Study: x3-lm-forgetting · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: none

## Run
| What | Command | Result |
|---|---|---|
| Owner review | chat, 2026-12-11 | "approve" |

## Findings
- Checks M, P1 and P2, the verdict rules and the learning-rate rule are locked. No map, lesion or overlap code existed at approval.

## Next
- [ ] Apply the learning-rate rule from the pilot extension; implement and test `experiments/x3_maps.py` and `experiments/x3_analyse.py`.

# 2026-12-11 — Draft pre-registration (maps, lesions, importance-weighted change) and pilot extension started
Study: x3-lm-forgetting · Author: Dewmina Wijekoon · Host: laptop · Commit: uncommitted · Runs: 20261211-1915-server-pilot-orders

## Run
| What | Command or run id | Result |
|---|---|---|
| Pilot extension, forgetting only | `record.py run x3-lm-forgetting --tag pilot-orders -- bash -c '… x3_pilot.py --order O2/O3 --lr 1e-5/3e-5 …'` → 20261211-1915-server-pilot-orders | started 19:15, about 15 min; same code as the pilot (b14a5e4); no map, lesion or overlap |
| Draft criteria | study.yaml | parts M (task maps, lesion-valid) and F (importance-weighted change against overall change and random-map change), checks M, P1, P2 and verdict rules |

## Findings
- **Question narrowed** to where forgetting lives. Protection becomes a later study, pre-registered only after a GO here.
- **x4 shapes the design:** all four scores are mapped, and the primary map is chosen by lesion validity inside x3. The use trace is not assumed.
- **Learning-rate rule fixed before the extension finishes:** 1e-5, unless O2 or O3 shows less than 5 points of mean forgetting at 1e-5; in that case 3e-5.

## Next
- [ ] Owner approves or edits the criteria.
- [ ] Implement `experiments/x3_maps.py` (sequential training with maps, lesions, weight change and probe at every stage) plus an analysis, with tests.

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
