# x3-lm-forgetting: findings

**Verdict: NO-GO (closed-negative), 2026-12-12.**
- The neuron maps of each task are real: silencing the top-scoring neurons damages the task far more than silencing random ones.
- But forgetting does not follow change to those neurons any better than it follows overall change.
- The exploratory measurements, added before the run, say why. Most of the forgetting is a lost *readout*, not lost information:
  - a short re-tune brings most of it back;
  - a linear probe on the hidden states barely forgets at all.
- This matches the prediction written in the LOG before the run (GO ≈ 30%; probe forgetting much smaller than accuracy forgetting).

**Run:** `20261212-0220-server-main`.
- 109 minutes on the RTX 2080 (11–12 minutes per run), exit code 0.
- 9 runs: orders O1–O3 × seeds 0–2, learning rate 1e-5.
- Pythia-160M deduped (step143000).
- Validation splits only; no test split was read.

## What we asked
When a pretrained language model is fine-tuned on one task after another, is the forgetting of a task explained by how much later training changes the neurons that task depends on? The test is whether this beats overall change and change weighted by random maps.

## Pre-registered checks

| Check | Result | Pass? |
|---|---|---|
| **M**: primary map lesion-valid in ≥ 75% of 27 cases | Fisher-neuron (primary): 27/27. Also activation 26/27, Taylor 27/27, use 25/27. Mean accuracy drop at top 2% per layer: Fisher 20.6, activation 18.6, Taylor 16.5, use 6.6 points | yes |
| **P1**: Spearman(W, F) − Spearman(A, F) > 0, 95% cluster-bootstrap interval excluding 0 | 0.289 − 0.276 = **+0.013** [−0.025, 0.059] | no |
| **P2**: same against random-map change R | 0.289 − 0.274 = **+0.015** [−0.024, 0.062] | no |

M holds, and neither P1 nor P2 holds, so the locked verdict rule gives **NO-GO**. The other three maps give the same picture: Spearman(W, F) is 0.30–0.31 for each, against 0.28 for overall change.

## Where the forgetting is (exploratory, defined before the run)
Mean over runs for each (earlier task → later task) pair, in accuracy points on the earlier task:

| Pair | n | Forgetting F | Comes back after 25-step re-tune | Does not come back | Last-layer probe forgetting | Best-layer probe forgetting |
|---|---|---|---|---|---|---|
| AG News → Yahoo | 3 | 34.3 | 31.5 | 2.8 | −0.5 | 0.5 |
| Yahoo → AG News | 6 | 27.7 | 23.7 | 3.9 | 1.6 | 1.7 |
| Yahoo → DBpedia | 3 | 9.7 | 3.9 | 5.9 | 0.3 | 0.9 |
| Amazon → DBpedia | 3 | 5.1 | −0.5 | 5.6 | 2.7 | 1.7 |
| all other pairs (7 kinds) | 39 | 0.1–3.2 | −2.4–0.9 | 1.3–4.2 | −1.1–0.7 | 0.0–1.5 |
| **All 54 pairs** | 54 | **7.17** | **4.12** | **3.05** | 0.28 | **0.86** |

- **Forgetting is concentrated.** 10 of 54 pairs (forgetting ≥ 10 points) carry 72% of all forgetting. Nine of the ten are AG News ↔ Yahoo Answers, the two tasks that share label words ("Sports", "Business") and the "Topic:" prompt.
- **It mostly comes back.** On those 10 pairs, a 25-step re-tune on 200 of the old task's training examples restores 87% of the loss.
- **The hidden states keep the information.** Probes lose under 2 points even on the pairs that lose 28–34 points of accuracy.
- **Importance does not predict the part that stays lost either.** P1 on the part that does not come back: −0.004 [−0.042, 0.030]. P2: −0.006 [−0.041, 0.026].

## Why we think this happened
Probe accuracy *before any fine-tuning* is already close to the level after training on the task:

| Task | Accuracy before | After own task | Probe before | Probe after own task | Re-tune of the pretrained model (25 steps) |
|---|---|---|---|---|---|
| DBpedia | 62.4 | 98.2 | 97.2 | 98.4 | 93.7 |
| Amazon | 20.3 | 48.4 | 39.1 | 45.0 | 39.3 |
| Yahoo | 43.4 | 68.8 | 60.4 | 67.0 | 57.6 |
| AG News | 57.8 | 90.6 | 86.2 | 89.5 | 81.7 |

- The pretrained features already separate the classes. Fine-tuning mainly teaches the model to *say* the right label word from them.
- A later task that uses the same label words with a different meaning re-points that readout. That is forgetting at the readout, which is quickly undone and invisible to a probe. Unit-level importance maps cannot attribute it, because there is no information loss to attribute.
- This agrees with Zheng et al. 2025 ("spurious forgetting") and Luo et al. 2026. We read both in full before the run.
- **For this benchmark and model, "forgetting = overwriting important neurons" is the wrong premise.** It is the premise behind all our earlier directions.

## Limits and caveats
- **Recovery has a measurement floor.** Pairs with almost no forgetting still show 1.3–4.2 points "not coming back", because the re-tune itself moves accuracy. The 3.05-point mean "does not come back" is within this floor, so we do not claim any truly erased part.
- **Recovery partly reflects how easy relearning is.** The same 25-step re-tune from the pretrained model already reaches 82–94 on AG News and DBpedia. Recovery after forgetting beats that baseline by 3–12 points (mean 5.4). The strongest evidence that information is retained is therefore the probes, not recovery alone.
- **The best-layer probe is optimistic,** because the best layer is chosen on validation data. The last-layer probe, fixed in advance, gives the same picture (mean 0.28).
- **Four tasks per order** means a few pairs dominate. Within each task (post hoc), Spearman(W, F) and Spearman(A, F) are almost equal: DBpedia 0.42 vs 0.39, Amazon 0.52 vs 0.49, Yahoo 0.19 vs 0.19, AG 0.14 vs 0.26.
- **Single setting:** a 160M model, 4 classification tasks scored by single label tokens, one learning rate, full fine-tuning, last-token features. Larger models, generation tasks and LoRA are untested.
- **The "knowledge" in these tasks is largely pretrained,** so this benchmark cannot test whether *newly learned* knowledge is overwritten.

## What this means for the next step
1. **The spine question is answered for this benchmark:** the forgetting here is readout, not overwriting. If it holds for larger models, the "standard CL benchmark" of AG News, Yahoo, DBpedia and Amazon (used by O-LoRA, InfLoRA and Leng & Xiong) mostly measures recoverable readout loss. That is worth checking on Pythia-410M before claiming it.
2. **A test of overwriting needs tasks that teach new knowledge** (as in Zheng's synthetic biographies). Otherwise the answer is fixed by the benchmark.
3. **The x5 branch for lost alignment applies:** find where the readout loss sits (label-token output, top layers, attention vs MLP). The baselines are a short re-alignment and freezing the bottom layers.

The owner chooses between these. No new study is opened before that.
