---
title: 'What should a network protect: what it needs, what will break, or what cannot come back?'
date: '2026-12-29'
authors:
- Dewmina Wijekoon
workstream: W7
study: x7-what-to-protect
summary: A network that learns many tasks in a row has room to keep only a little of each. Over a 16-task
  stream we compared eight ways of choosing which channels to protect, and two ways of protecting them.
  Choosing by use trace (how much the task used each channel) beat random by 6.5 points, but fully isolating the chosen channels,
  even random ones, beat the best choice by about 24 points. How a network protects matters far more than
  what it protects.
draft: false
---

## The question

A network that keeps learning new tasks forgets old ones. A common fix is to protect a small part of the network
for each task: pick the units the task depends on and stop later tasks from changing them. Most methods spend their
effort on the picking. They score every unit by some measure of importance and protect the top few.

Our earlier studies made us doubt that the picking is where the value lies. In a convolutional network, a measure
that correctly finds the channels a task needs did not protect that task any better than random channels did (x5).
So in this study we asked the question directly. With a small, fixed budget of protected channels per task, which
criterion picks the channels worth protecting? Is it what the task **needs** now, what later learning **will
break**, or what **cannot come back** cheaply once it is forgotten? We also compared two ways of protecting the same
channels, because that turned out to matter more than any criterion.

## What we expected

Before any data we wrote down our guesses. We expected:
- the use trace (how much a channel is active, times how much the loss depends on it) to predict which channels
  later learning damages (we put 0.6 on a rank correlation above 0.2);
- combining the use trace with fragility to beat the use trace alone when the budget is tight (0.35);
- selection rules to beat random more often at a tight budget than at a looser one;
- protecting part of a task's channels, while the task still reads all of them, to keep old tasks better than
  isolating the protected channels completely (0.4).

Most of these turned out wrong. They were priors, not tests; the tests were written later, from blind data.

## What we did

**Setting.** A reduced ResNet-18 (20 base channels) learns 16 tasks in a row from Split CIFAR-100, five classes per
task. Each task has its own output head and its own batch-normalisation (BN) row, and the task identity is given at
test time (task-incremental learning, TIL). Each task trains for 5 epochs at learning rate 0.01, chosen by a blind
calibration rule. All numbers are validation accuracy on five-way classification (chance 0.2).

**Part A: watching an unprotected network forget.** In plain SGD we measured, per channel, how much the task used it
(the use trace), how much damage leaving it free actually does, how much a short trial run of the next task changes
it (fragility), how much of its change arrives through its inputs rather than its own weights (the leak), how
connected the high-use-trace channels are, and how fast the use-trace ranking settles.

**Part B: protecting at the same budget.** After each task we protected a fixed share of each layer's channels for that
task, at one of two budgets:
- **even (6% per task):** about one sixteenth of the layer, so over the 16 tasks almost the whole network ends up
  shared out equally, one slice per task;
- **tight (3% per task):** half that, so each task keeps only a small slice and about half the network is still
  unprotected at the end. In the smallest layer (20 channels) this is a single channel per task.

The channels were chosen by one of eight rules: use trace, use trace × fragility, fragility, connected paths of high-use-trace channels,
activation (the ranking used by NISPA; Gurbuz and Dovrolis, 2022), weight magnitude, random, and use trace measured in an
untrained network. We protected the chosen channels in two ways:
- **partial protection:** the channels' weights are frozen and their inputs from free channels are closed, as in
  NISPA and CLNP (Golkar et al., 2019), but the old task still
  reads every channel, so free channels under it keep changing;
- **full isolation:** the old task reads only its own protected channels and those of earlier tasks, so nothing it
  uses can change.

We also measured how much an old task could be recovered cheaply: by refitting its head on 10 images per class, and
by relearning for 30 steps on 5 images per class.

**Keeping it unbiased.** We ran 5 exploration seeds and analysed them with the arms replaced by letters, the key
sealed. From the letters alone we wrote six predictions and committed them. Then we opened the key and ran 10 new
seeds, sealed with the same key. A prediction counted only if its whole 95% paired bootstrap confidence interval
(CI) over the 10 seeds fell on the predicted side.

Code: [`exccl/x7.py`](https://github.com/NeuroPulse-Co/Excitability-CL/blob/main/exccl/x7.py),
[`experiments/x7_analyse.py`](https://github.com/NeuroPulse-Co/Excitability-CL/blob/main/experiments/x7_analyse.py).
Runs and the full log are on the [study page](/studies/excitability-cl/x7-what-to-protect/).

## What happened

Five of the six predictions held on the new seeds. The table gives old-task accuracy at the end of the 16-task
stream, averaged over the 10 confirmation seeds (validation split). It is here to show the size of the two effects
side by side: the spread between selection rules, and the jump between partial protection and
full isolation.

| How protected | Chosen by | tight (3%) | even (6%) |
|---|---|---|---|
| none (plain SGD) | — | 0.249 | 0.249 |
| partial | use trace | 0.247 | 0.333 |
| partial | connected paths of high-use-trace channels | 0.238 | 0.329 |
| partial | use trace × fragility | 0.241 | 0.320 |
| partial | weight magnitude | 0.235 | 0.313 |
| partial | activation (NISPA's ranking) | 0.245 | 0.310 |
| partial | fragility | 0.246 | 0.300 |
| partial | use trace in an untrained network | 0.250 | 0.271 |
| partial | random | 0.245 | 0.269 |
| full isolation | random | 0.499 | 0.568 |
| full isolation | activation | 0.513 | 0.595 |
| full isolation | use trace | 0.526 | 0.591 |

The pre-registered predictions, with paired differences and 95% CIs over 10 seeds:
- **Selection helps a little at the even budget.** The use trace beat random by 0.065 [0.050, 0.081], and connected paths
  beat random by 0.060 [0.049, 0.072]. (held)
- **Selection does not help at the tight budget.** No partial-protection rule beat plain SGD by more than 0.02; the largest
  upper CI bound was 0.019. (held, narrowly)
- **Isolation beats every partial rule by a wide margin.** The worst isolation arm beat the best partial arm by 0.235
  [0.219, 0.251] at the even budget and 0.249 [0.227, 0.269] at the tight one. (held)
- **Under isolation, choosing still matters a little.** Activation and the use trace beat random by 0.028 and 0.023. (held)
- **The use trace does not predict the damage done by leaving a channel free.** We predicted a rank correlation within ±0.05;
  it came out at 0.047 [0.024, 0.067]. The prediction fails because the interval crosses 0.05, but the correlation
  is still near zero, far below the 0.2 we had guessed before any data. (did not hold)
- **The fragility probe predicts real drift**, with a correlation of 0.72 [0.71, 0.73]. (held)

Several results were not predicted, so we report them as exploratory only:
- The use trace beat the same score taken from an untrained network by 0.062, so training adds real information. It also
  beat activation by 0.023 [0.004, 0.043]. Adding fragility or connected paths to the use trace did not help.
- In plain SGD, most of the change in a channel arrives through its inputs rather than its own weights: 50% in the
  first stage and 74–81% deeper.
- A head refit brought plain SGD's old tasks to 0.482, level with every partial-protection arm. A 30-step relearn
  worked best on plain SGD (0.554); every protected arm relearned 0.07–0.15 worse.
- Partial protection at the even budget lowered new-task accuracy by 0.03–0.04 and roughly halved forward
  transfer. Isolation changed neither.

## Why we think it happened

Under partial protection the protected channels themselves never change: their weights are frozen and their inputs
from unprotected channels are closed. But the old task's output layer still reads every channel, and at a 6% budget
about 94% of them are unprotected and keep changing as later tasks train. So the old task keeps a fixed core and an
ever-changing majority, and its output layer, tuned to the mixture, slowly stops fitting it. Full isolation cuts the
old task off from the changing channels, which is why even randomly chosen channels, isolated, beat the best-chosen
channels protected partially. It also fits the head-refit result: refitting the output layer on today's features
recovers as much from unprotected SGD as partial protection keeps, so what partial protection mostly preserves is
the fit between the output layer and the features, not extra information.

_Correction (29 December 2026): an earlier version of this note said partial protection fails because protected
channels drift through their inputs. They cannot, since those inputs are closed; the input-drift measurement comes
from plain SGD. No number changed._

We are fairly confident in the main result: the gap between isolation and partial protection is large, consistent on
every seed, and held on seeds we had not seen. We are less sure of the explanation, which rests on exploratory
measurements. What would change our mind is a setting where partial protection closes most of the gap, for example
a network whose layers drift much less, or a pretrained backbone.

The limits matter. This is one small network, one dataset, trained from scratch, with the task identity given at
test time. Full isolation relies on that task identity to know which channels to read. Protected arms also got two
recovery epochs per task that plain SGD did not.

## What comes next

This closes our exploration of the use trace. It does what it was meant to do: it finds what a task needs, it
settles early in training, and it was the best of the eight rules. But on a long stream the mechanism decides more
than the ranking. Keeping dedicated circuits works better than tagging important synapses.

Two questions stay open: whether isolation's advantage survives when the task identity is not given, and whether
the result holds in a second network and dataset. We will write up x5 and x7 together before taking either on.

## References

- Gurbuz, M. B. and Dovrolis, C. (2022). NISPA: Neuro-Inspired Stability-Plasticity Adaptation for Continual
  Learning in Sparse Networks. ICML. [arXiv:2206.09117](https://arxiv.org/abs/2206.09117)
- Golkar, S., Kagan, M. and Cho, K. (2019). Continual Learning via Neural Pruning (CLNP).
  [arXiv:1903.04476](https://arxiv.org/abs/1903.04476)
