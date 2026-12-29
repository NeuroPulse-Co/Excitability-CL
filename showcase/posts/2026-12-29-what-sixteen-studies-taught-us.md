---
title: 'Knowing what a network needs is not knowing what to protect: what sixteen studies taught us'
date: '2026-12-29'
authors:
- Dewmina Wijekoon
workstream: W7
summary: We set out to find the parts of a neural network that a task depends on, and to protect them so the network
  could keep learning without forgetting. Sixteen studies later, we can find those parts. Protecting them is another
  matter. A task keeps depending on the rest of the network, which keeps changing, and what protects it is a hard
  boundary, not a clever choice of what to keep.
draft: false
---

## The question we started with

A neural network that learns tasks one after another forgets the earlier ones. The brain seems to cope better, so we
asked a brain-inspired question: if we could find the parts of a network that a task really depends on, could we
protect those parts and leave the rest free to learn?

That question splits into two, and it took us sixteen studies to see how differently they turn out:
1. **Can a score tell us what a network needs?**
2. **Does protecting those parts stop the network forgetting?**

Every study below has a written question, a success criterion and a record of every run. The later ones fixed their
criteria before any data. Every number here is on the linked study page.

## Question 1: can a score tell what a network needs? Partly.

We tested two families of scores by silencing the units each one marked and measuring the damage.

**Scores built from how units fire together** (functional connectivity) failed every test we gave them. Our seed
method, Artificial Structure Function Search (ASF-S), ranks filters by Principal Gradient Importance (PGI), built from
Artificial Functional Connectivity (AFC). In our rebuild on the paper's own setting, pruning lost 10.50 points where
the paper reports 3.78 ([cifar10-repro](/studies/asf-s/cifar10-repro/)). Under one fair protocol it ranked eighth of
twelve ways of choosing filters ([s1-baselines](/studies/afc-prune/s1-baselines/)), and random filters kept the
network's connectivity pattern about as well as PGI did ([r0-go-no-go](/studies/afc-prune/r0-go-no-go/)). AFC added
almost nothing to what the network's outputs already tell us ([s2](/studies/afc-prune/s2-afc-beyond-logits/)). Our
own stricter connectivity map, effective AFC, was reliable but did not predict which units can stand in for each
other ([e1](/studies/eafc/e1-validation/), [e1b](/studies/eafc/e1b-deeper-network/)); an untrained network even
scored higher on some of its descriptive checks.

**Scores that combine a unit's activity with the error signal or its size** passed every lesion test. Our *use
trace* (activity times how much the loss depends on the unit, accumulated over training) found units whose loss cost
79–81 points in a small fully connected network, against 5–9 for random units
([x1](/studies/excitability-cl/x1-excitability-pilot/)). In a convolutional network, silencing the top 10% of
channels by use cost 31.8 points against 21.8 for random ([x5](/studies/excitability-cl/x5-cnn-use-trace/)). In a
pretrained language model, simple activation was the strongest score, about ten times stronger than the use trace
([x4](/studies/excitability-cl/x4-use-maps/)).

**What we take from it:** a network can look highly structured without that structure saying what it depends on.
Scores that see the error signal or the size of a unit's output do find what a task needs.

## Question 2: does protecting the needed parts stop forgetting? Only in the simplest setting.

**In a small fully connected network, yes.** On a 100-task stream of permuted digits, slowing learning on units with a
high use trace kept old tasks far better than two recent methods: +16.89 points against Load Balancing Neurons and
+10.89 against UPGD ([x1](/studies/excitability-cl/x1-excitability-pilot/)). A close earlier method, Neuroplasticity
Control (NPC; Paik et al., 2020), already does something very similar, and we could not separate the two
([x2](/studies/excitability-cl/x2-unit-cascade/)).

**In a pretrained language model, no.** Forgetting was not explained by changes to the neurons the tasks needed. The
hidden layers kept almost all of their information, and 87% of the large losses came back after 25 steps of
re-tuning. The model had lost the way to read its knowledge out, not the knowledge
([x3](/studies/excitability-cl/x3-lm-forgetting/)).

**In a convolutional network, not by choosing well.** Whether a set of channels hurt a task when silenced did not
predict how well freezing that set protected it: the rank correlation was 0.013
([x5](/studies/excitability-cl/x5-cnn-use-trace/)). How many channels were frozen mattered far more than which ones.
When we tried restoring stored pieces of the network for a task that came back, only restoring the whole body brought
everything back; a few stored images plus a few training steps beat every stored piece of the network per byte
([x6](/studies/excitability-cl/x6-recovery-cost/), a pilot only).

## The last study settled the convolutional case

The final study, [x7](/studies/excitability-cl/x7-what-to-protect/), asked the question head-on over a 16-task
stream. We compared eight ways of choosing which channels to protect, and two ways of protecting them: *partial
protection*, where the old task still reads every channel, and *full isolation*, where it reads only its own protected
channels. We analysed the first seeds blind, wrote six predictions, and checked them on ten new seeds; five held.

Choosing by the use trace was the best of the eight rules, 6.5 points ahead of random, but only at the looser of the
two budgets. At the tighter budget no rule helped at all. Fully isolating the protected channels, even randomly chosen
ones, beat the best partial protection by about 24 points. And the use trace did not predict which channels later
learning actually damaged.

The reason is in how the two kinds of protection differ. Under partial protection the protected channels never
change, but the old task still reads every channel, and most of them are unprotected and keep changing as later tasks
train. Full isolation cuts the old task off from them. The protected part was safe either way; what broke the old
task was its dependence on everything else.

_Correction (29 December 2026): an earlier version said protected channels drift through their inputs. They cannot,
since those inputs are closed during protection. No number changed._

## Where the memory is

Put together, the studies say that outside the simplest setting, a task's memory does not sit in a small set of
units that can be found and guarded:
- **In the convolutional network it is spread through the body.** Freezing half the channels still left half the
  forgetting (x5), partial restores did not fit the rest of the network (x6), and a protected core did little while the old task
  still read the changing channels around it (x7). An independent, pre-registered project on the same network and dataset,
  [how-networks-forget](https://github.com/meta-lucky-builds/how-networks-forget), also found that restoring the body
  recovers almost everything and restoring the output layer almost nothing.
- **In the language model it is intact but unread.** The hidden layers keep the information; the readout loses it (x3).
- **In neither case is it gone.** Tasks the network had seen before relearned to 0.69 accuracy from five images per
  class, against about 0.50 for tasks it had never seen (x6), and most of the language model's losses came back within
  25 steps (x3).

Why does the fully connected network differ? We suspect, but have not tested, that it is the data: permuted-digit
tasks share almost no input structure, so different tasks can live in different units, whereas image tasks share
their low- and mid-level features, so every task's memory is woven into the same channels.

## What this means

1. **For methods that reserve part of a network for each task, the boundary matters more than the score.** A good
   importance score adds a few points; a hard boundary that nothing else can change under the old task adds far more.
   This applies to any method that freezes the "important" parts of a shared network.
2. **The baseline to beat is cheap relearning.** A few examples and a few training steps recover a surprising amount,
   because the knowledge has not really gone. Any protection or restoration mechanism should be compared with that at
   equal memory and compute.
3. **In the brain's terms, dedicated circuits protect better than tagged synapses.** Tagging the synapses a memory
   uses, and slowing their change, works in a small network. In deeper networks with shared features, what protects a
   memory is a circuit of its own.

## What we are less sure of

- **Small models only:** a small fully connected network, small convolutional networks, a reduced ResNet-18 of about
  a million parameters, Pythia-160M and BERT-base. Nothing at modern scale.
- **Benchmarks only:** permuted digits, splits of CIFAR-10 and CIFAR-100, and four text tasks. Nothing from a real
  deployment.
- **Evidence quality varies.** The early ASF-S checks used criteria set after the fact and often one seed. x5 could
  only detect differences of about 5 points. x6 stopped at its pilot. x7 is our strongest record, but it gives the task
  identity at test time, and full isolation depends on that.

## What stays open

Three questions remain. Does isolation's advantage survive when the network is not told which task it is facing? Does
the result hold in a second network and dataset? And what makes forgotten knowledge come back so quickly, and can
training be shaped so that it lasts?

## References

- Paik, I., Oh, S., Kwak, T. and Kim, I. (2020). Overcoming Catastrophic Forgetting by Neuron-level Plasticity
  Control. AAAI. [arXiv:1907.13322](https://arxiv.org/abs/1907.13322)
- how-networks-forget (2026). An independent pre-registered study of forgetting in ResNet-18 on Split CIFAR-100.
  [github.com/meta-lucky-builds/how-networks-forget](https://github.com/meta-lucky-builds/how-networks-forget)
