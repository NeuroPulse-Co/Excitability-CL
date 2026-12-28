---
title: "Does the use trace work in a convolutional network? Two feasibility tests"
date: 2026-12-15
authors: [Dewmina Wijekoon]
workstream: W7
study: x5-cnn-use-trace
summary: "Update 2026-12-28: the full study (x5) did not confirm the advantage over random channels reported here; see the note at the top. In small fully connected networks, protecting heavily used units cut forgetting. Our supervisor asked whether it also works in a convolutional network. Two short feasibility tests say it can: the use trace picks out the channels a task depends on, and protecting enough of them cuts forgetting close to the minimum at little cost to new learning. Our first test said the opposite, because of a setup choice. Both are reported here."
draft: false
---

> **Update, 2026-12-28.** The full study, x5, did not confirm the main claim of this note.
>
> - **Its pre-registered test came out negative.** Choosing channels by the use trace did not protect the first
>   task better than freezing random channels. At a 30% freeze the use trace was ahead by 1.4 points, with an
>   interval well across zero, and no importance measure did reliably better.
> - **A channel's importance did not predict protection.** How much a channel mattered when removed did not
>   predict how much freezing it protected (correlation 0.013).
> - **What still holds:** the use trace does find the channels a task depends on (test 1 below).
> - **The soft gate was never run.** The longer test of it on 20 tasks, described in the last section, did not
>   happen, because the study's stopping rule ended it after the first stage.
> - **What we think went wrong:** protecting a set of chosen channels is not enough when the channels feeding them
>   keep changing.
>
> Full results are on the [x5 study page](/studies/excitability-cl/x5-cnn-use-trace/). Our current study,
> [x7](https://github.com/NeuroPulse-Co/Excitability-CL/tree/main/studies/x7-what-to-protect), asks what *should*
> be protected instead. The note below is left as written on 2026-12-15.

## Why we ran these tests

In study [x1](/studies/excitability-cl/x1-excitability-pilot/), we gave every unit of a small fully connected network (a multilayer perceptron, MLP) a **use trace**. The trace adds up, over training, how often the unit fires times how much the loss depends on it. A unit with a large trace learns more slowly, so what earlier tasks rely on is protected. On a stream of 100 tasks this retained old tasks better than EWC, UPGD and Load Balancing Neurons. Silencing the units it marked cost about 80 points of accuracy, against about 6 for random units.

Our supervisor asked the natural next question: does it work beyond small fully connected networks? The only hint we had was discouraging. In a short two-task test inside x1, on a convolutional network (CNN), the full method forgot about as much as plain training (21.1 against 21.5 points), while EWC forgot about half as much.

Before writing the rules for a full study ([x5](https://github.com/NeuroPulse-Co/Excitability-CL/tree/main/studies/x5-cnn-use-trace)), we ran two quick tests to find out why. They used the first two tasks of Split CIFAR-100 (5 classes each), a reduced ResNet-18 in which each channel counts as a unit, and validation data only. Both are exploratory: no pass mark was fixed in advance, and neither is part of x5's verdict.

## Test 1: the use trace finds the right channels

After the first task, we switched off the 10% of channels in each layer that ranked highest by each importance measure, and measured how much the first task's accuracy dropped (means over 3 seeds):

| Channels switched off | Accuracy drop (points) |
|---|---|
| top 10% by Taylor importance | 35.9 |
| top 10% by activation | 34.0 |
| top 10% by the use trace | 31.1 |
| top 10% by Fisher information | 26.4 |
| random 10% | 17.9 |

Every measure beats random channels, and the differences between measures are within seed noise. So in a CNN the use trace does point at the channels a task depends on.

## Test 2: protecting those channels cuts forgetting, if enough are protected

Next, we froze the weights feeding the top-ranked channels while the network learned the second task, and measured how much of the first task it forgot. We also compared EWC, a standard method that protects individual weights (means over 5 seeds, 10 epochs per task):

| Setup | Forgetting of task 1 | Accuracy on task 2 |
|---|---|---|
| no protection | 15.6 | 83.0 |
| everything frozen (the floor) | 4.4 | 68.0 |
| EWC, best of four strengths | 7.5 | 76.2 |
| use trace, top 70% of channels frozen | **5.6** | **81.5** |
| random 70% of channels frozen | 9.0 | 83.2 |
| use trace, top 50% (incoming and outgoing weights) | 6.2 | 80.6 |

Protecting the top 70% of channels by use cut forgetting from 15.6 to 5.6 points, close to the floor, for a cost of 1.5 points on the new task. In this test that is a better trade than EWC. Choosing channels by use beat choosing them at random by about 3 to 5 points at most fractions.

## What we got wrong first

Our first version of test 2 kept separate batch-normalisation statistics for each task, and trained for 5 epochs. There, no choice of channels protected better than random, and we briefly concluded that protecting whole channels cannot work in a CNN. That was wrong. Each task's statistics were frozen while the weights kept moving, so the old statistics stopped matching the network and caused forgetting of their own. With shared statistics, the result above appears. We report both, because the first one nearly sent us in the wrong direction.

## What this does and does not show

It shows that, in a CNN, the use trace is a valid measure of which channels matter, and that protecting by it can work. It does not yet show that it works over a long sequence of tasks. Freezing 70% of the network after one task leaves little room for the next nineteen, so the real question is capacity. We also have not compared it with NPC (2020), the closest published method, on a CNN.

The full study, x5, now tests a soft version of the gate on 20 tasks, against SGD, EWC, SI, UPGD and NPC, and checks the result on fresh seeds and a held-out split. All the numbers above are in the [x5 lab log](https://github.com/NeuroPulse-Co/Excitability-CL/blob/main/studies/x5-cnn-use-trace/LOG.md), with the run records in the same folder.
