# x8 design check: tasks against network

Mean ± SD over seeds; per task and layer, then mean within a seed. 'cross-validated top 6%': units ranked on odd training steps, their share measured on even steps and the reverse, averaged (noise cannot inflate it). 'even spread' is the top 6%'s share if every unit were used equally.


## During training (the use trace)

| measure | neurons (x1's network), permuted MNIST | neurons, Split CIFAR | channels (x7's network), permuted MNIST | channels, Split CIFAR |
|---|---|---|---|---|
| seeds | 3 | 3 | 3 | 3 |
| new-task accuracy (mean over tasks) | 0.934 ± 0.002 | 0.660 ± 0.008 | 0.957 ± 0.001 | 0.709 ± 0.010 |
| use trace, cross-validated top 6% share | 0.126 ± 0.001 | 0.137 ± 0.000 | 0.073 ± 0.000 | 0.076 ± 0.002 |
| use trace, top 6% share (as earlier checks) | 0.126 ± 0.001 | 0.137 ± 0.000 | 0.073 ± 0.000 | 0.076 ± 0.002 |
| even spread (reference) | 0.060 ± 0.000 | 0.060 ± 0.000 | 0.056 ± 0.000 | 0.056 ± 0.000 |
| share of units holding half of the use | 0.312 ± 0.001 | 0.312 ± 0.001 | 0.459 ± 0.001 | 0.451 ± 0.004 |
| share of units on < 10% or > 90% of the time | 0.600 ± 0.004 | 0.027 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| share of units on < 1% of the time | 0.033 ± 0.002 | 0.002 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Untrained network, same batches, no updates (built in)

| measure | neurons (x1's network), permuted MNIST | neurons, Split CIFAR | channels (x7's network), permuted MNIST | channels, Split CIFAR |
|---|---|---|---|---|
| seeds | 3 | 3 | 3 | 3 |
| use trace, cross-validated top 6% share | 0.149 ± 0.000 | 0.122 ± 0.001 | 0.068 ± 0.000 | 0.068 ± 0.001 |
| use trace, top 6% share (as earlier checks) | 0.150 ± 0.000 | 0.122 ± 0.001 | 0.068 ± 0.000 | 0.068 ± 0.001 |
| even spread (reference) | 0.060 ± 0.000 | 0.060 ± 0.000 | 0.056 ± 0.000 | 0.056 ± 0.000 |
| share of units holding half of the use | 0.264 ± 0.000 | 0.335 ± 0.001 | 0.466 ± 0.002 | 0.472 ± 0.003 |
| share of units on < 10% or > 90% of the time | 0.211 ± 0.005 | 0.049 ± 0.004 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| share of units on < 1% of the time | 0.016 ± 0.001 | 0.001 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Effects on the cross-validated top 6% share

| | trained | untrained (built in) | learned (trained − untrained) |
|---|---|---|---|
| neurons (x1's network), permuted MNIST | 0.126 | 0.149 | -0.023 |
| neurons, Split CIFAR | 0.137 | 0.122 | +0.015 |
| channels (x7's network), permuted MNIST | 0.073 | 0.068 | +0.004 |
| channels, Split CIFAR | 0.076 | 0.068 | +0.008 |

Task effect in the image network, trained (permuted MNIST − Split CIFAR): -0.003; learned part: -0.004
Network effect on Split CIFAR, trained (neurons − channels): +0.061; learned part: +0.007
Task effect in the neuron network, trained: -0.011; learned part: -0.038
