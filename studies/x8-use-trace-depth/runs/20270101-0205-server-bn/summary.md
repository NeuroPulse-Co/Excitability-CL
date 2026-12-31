# x8 design check: tasks against network

Mean ± SD over seeds; per task and layer, then mean within a seed. 'cross-validated top 6%': units ranked on odd training steps, their share measured on even steps and the reverse, averaged (noise cannot inflate it). 'even spread' is the top 6%'s share if every unit were used equally.


## During training (the use trace)

| measure | neurons (x1's network), permuted MNIST | neurons, Split CIFAR | channels (x7's network), permuted MNIST | channels, Split CIFAR | neurons + batch norm, permuted MNIST | neurons + batch norm, Split CIFAR |
|---|---|---|---|---|---|---|
| seeds | 3 | 3 | 3 | 3 | 3 | 3 |
| new-task accuracy (mean over tasks) | 0.934 ± 0.002 | 0.660 ± 0.008 | 0.957 ± 0.001 | 0.709 ± 0.010 | 0.965 ± 0.002 | 0.663 ± 0.009 |
| use trace, cross-validated top 6% share | 0.126 ± 0.001 | 0.137 ± 0.000 | 0.073 ± 0.000 | 0.076 ± 0.002 | 0.094 ± 0.000 | 0.097 ± 0.000 |
| use trace, top 6% share (as earlier checks) | 0.126 ± 0.001 | 0.137 ± 0.000 | 0.073 ± 0.000 | 0.076 ± 0.002 | 0.094 ± 0.000 | 0.098 ± 0.000 |
| even spread (reference) | 0.060 ± 0.000 | 0.060 ± 0.000 | 0.056 ± 0.000 | 0.056 ± 0.000 | 0.060 ± 0.000 | 0.060 ± 0.000 |
| share of units holding half of the use | 0.312 ± 0.001 | 0.312 ± 0.001 | 0.459 ± 0.001 | 0.451 ± 0.004 | 0.400 ± 0.000 | 0.392 ± 0.001 |
| share of units on < 10% or > 90% of the time | 0.600 ± 0.004 | 0.027 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| share of units on < 1% of the time | 0.033 ± 0.002 | 0.002 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Untrained network, same batches, no updates (built in)

| measure | neurons (x1's network), permuted MNIST | neurons, Split CIFAR | channels (x7's network), permuted MNIST | channels, Split CIFAR | neurons + batch norm, permuted MNIST | neurons + batch norm, Split CIFAR |
|---|---|---|---|---|---|---|
| seeds | 3 | 3 | 3 | 3 | 3 | 3 |
| use trace, cross-validated top 6% share | 0.149 ± 0.000 | 0.122 ± 0.001 | 0.068 ± 0.000 | 0.068 ± 0.001 | 0.092 ± 0.000 | 0.092 ± 0.000 |
| use trace, top 6% share (as earlier checks) | 0.150 ± 0.000 | 0.122 ± 0.001 | 0.068 ± 0.000 | 0.068 ± 0.001 | 0.092 ± 0.000 | 0.092 ± 0.000 |
| even spread (reference) | 0.060 ± 0.000 | 0.060 ± 0.000 | 0.056 ± 0.000 | 0.056 ± 0.000 | 0.060 ± 0.000 | 0.060 ± 0.000 |
| share of units holding half of the use | 0.264 ± 0.000 | 0.335 ± 0.001 | 0.466 ± 0.002 | 0.472 ± 0.003 | 0.404 ± 0.001 | 0.405 ± 0.000 |
| share of units on < 10% or > 90% of the time | 0.211 ± 0.005 | 0.049 ± 0.004 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| share of units on < 1% of the time | 0.016 ± 0.001 | 0.001 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

## Effects on the cross-validated top 6% share

| | trained | untrained (built in) | learned (trained − untrained) |
|---|---|---|---|
| neurons (x1's network), permuted MNIST | 0.126 | 0.149 | -0.023 |
| neurons, Split CIFAR | 0.137 | 0.122 | +0.015 |
| channels (x7's network), permuted MNIST | 0.073 | 0.068 | +0.004 |
| channels, Split CIFAR | 0.076 | 0.068 | +0.008 |
| neurons + batch norm, permuted MNIST | 0.094 | 0.092 | +0.002 |
| neurons + batch norm, Split CIFAR | 0.097 | 0.092 | +0.006 |

Batch-norm effect, cifar, trained (neurons − neurons with batch norm): +0.039; neurons − channels: +0.061; share of that gap closed: 0.65
Batch-norm effect, cifar, untrained (neurons − neurons with batch norm): +0.030; neurons − channels: +0.054; share of that gap closed: 0.55
Batch-norm effect, pmnist, trained (neurons − neurons with batch norm): +0.033; neurons − channels: +0.053; share of that gap closed: 0.61
Batch-norm effect, pmnist, untrained (neurons − neurons with batch norm): +0.058; neurons − channels: +0.081; share of that gap closed: 0.71

Task effect in the image network, trained (permuted MNIST − Split CIFAR): -0.003; learned part: -0.004
Network effect on Split CIFAR, trained (neurons − channels): +0.061; learned part: +0.007
Task effect in the neuron network, trained: -0.011; learned part: -0.038
