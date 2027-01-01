# x8 design check: channels against directions

Seeds: 3; new-task accuracy 0.700 ± 0.007. Mean ± SD over seeds of the mean over tasks and layers. Held out: ordering fitted on one half of the images, activity measured on the other, both ways. 'Activity' is the layer output's second moment (uncentred) or covariance (centred).

| measure | trained, uncentred | untrained, uncentred | trained, centred | untrained, centred |
|---|---|---|---|---|
| channels: top 6% share of held-out activity | 0.075 ± 0.001 | 0.073 ± 0.001 | 0.080 ± 0.001 | 0.080 ± 0.001 |
| directions: top 6% share of held-out activity | 0.493 ± 0.002 | 0.454 ± 0.008 | 0.325 ± 0.005 | 0.260 ± 0.018 |
| even spread (reference) | 0.056 ± 0.000 | 0.056 ± 0.000 | 0.056 ± 0.000 | 0.056 ± 0.000 |
| channels: share of dimensions for 90% of activity | 0.880 ± 0.003 | 0.884 ± 0.004 | 0.870 ± 0.003 | 0.871 ± 0.005 |
| directions: share of dimensions for 90% of activity | 0.502 ± 0.008 | 0.645 ± 0.015 | 0.607 ± 0.009 | 0.734 ± 0.015 |
| channels: share of dimensions for 97% of activity | 0.971 ± 0.001 | 0.976 ± 0.002 | 0.966 ± 0.002 | 0.968 ± 0.004 |
| directions: share of dimensions for 97% of activity | 0.787 ± 0.007 | 0.865 ± 0.008 | 0.843 ± 0.005 | 0.903 ± 0.007 |

## Directions − channels, top 6% share of held-out activity

- trained, uncentred: +0.418 ± 0.001
- untrained, uncentred: +0.381 ± 0.007
- trained, centred: +0.245 ± 0.003
- untrained, centred: +0.179 ± 0.017

## GPM-style memory: share of each layer's space filled after task t (mean over layers and seeds)

| | after task 1 | after task 2 | after task 4 | after task 8 | after task 16 | layers ≥ 95% full by task 8 |
|---|---|---|---|---|---|---|
| trained, threshold 0.90 | 0.46 | 0.57 | 0.66 | 0.71 | 0.76 | 0.00 |
| trained, threshold 0.97 | 0.76 | 0.84 | 0.89 | 0.92 | 0.94 | 0.12 |
| untrained, threshold 0.90 | 0.64 | 0.66 | 0.66 | 0.66 | 0.66 | 0.00 |
| untrained, threshold 0.97 | 0.86 | 0.87 | 0.87 | 0.87 | 0.88 | 0.00 |
