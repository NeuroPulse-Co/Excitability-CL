# x8 design check: use per channel and position

Seeds: [920, 930, 931, 932]. x7's network (width 20). Per task and unit layer, then mean over tasks and layers within a seed; mean ± SD over seeds. Every 'top 6%' share is cross-validated: items are ranked on one half of the training steps and their share is measured on the other half (both ways, averaged). An even spread gives the top 6%'s share of the items: 0.05 for 20 or 40 channels (1 or 2 channels), 0.0625 for 80 or 160, 0.06 for cells and positions.


## during training (the use trace's own setting)

| measure | all | stage 1 (32×32) | stage 2 (16×16) | stage 3 (8×8) | stage 4 (4×4) |
|---|---|---|---|---|---|
| whole channels (x7's level): top 6% share | 0.080 ± 0.001 | 0.070 ± 0.002 | 0.068 ± 0.002 | 0.083 ± 0.001 | 0.099 ± 0.001 |
| single channel-position cells: top 6% share | 0.142 ± 0.000 | 0.145 ± 0.002 | 0.141 ± 0.001 | 0.141 ± 0.002 | 0.138 ± 0.001 |
| cells, with the layer's shared spatial pattern divided out: top 6% share | 0.110 ± 0.001 | 0.095 ± 0.002 | 0.103 ± 0.001 | 0.116 ± 0.002 | 0.132 ± 0.000 |
| positions (the layer's shared spatial pattern): top 6% share | 0.112 ± 0.001 | 0.129 ± 0.002 | 0.120 ± 0.001 | 0.112 ± 0.002 | 0.083 ± 0.002 |
| channels ranked by their peak (top 10% of positions): top 6% share of peak | 0.082 ± 0.001 | 0.070 ± 0.001 | 0.072 ± 0.002 | 0.090 ± 0.002 | 0.101 ± 0.001 |
| channels ranked by their mean, same normalisation: top 6% share of mean | 0.079 ± 0.001 | 0.071 ± 0.003 | 0.068 ± 0.002 | 0.081 ± 0.001 | 0.098 ± 0.001 |
| a channel's own spatial pattern vs the layer's (distance, half A vs half B profile) | 0.106 ± 0.001 | 0.057 ± 0.003 | 0.081 ± 0.002 | 0.130 ± 0.004 | 0.170 ± 0.002 |
| noise floor: the same channel's two halves (distance) | 0.012 ± 0.000 | 0.014 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.000 | 0.008 ± 0.000 |
| own spatial pattern beyond noise (distance minus noise floor) | 0.095 ± 0.001 | 0.044 ± 0.003 | 0.068 ± 0.002 | 0.118 ± 0.004 | 0.161 ± 0.002 |

## end-of-task pass, trained network

| measure | all | stage 1 (32×32) | stage 2 (16×16) | stage 3 (8×8) | stage 4 (4×4) |
|---|---|---|---|---|---|
| whole channels (x7's level): top 6% share | 0.086 ± 0.001 | 0.072 ± 0.001 | 0.073 ± 0.002 | 0.092 ± 0.001 | 0.113 ± 0.002 |
| single channel-position cells: top 6% share | 0.150 ± 0.001 | 0.150 ± 0.003 | 0.147 ± 0.002 | 0.151 ± 0.002 | 0.151 ± 0.002 |
| cells, with the layer's shared spatial pattern divided out: top 6% share | 0.116 ± 0.000 | 0.096 ± 0.001 | 0.108 ± 0.002 | 0.123 ± 0.001 | 0.142 ± 0.002 |
| positions (the layer's shared spatial pattern): top 6% share | 0.114 ± 0.000 | 0.131 ± 0.002 | 0.121 ± 0.001 | 0.113 ± 0.002 | 0.084 ± 0.001 |
| channels ranked by their peak (top 10% of positions): top 6% share of peak | 0.085 ± 0.000 | 0.070 ± 0.001 | 0.074 ± 0.002 | 0.093 ± 0.001 | 0.108 ± 0.001 |
| channels ranked by their mean, same normalisation: top 6% share of mean | 0.085 ± 0.001 | 0.072 ± 0.002 | 0.072 ± 0.002 | 0.089 ± 0.001 | 0.111 ± 0.002 |
| a channel's own spatial pattern vs the layer's (distance, half A vs half B profile) | 0.117 ± 0.002 | 0.068 ± 0.004 | 0.092 ± 0.002 | 0.142 ± 0.002 | 0.179 ± 0.003 |
| noise floor: the same channel's two halves (distance) | 0.036 ± 0.000 | 0.040 ± 0.000 | 0.038 ± 0.000 | 0.036 ± 0.000 | 0.028 ± 0.000 |
| own spatial pattern beyond noise (distance minus noise floor) | 0.081 ± 0.002 | 0.027 ± 0.004 | 0.054 ± 0.002 | 0.106 ± 0.002 | 0.151 ± 0.004 |

## end-of-task pass, untrained network (architecture only)

| measure | all | stage 1 (32×32) | stage 2 (16×16) | stage 3 (8×8) | stage 4 (4×4) |
|---|---|---|---|---|---|
| whole channels (x7's level): top 6% share | 0.067 ± 0.001 | 0.058 ± 0.001 | 0.057 ± 0.001 | 0.069 ± 0.001 | 0.087 ± 0.001 |
| single channel-position cells: top 6% share | 0.106 ± 0.001 | 0.103 ± 0.001 | 0.102 ± 0.001 | 0.104 ± 0.001 | 0.114 ± 0.001 |
| cells, with the layer's shared spatial pattern divided out: top 6% share | 0.096 ± 0.001 | 0.084 ± 0.001 | 0.092 ± 0.001 | 0.096 ± 0.001 | 0.115 ± 0.001 |
| positions (the layer's shared spatial pattern): top 6% share | 0.088 ± 0.001 | 0.094 ± 0.002 | 0.092 ± 0.001 | 0.092 ± 0.001 | 0.073 ± 0.001 |
| channels ranked by their peak (top 10% of positions): top 6% share of peak | 0.073 ± 0.001 | 0.060 ± 0.000 | 0.063 ± 0.001 | 0.078 ± 0.001 | 0.094 ± 0.001 |
| channels ranked by their mean, same normalisation: top 6% share of mean | 0.067 ± 0.001 | 0.058 ± 0.001 | 0.057 ± 0.001 | 0.070 ± 0.001 | 0.087 ± 0.001 |
| a channel's own spatial pattern vs the layer's (distance, half A vs half B profile) | 0.084 ± 0.001 | 0.053 ± 0.001 | 0.066 ± 0.002 | 0.094 ± 0.001 | 0.133 ± 0.001 |
| noise floor: the same channel's two halves (distance) | 0.028 ± 0.000 | 0.028 ± 0.000 | 0.028 ± 0.000 | 0.028 ± 0.000 | 0.027 ± 0.000 |
| own spatial pattern beyond noise (distance minus noise floor) | 0.057 ± 0.001 | 0.025 ± 0.000 | 0.038 ± 0.002 | 0.066 ± 0.002 | 0.107 ± 0.000 |
