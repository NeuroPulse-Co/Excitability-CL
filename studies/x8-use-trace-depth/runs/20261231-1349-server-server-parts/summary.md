# x8 design check: the use trace's two parts and the batch-norm scale

Seeds: [920, 930, 931, 932]. Per task and unit layer, then mean over tasks and layers within a seed; mean ± SD over seeds. 'top 6%' is the share of the layer's total held by its top 6% of channels (an even spread gives 0.06; the use trace in x7: 0.079).

Control, x7 reproduction: max relative difference between this run's use trace and x7's saved one: seed 920: 0.00e+00 (limit 1e-3).

| measure | all layers | directly after batch norm | after the shortcut add |
|---|---|---|---|
| use trace: coefficient of variation | 0.184 ± 0.005 | 0.193 ± 0.006 | 0.173 ± 0.004 |
| how often on: coefficient of variation | 0.088 ± 0.005 | 0.094 ± 0.005 | 0.081 ± 0.005 |
| how much the result depends on it: coefficient of variation | 0.166 ± 0.004 | 0.171 ± 0.002 | 0.160 ± 0.006 |
| batch-norm scale |γ|: coefficient of variation | 0.017 ± 0.001 | 0.019 ± 0.001 | 0.014 ± 0.001 |
| use trace: top 6% share | 0.079 ± 0.001 | 0.080 ± 0.001 | 0.079 ± 0.001 |
| how often on: top 6% share | 0.064 ± 0.000 | 0.065 ± 0.000 | 0.064 ± 0.001 |
| dependence: top 6% share | 0.078 ± 0.001 | 0.078 ± 0.000 | 0.078 ± 0.001 |
| batch-norm scale: top 6% share | 0.058 ± 0.000 | 0.058 ± 0.000 | 0.058 ± 0.000 |
| how often on: mean | 0.535 ± 0.001 | 0.496 ± 0.002 | 0.579 ± 0.003 |
| how often on: SD across channels | 0.047 ± 0.003 | 0.047 ± 0.003 | 0.047 ± 0.003 |
| share of channels on < 10% or > 90% of the time | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Spearman, use trace vs how often on | 0.376 ± 0.028 | 0.391 ± 0.031 | 0.359 ± 0.041 |
| Spearman, use trace vs dependence | 0.791 ± 0.021 | 0.798 ± 0.023 | 0.784 ± 0.022 |
| Spearman, use trace vs batch-norm scale | 0.386 ± 0.030 | 0.507 ± 0.023 | 0.251 ± 0.038 |
| variance of log(how often on) | 0.009 ± 0.001 | 0.010 ± 0.002 | 0.007 ± 0.001 |
| variance of log(dependence) | 0.032 ± 0.001 | 0.031 ± 0.001 | 0.033 ± 0.001 |
| batch-norm shift β: mean | -0.002 ± 0.001 | 0.000 ± 0.002 | -0.003 ± 0.001 |
| share of channels with β < 0 | 0.609 ± 0.004 | 0.609 ± 0.013 | 0.608 ± 0.018 |
