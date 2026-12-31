# x8 design check: the use trace's two parts and the batch-norm scale

Per task and unit layer, then mean over tasks and layers within a seed; mean ± SD over seeds. 'top 6%' is the share of the layer's total held by its top 6% of channels (an even spread gives 0.06; the use trace in x7: 0.079). 'half' is the share of channels holding half of the layer's use trace (even spread: 0.50).

- width 20: seeds [920, 930, 931, 932]
- width 40: seeds [930, 931, 932]
- width 80: seeds [930, 931, 932]

Control, x7 reproduction: max relative difference between this run's use trace and x7's saved one: seed 920: 0.00e+00 (limit 1e-3).

## All layers, by width

| measure | width 20 | width 40 | width 80 |
|---|---|---|---|
| new-task accuracy right after training (mean over tasks) | 0.713 ± 0.011 | 0.726 ± 0.010 | 0.740 ± 0.004 |
| use trace: coefficient of variation | 0.184 ± 0.005 | 0.173 ± 0.003 | 0.198 ± 0.012 |
| how often on: coefficient of variation | 0.088 ± 0.005 | 0.088 ± 0.005 | 0.112 ± 0.012 |
| how much the result depends on it: coefficient of variation | 0.166 ± 0.004 | 0.162 ± 0.002 | 0.178 ± 0.005 |
| batch-norm scale |γ|: coefficient of variation | 0.017 ± 0.001 | 0.010 ± 0.001 | 0.006 ± 0.000 |
| use trace: top 6% share | 0.079 ± 0.001 | 0.081 ± 0.000 | 0.088 ± 0.001 |
| use trace: share of channels holding half | 0.440 ± 0.001 | 0.439 ± 0.001 | 0.426 ± 0.004 |
| how often on: top 6% share | 0.064 ± 0.000 | 0.067 ± 0.000 | 0.073 ± 0.001 |
| dependence: top 6% share | 0.078 ± 0.001 | 0.080 ± 0.000 | 0.087 ± 0.001 |
| batch-norm scale: top 6% share | 0.058 ± 0.000 | 0.059 ± 0.000 | 0.062 ± 0.000 |
| how often on: mean | 0.535 ± 0.001 | 0.531 ± 0.001 | 0.528 ± 0.001 |
| how often on: SD across channels | 0.047 ± 0.003 | 0.046 ± 0.003 | 0.059 ± 0.006 |
| share of channels on < 10% or > 90% of the time | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Spearman, use trace vs how often on | 0.376 ± 0.028 | 0.361 ± 0.035 | 0.452 ± 0.056 |
| Spearman, use trace vs dependence | 0.791 ± 0.021 | 0.772 ± 0.024 | 0.735 ± 0.033 |
| Spearman, use trace vs batch-norm scale | 0.386 ± 0.030 | 0.314 ± 0.008 | 0.250 ± 0.015 |
| variance of log(how often on) | 0.009 ± 0.001 | 0.009 ± 0.001 | 0.015 ± 0.003 |
| variance of log(dependence) | 0.032 ± 0.001 | 0.031 ± 0.000 | 0.035 ± 0.001 |
| batch-norm shift β: mean | -0.002 ± 0.001 | -0.004 ± 0.000 | -0.003 ± 0.000 |
| share of channels with β < 0 | 0.609 ± 0.004 | 0.658 ± 0.004 | 0.715 ± 0.015 |

## Width 20: layers directly after batch norm against layers after the shortcut add

| measure | all layers | directly after batch norm | after the shortcut add |
|---|---|---|---|
| use trace: coefficient of variation | 0.184 ± 0.005 | 0.193 ± 0.006 | 0.173 ± 0.004 |
| how often on: coefficient of variation | 0.088 ± 0.005 | 0.094 ± 0.005 | 0.081 ± 0.005 |
| how much the result depends on it: coefficient of variation | 0.166 ± 0.004 | 0.171 ± 0.002 | 0.160 ± 0.006 |
| batch-norm scale |γ|: coefficient of variation | 0.017 ± 0.001 | 0.019 ± 0.001 | 0.014 ± 0.001 |
| use trace: top 6% share | 0.079 ± 0.001 | 0.080 ± 0.001 | 0.079 ± 0.001 |
| use trace: share of channels holding half | 0.440 ± 0.001 | 0.436 ± 0.002 | 0.446 ± 0.001 |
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

## Width 40: layers directly after batch norm against layers after the shortcut add

| measure | all layers | directly after batch norm | after the shortcut add |
|---|---|---|---|
| use trace: coefficient of variation | 0.173 ± 0.003 | 0.179 ± 0.004 | 0.166 ± 0.003 |
| how often on: coefficient of variation | 0.088 ± 0.005 | 0.092 ± 0.004 | 0.083 ± 0.006 |
| how much the result depends on it: coefficient of variation | 0.162 ± 0.002 | 0.165 ± 0.003 | 0.158 ± 0.001 |
| batch-norm scale |γ|: coefficient of variation | 0.010 ± 0.001 | 0.012 ± 0.001 | 0.007 ± 0.001 |
| use trace: top 6% share | 0.081 ± 0.000 | 0.081 ± 0.001 | 0.080 ± 0.000 |
| use trace: share of channels holding half | 0.439 ± 0.001 | 0.436 ± 0.002 | 0.442 ± 0.001 |
| how often on: top 6% share | 0.067 ± 0.000 | 0.067 ± 0.000 | 0.067 ± 0.001 |
| dependence: top 6% share | 0.080 ± 0.000 | 0.080 ± 0.001 | 0.080 ± 0.000 |
| batch-norm scale: top 6% share | 0.059 ± 0.000 | 0.059 ± 0.000 | 0.059 ± 0.000 |
| how often on: mean | 0.531 ± 0.001 | 0.493 ± 0.000 | 0.574 ± 0.002 |
| how often on: SD across channels | 0.046 ± 0.003 | 0.045 ± 0.002 | 0.048 ± 0.003 |
| share of channels on < 10% or > 90% of the time | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Spearman, use trace vs how often on | 0.361 ± 0.035 | 0.383 ± 0.028 | 0.337 ± 0.042 |
| Spearman, use trace vs dependence | 0.772 ± 0.024 | 0.780 ± 0.024 | 0.763 ± 0.025 |
| Spearman, use trace vs batch-norm scale | 0.314 ± 0.008 | 0.436 ± 0.004 | 0.176 ± 0.014 |
| variance of log(how often on) | 0.009 ± 0.001 | 0.009 ± 0.001 | 0.008 ± 0.001 |
| variance of log(dependence) | 0.031 ± 0.000 | 0.029 ± 0.001 | 0.033 ± 0.000 |
| batch-norm shift β: mean | -0.004 ± 0.000 | -0.002 ± 0.000 | -0.005 ± 0.000 |
| share of channels with β < 0 | 0.658 ± 0.004 | 0.657 ± 0.004 | 0.660 ± 0.003 |

## Width 80: layers directly after batch norm against layers after the shortcut add

| measure | all layers | directly after batch norm | after the shortcut add |
|---|---|---|---|
| use trace: coefficient of variation | 0.198 ± 0.012 | 0.205 ± 0.014 | 0.190 ± 0.009 |
| how often on: coefficient of variation | 0.112 ± 0.012 | 0.117 ± 0.013 | 0.107 ± 0.011 |
| how much the result depends on it: coefficient of variation | 0.178 ± 0.005 | 0.183 ± 0.011 | 0.172 ± 0.001 |
| batch-norm scale |γ|: coefficient of variation | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.004 ± 0.000 |
| use trace: top 6% share | 0.088 ± 0.001 | 0.089 ± 0.002 | 0.087 ± 0.001 |
| use trace: share of channels holding half | 0.426 ± 0.004 | 0.424 ± 0.004 | 0.429 ± 0.003 |
| how often on: top 6% share | 0.073 ± 0.001 | 0.073 ± 0.001 | 0.073 ± 0.001 |
| dependence: top 6% share | 0.087 ± 0.001 | 0.089 ± 0.002 | 0.085 ± 0.000 |
| batch-norm scale: top 6% share | 0.062 ± 0.000 | 0.062 ± 0.000 | 0.061 ± 0.000 |
| how often on: mean | 0.528 ± 0.001 | 0.488 ± 0.002 | 0.574 ± 0.001 |
| how often on: SD across channels | 0.059 ± 0.006 | 0.057 ± 0.006 | 0.062 ± 0.006 |
| share of channels on < 10% or > 90% of the time | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| Spearman, use trace vs how often on | 0.452 ± 0.056 | 0.475 ± 0.042 | 0.426 ± 0.072 |
| Spearman, use trace vs dependence | 0.735 ± 0.033 | 0.731 ± 0.032 | 0.739 ± 0.035 |
| Spearman, use trace vs batch-norm scale | 0.250 ± 0.015 | 0.371 ± 0.019 | 0.114 ± 0.012 |
| variance of log(how often on) | 0.015 ± 0.003 | 0.016 ± 0.004 | 0.013 ± 0.003 |
| variance of log(dependence) | 0.035 ± 0.001 | 0.034 ± 0.002 | 0.037 ± 0.000 |
| batch-norm shift β: mean | -0.003 ± 0.000 | -0.002 ± 0.001 | -0.005 ± 0.000 |
| share of channels with β < 0 | 0.715 ± 0.015 | 0.707 ± 0.021 | 0.724 ± 0.007 |
