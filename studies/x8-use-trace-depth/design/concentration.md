# x8 design check: concentration of the use trace (x7 Part A, plain SGD, 15 seeds)

Groups: 12 residual groups, sizes [20, 20, 20, 40, 40, 40, 80, 80, 80, 160, 160, 160] (900 owned units in all). Mean ± SD over seeds.

## 1. Concentration: share of a group's channels holding 50% / 90% of a task's use

| group (size) | 50%: mean over tasks | 90%: mean over tasks | 90%: range over tasks (seed means) |
|---|---|---|---|
| 0 (20) | 0.46 ± 0.01 | 0.90 ± 0.00 | 0.90–0.90 |
| 1 (20) | 0.44 ± 0.01 | 0.89 ± 0.01 | 0.85–0.90 |
| 2 (20) | 0.45 ± 0.01 | 0.90 ± 0.01 | 0.88–0.90 |
| 3 (40) | 0.45 ± 0.01 | 0.88 ± 0.00 | 0.87–0.89 |
| 4 (40) | 0.47 ± 0.01 | 0.90 ± 0.00 | 0.88–0.90 |
| 5 (40) | 0.45 ± 0.01 | 0.88 ± 0.01 | 0.87–0.90 |
| 6 (80) | 0.45 ± 0.01 | 0.88 ± 0.00 | 0.87–0.89 |
| 7 (80) | 0.46 ± 0.00 | 0.89 ± 0.00 | 0.88–0.89 |
| 8 (80) | 0.45 ± 0.00 | 0.88 ± 0.00 | 0.87–0.89 |
| 9 (160) | 0.43 ± 0.00 | 0.87 ± 0.00 | 0.86–0.87 |
| 10 (160) | 0.40 ± 0.00 | 0.85 ± 0.00 | 0.84–0.86 |
| 11 (160) | 0.40 ± 0.00 | 0.85 ± 0.00 | 0.84–0.86 |

Weighted by group size: 50% of use sits in 0.43 of channels, 90% in 0.87.
By stream position (weighted share holding 90%): tasks 1–4: 0.87, tasks 5–8: 0.87, tasks 9–12: 0.87, tasks 13–16: 0.87

## 2. Replay of the coverage rule (owned channels count first)

| rule | final share owned | channels added per task: tasks 1–4 | 5–8 | 9–12 | 13–16 | SD across tasks (within seed) | tasks adding nothing |
|---|---|---|---|---|---|---|---|
| fixed tight 0.03 | 0.480 ± 0.000 | 27.0 | 27.0 | 27.0 | 27.0 | 0.0 | 0.00 |
| fixed middle 0.045 | 0.747 ± 0.000 | 42.0 | 42.0 | 42.0 | 42.0 | 0.0 | 0.00 |
| fixed even 0.06 | 0.960 ± 0.000 | 54.0 | 54.0 | 54.0 | 54.0 | 0.0 | 0.00 |
| coverage c = 0.3 | 0.306 ± 0.002 | 64.8 | 2.1 | 1.1 | 0.7 | 53.6 | 0.27 |
| coverage c = 0.4 | 0.405 ± 0.003 | 86.7 | 2.4 | 1.4 | 0.8 | 73.1 | 0.24 |
| coverage c = 0.5 | 0.505 ± 0.002 | 109.2 | 2.3 | 1.3 | 0.9 | 93.7 | 0.22 |
| coverage c = 0.6 | 0.606 ± 0.002 | 131.8 | 2.4 | 1.3 | 0.8 | 115.5 | 0.25 |
| coverage c = 0.7 | 0.707 ± 0.003 | 154.6 | 2.5 | 1.2 | 0.7 | 138.3 | 0.23 |
| coverage c = 0.8 | 0.808 ± 0.002 | 178.2 | 1.8 | 0.9 | 0.7 | 162.7 | 0.28 |
| coverage c = 0.9 | 0.909 ± 0.002 | 202.1 | 1.3 | 0.8 | 0.3 | 189.1 | 0.37 |

(Total 900 units; a fixed budget of 0.06 adds about 54 per task.)

Targets for x8's three levels: final share 0.48, 0.72, 0.96. Closest c: 0.48: c = 0.5 (0.505), 0.72: c = 0.7 (0.707), 0.96: c = 0.9 (0.909)

## 3. How use relates to other scores (within-task Spearman over a group's channels, mean over groups and tasks)

- use against activation: 0.30 ± 0.02
- use against the untrained network's use (tasks 1, 4, 8): 0.31 ± 0.02

## 4. Share of a task's use held by its top channels (same data)

- top 3% of a group's channels hold 0.048 of the task's use (uniform: 0.030);
- top 6%: 0.079 (uniform: 0.060); top 10%: 0.134 (uniform: 0.100);
- within a group the coefficient of variation is 0.18, and the top channel scores 1.50 times the mean.

Reproduce: `python experiments/x8_concentration.py studies/x7-what-to-protect/runs/20261228-2003-server-explore studies/x7-what-to-protect/runs/20261229-0232-server-confirm`
(needs the git-ignored Part A `.pt` arrays copied from the server). Section 4 was computed inline with the same group scores.
