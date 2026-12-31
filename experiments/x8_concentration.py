"""x8 design check, no GPU: how concentrated is each task's use trace, and what would the coverage rule do?

Reads x7's Part A arrays (plain SGD stream, per-task use traces; `run_sgd_none_partA_*.pt`, git-ignored, copied from
the server) and, per task and residual group, scores channels exactly as x7's BudgetIso does (sum over the group's
layers of score / layer mean). Reports:
  1. concentration: the share of a group's channels that hold 50% and 90% of the task's use;
  2. a replay of x8's coverage rule on these traces: per task, channels already owned count first, then free channels
     are added from the highest score down until a share c of the group's total is held; channels added per task and
     the final share owned, for c in 0.3..0.9 (and x7's fixed budgets as a check);
  3. how use relates to activation and to the untrained use trace (within-task Spearman).
This is a guide for the design only: under isolation the traces would differ, since tasks train on fewer channels.

Usage: python experiments/x8_concentration.py <x7 run dir> [<x7 run dir> ...] > out.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl import x5b, x7  # noqa: E402

CS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
FIXED = {"tight 0.03": 0.03, "middle 0.045": 0.045, "even 0.06": 0.06}


def group_scores(per_layer, groups):
    out = []
    for g in groups:
        out.append(sum(per_layer[i] / (per_layer[i].mean() + 1e-12) for i in g))
    return out


def n_for(s: np.ndarray, frac: float) -> int:
    v = np.sort(s)[::-1]
    cum = np.cumsum(v) / v.sum()
    return int(np.searchsorted(cum, frac) + 1)


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def coverage(task_scores, c: float):
    """task_scores[t][g] -> array. Returns added[t][g] and final owned share."""
    n_g = len(task_scores[0])
    sizes = [len(task_scores[0][g]) for g in range(n_g)]
    owned = [np.zeros(sizes[g], bool) for g in range(n_g)]
    added = []
    for ts in task_scores:
        row = []
        for g, s in enumerate(ts):
            total = s.sum()
            have = s[owned[g]].sum()
            k = 0
            if have < c * total:
                free = np.where(~owned[g])[0]
                order = free[np.argsort(-s[free])]
                for ch in order:
                    owned[g][ch] = True
                    have += s[ch]
                    k += 1
                    if have >= c * total:
                        break
            row.append(k)
        added.append(row)
    return np.array(added), sum(o.sum() for o in owned) / sum(sizes)


def fixed(task_scores, budget: float):
    sizes = [len(s) for s in task_scores[0]]
    free = list(sizes)
    added = []
    for _ in task_scores:
        row = []
        for g in range(len(sizes)):
            k = x7.group_k(sizes[g], free[g], budget)
            free[g] -= k
            row.append(k)
        added.append(row)
    return np.array(added), 1 - sum(free) / sum(sizes)


def main(dirs):
    groups = x5b.residual_groups(x7.make_model())
    files = sorted(f for d in dirs for f in Path(d).glob("run_sgd_none_partA_*.pt"))
    if not files:
        sys.exit("no Part A arrays found")
    sizes = None
    conc = {50: [], 90: []}          # [seed][task][group] share of channels
    cov = {c: {"final": [], "added": []} for c in CS}
    fix = {k: {"final": [], "added": []} for k in FIXED}
    rho_act, rho_untr = [], []
    for f in files:
        A = torch.load(f, weights_only=False)
        use = [[t.numpy().astype(float) for t in task] for task in A["need"]]
        act = [[t.numpy().astype(float) for t in task] for task in A["act"]]
        ts = [group_scores(u, groups) for u in use]
        ta = [group_scores(a, groups) for a in act]
        sizes = [len(s) for s in ts[0]]
        for q in (50, 90):
            conc[q].append([[n_for(s, q / 100) / len(s) for s in task] for task in ts])
        for c in CS:
            a, fin = coverage(ts, c)
            cov[c]["final"].append(fin); cov[c]["added"].append(a)
        for k, b in FIXED.items():
            a, fin = fixed(ts, b)
            fix[k]["final"].append(fin); fix[k]["added"].append(a)
        rho_act.append(np.mean([np.mean([spearman(s, a) for s, a in zip(su, sa)]) for su, sa in zip(ts, ta)]))
        if "a5" in A:
            r = []
            for q, rec in A["a5"].items():
                un = group_scores([t.numpy().astype(float) for t in rec["untrained_need"]], groups)
                r.append(np.mean([spearman(s, u) for s, u in zip(ts[q], un)]))
            rho_untr.append(np.mean(r))
    n_seeds = len(files)
    total = sum(sizes)
    P = print
    P(f"# x8 design check: concentration of the use trace (x7 Part A, plain SGD, {n_seeds} seeds)\n")
    P(f"Groups: {len(sizes)} residual groups, sizes {sizes} ({total} owned units in all). Mean ± SD over seeds.\n")

    P("## 1. Concentration: share of a group's channels holding 50% / 90% of a task's use\n")
    P("| group (size) | 50%: mean over tasks | 90%: mean over tasks | 90%: range over tasks (seed means) |")
    P("|---|---|---|---|")
    c50 = np.array(conc[50]); c90 = np.array(conc[90])      # seed, task, group
    for g, sz in enumerate(sizes):
        m50 = c50[:, :, g].mean(1); m90 = c90[:, :, g].mean(1)
        lo = c90[:, :, g].min(1).mean(); hi = c90[:, :, g].max(1).mean()
        P(f"| {g} ({sz}) | {m50.mean():.2f} ± {m50.std():.2f} | {m90.mean():.2f} ± {m90.std():.2f} | {lo:.2f}–{hi:.2f} |")
    w = np.array(sizes) / total
    P(f"\nWeighted by group size: 50% of use sits in {(c50.mean((0, 1)) * w).sum():.2f} of channels, 90% in "
      f"{(c90.mean((0, 1)) * w).sum():.2f}.")
    P("By stream position (weighted share holding 90%): " + ", ".join(
        f"tasks {a + 1}–{b}: {(c90[:, a:b, :].mean((0, 1)) * w).sum():.2f}" for a, b in ((0, 4), (4, 8), (8, 12), (12, 16))))

    P("\n## 2. Replay of the coverage rule (owned channels count first)\n")
    P("| rule | final share owned | channels added per task: tasks 1–4 | 5–8 | 9–12 | 13–16 | SD across tasks (within seed) | tasks adding nothing |")
    P("|---|---|---|---|---|---|---|---|")

    def row(name, d):
        fin = np.array(d["final"]); ad = np.array(d["added"]).sum(2)          # seed, task
        q = [ad[:, a:b].mean() for a, b in ((0, 4), (4, 8), (8, 12), (12, 16))]
        sd = ad.std(1).mean(); zero = (ad == 0).mean()
        P(f"| {name} | {fin.mean():.3f} ± {fin.std():.3f} | " + " | ".join(f"{x:.1f}" for x in q)
          + f" | {sd:.1f} | {zero:.2f} |")
    for k in FIXED:
        row(f"fixed {k}", fix[k])
    for c in CS:
        row(f"coverage c = {c}", cov[c])
    P(f"\n(Total {total} units; a fixed budget of 0.06 adds about {np.array(fix['even 0.06']['added']).sum(2)[:, 0].mean():.0f} per task.)")
    P("\nTargets for x8's three levels: final share 0.48, 0.72, 0.96. Closest c: " + ", ".join(
        f"{t}: c = {min(CS, key=lambda c: abs(np.mean(cov[c]['final']) - t))} "
        f"({np.mean(cov[min(CS, key=lambda c: abs(np.mean(cov[c]['final']) - t))]['final']):.3f})" for t in (0.48, 0.72, 0.96)))

    P("\n## 3. How use relates to other scores (within-task Spearman over a group's channels, mean over groups and tasks)\n")
    P(f"- use against activation: {np.mean(rho_act):.2f} ± {np.std(rho_act):.2f}")
    if rho_untr:
        P(f"- use against the untrained network's use (tasks 1, 4, 8): {np.mean(rho_untr):.2f} ± {np.std(rho_untr):.2f}")


if __name__ == "__main__":
    main(sys.argv[1:])
