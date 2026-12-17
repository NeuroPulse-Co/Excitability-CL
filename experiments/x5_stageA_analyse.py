"""Score x5 stage A against the pre-registered checks A1 and A2 (study.yaml).

    python experiments/x5_stageA_analyse.py --runs DIR [--out DIR]

A1: per (pair, seed, budget), Spearman rho between lesion damage and protection over the 26 sets; averaged over
budgets and pairs per seed; t-distribution 95% CI over seeds; STRONG / PARTIAL / ABSENT against 0.3.
A2: at b = 30%, per non-oracle measure, protection of its top set minus mean protection of the random sets,
averaged over pairs per seed; one-sided paired t-test; Holm over the five measures at alpha 0.05.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

NON_ORACLE = ("use", "taylor", "act", "fisher", "magnitude")
A1_LINE, ALPHA, A2_BUDGET = 0.3, 0.05, 0.30


def t_ci(v):
    v = np.asarray(v, float)
    m, n = v.mean(), len(v)
    if n < 2:
        return m, (float("nan"), float("nan"))
    h = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
    return float(m), (float(m - h), float(m + h))


def holm(pvals: dict[str, float], alpha=ALPHA):
    order = sorted(pvals, key=pvals.get)
    passed, k = {}, len(order)
    stop = False
    for i, name in enumerate(order):
        ok = (not stop) and pvals[name] <= alpha / (k - i)
        passed[name] = ok
        stop = stop or not ok
    return passed


def score(files):
    runs = [json.loads(Path(f).read_text()) for f in files]
    seeds = sorted({r["seed"] for r in runs})
    rho_seed = defaultdict(list)
    diff = {m: defaultdict(list) for m in NON_ORACLE}
    leak_all = []
    for r in runs:
        leak_all.append(r["all"]["forgetting"])
        by_b = defaultdict(list)
        for s in r["sets"]:
            by_b[s["budget"]].append(s)
        for b, rows in by_b.items():
            les = [x["lesion"] for x in rows]
            pro = [x["protection"] for x in rows]
            rho = stats.spearmanr(les, pro)[0]
            rho_seed[r["seed"]].append(0.0 if np.isnan(rho) else rho)
        rows = by_b[A2_BUDGET]
        rnd = np.mean([x["protection"] for x in rows if x["kind"] == "random"])
        for m in NON_ORACLE:
            top = [x["protection"] for x in rows if x["kind"] == m]
            diff[m][r["seed"]].append(top[0] - rnd)
    rho_per_seed = [float(np.mean(rho_seed[s])) for s in seeds]
    a1_mean, a1_ci = t_ci(rho_per_seed)
    a1 = "STRONG" if a1_ci[0] > A1_LINE else "ABSENT" if a1_ci[1] < A1_LINE else "PARTIAL"
    a2 = {}
    pvals = {}
    for m in NON_ORACLE:
        v = [float(np.mean(diff[m][s])) for s in seeds]
        mean, ci = t_ci(v)
        p = float(stats.ttest_1samp(v, 0.0, alternative="greater").pvalue) if len(v) > 1 else 1.0
        a2[m] = {"mean_diff": mean, "ci95": ci, "p_one_sided": p}
        pvals[m] = p
    surv = holm(pvals)
    for m in NON_ORACLE:
        a2[m]["holm_pass"] = surv[m]
    a2_pass = any(surv.values())
    ranked = sorted(NON_ORACLE, key=lambda m: a2[m]["mean_diff"], reverse=True)
    survivors = [m for m in ranked if surv[m]]
    carry = (survivors + [m for m in ranked if m not in survivors])[:2] if a2_pass else []
    return {
        "n_files": len(runs), "seeds": seeds,
        "leak_check_all_forgetting_max_abs": float(np.max(np.abs(leak_all))),
        "A1": {"rho_per_seed": rho_per_seed, "mean": a1_mean, "ci95": a1_ci, "result": a1},
        "A2": {"per_measure": a2, "pass": a2_pass, "carry_to_stage_B": carry},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    files = sorted(Path(a.runs).glob("stageA_p*_s*.json"))
    res = score(files)
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "stageA_checks.json").write_text(txt)


if __name__ == "__main__":
    main()
