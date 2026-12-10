"""Score x2-unit-cascade against its pre-registered checks C1-C4 (seeds 42-46).

    python experiments/x2_analyse.py --runs OUT/confirm --out results/

Writes x2_runs.csv (method x seed), x2_checks.csv, x2_age_curve.csv (exploratory)
and x2_verdict.json. The verdict rules are those of study.yaml; they cover every outcome.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.metrics import paired_ci  # noqa: E402
from exccl.x2_methods import METHODS_X2  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
AGE_BINS = [(0, 0), (1, 9), (10, 39), (40, 79), (80, 119), (120, 159), (160, 199)]


def load(runs: Path) -> dict:
    return {(r["method"], r["seed"]): r for r in (json.loads(f.read_text()) for f in runs.glob("*_chosen_s*.json"))}


def series(res, method, key):
    missing = [s for s in SEEDS if (method, s) not in res]
    if missing:
        raise SystemExit(f"missing runs for {method}: seeds {missing}")
    return [res[(method, s)][key] for s in SEEDS]


def verdict(c1: bool, c2: bool, c3: bool, c4: bool) -> dict:
    if c1 and c2:
        out = ("GO", "closed-positive") if c3 else ("NARROW", "closed-inconclusive")
    else:
        out = ("NO-GO", "closed-negative")
    return {"verdict": out[0], "status": out[1], "mechanism_claim_allowed": c4}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = load(Path(a.runs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "x2_runs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "seed", "P", "R", "tasks_done", "split"])
        for (m, s), r in sorted(res.items()):
            w.writerow([m, s, round(r["P"], 3), round(r["R"], 3), r["tasks_done"], "val"])

    P = {m: series(res, m, "P") for m in ("exc_cascade", "exc_nodecay")}
    R = {m: series(res, m, "R") for m in ("exc_cascade", "exc_nodecay", "exc_exp", "npc")}
    c1 = paired_ci(P["exc_cascade"], P["exc_nodecay"])
    c2 = paired_ci(R["exc_cascade"], R["exc_nodecay"])
    c3e = paired_ci(R["exc_cascade"], R["exc_exp"])
    c3n = paired_ci(R["exc_cascade"], R["npc"])
    les = series(res, "exc_cascade", "lesion")
    checks = [
        ("C1 release: P cascade - nodecay", c1["lo"] > 0, c1),
        ("C2 retention kept: R cascade - nodecay (lower bound > -1.0)", c2["lo"] > -1.0, c2),
        ("C3a R cascade - exc_exp", c3e["lo"] > 0, c3e),
        ("C3b R cascade - npc", c3n["lo"] > 0, c3n),
    ]
    p1, p2, p3 = checks[0][1], checks[1][1], checks[2][1] and checks[3][1]
    p4 = all(l is not None and l["pass"] for l in les)
    with open(out / "x2_checks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["check", "pass", "mean", "lo", "hi", "n"])
        for name, ok, ci in checks:
            w.writerow([name, ok, round(ci["mean"], 3), round(ci["lo"], 3), round(ci["hi"], 3), ci["n"]])
        w.writerow(["C4 lesion at task 100, every seed", p4,
                    round(float(np.mean([l["drop_top"] for l in les])), 3),
                    round(float(np.mean([l["drop_random"] for l in les])), 3), "", len(les)])

    with open(out / "x2_age_curve.csv", "w", newline="") as fh:  # exploratory
        w = csv.writer(fh)
        w.writerow(["method", "age_from", "age_to", "final_acc", "n_seeds", "split"])
        for m in METHODS_X2:
            runs = [res[(m, s)] for s in SEEDS if (m, s) in res]
            if not runs:
                continue
            final = np.mean([r["final"] + [0.0] * (r["tasks"] - len(r["final"])) for r in runs], 0)
            age = len(final) - 1 - np.arange(len(final))
            for lo, hi in AGE_BINS:
                w.writerow([m, lo, hi, round(float(final[(age >= lo) & (age <= hi)].mean()), 2), len(runs), "val"])

    v = {"C1": p1, "C2": p2, "C3": p3, "C4": p4, **verdict(p1, p2, p3, p4)}
    (out / "x2_verdict.json").write_text(json.dumps(v, indent=2))
    print(json.dumps(v, indent=2))


if __name__ == "__main__":
    main()
