"""Score x1 Part A against the pre-registered criteria A1–A4 (seeds 42–46).

    python experiments/x1_analyse.py --runs OUT/confirm --out results/

Writes partA_runs.csv (one row per method x seed), partA_checks.csv and
partA_verdict.json. Part B (B1, B2) is added when its runner exists.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.metrics import paired_ci  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)


def load(runs: Path) -> dict:
    res = {}
    for f in runs.glob("*_chosen_s*.json"):
        r = json.loads(f.read_text())
        res[(r["method"], r["seed"])] = r
    return res


def series(res, method, key):
    missing = [s for s in SEEDS if (method, s) not in res]
    if missing:
        raise SystemExit(f"missing runs for {method}: seeds {missing}")
    return [res[(method, s)][key] for s in SEEDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = load(Path(a.runs))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "partA_runs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "seed", "P", "R", "split"])
        for (m, s), r in sorted(res.items()):
            w.writerow([m, s, round(r["P"], 3), round(r["R"], 3), "val"])

    mean = lambda v: sum(v) / len(v)  # noqa: E731
    P = {m: series(res, m, "P") for m in ("exc", "lbn", "cbp")}
    R = {m: series(res, m, "R") for m in ("exc", "lbn", "upgd", "exc_no_trace")}
    checks = []

    best_p = max(mean(P["lbn"]), mean(P["cbp"]))
    a1 = mean(P["exc"]) >= best_p - 1.0
    checks.append({"check": "A1", "pass": a1, "value": mean(P["exc"]), "threshold": best_p - 1.0,
                   "detail": f"P exc {mean(P['exc']):.2f} vs max(lbn {mean(P['lbn']):.2f}, cbp {mean(P['cbp']):.2f}) - 1"})

    a2 = True
    for other in ("lbn", "upgd"):
        ci = paired_ci(R["exc"], R[other])
        ok = ci["lo"] > 0
        a2 &= ok
        checks.append({"check": f"A2 vs {other}", "pass": ok, "value": ci["mean"], "threshold": 0.0,
                       "detail": f"R diff {ci['mean']:.2f} [{ci['lo']:.2f}, {ci['hi']:.2f}]"})

    ci = paired_ci(R["exc"], R["exc_no_trace"])
    a3 = ci["lo"] > 0
    checks.append({"check": "A3", "pass": a3, "value": ci["mean"], "threshold": 0.0,
                   "detail": f"R exc - no_trace {ci['mean']:.2f} [{ci['lo']:.2f}, {ci['hi']:.2f}]"})

    les = [res[("exc", s)]["lesion"] for s in SEEDS]
    a4 = all(l is not None and l["pass"] for l in les)
    checks.append({"check": "A4", "pass": a4, "value": mean([l["drop_top"] - l["drop_random"] for l in les]),
                   "threshold": 0.0,
                   "detail": "; ".join(f"s{s}: top {l['drop_top']:.2f} vs random {l['drop_random']:.2f}"
                                       for s, l in zip(SEEDS, les))})

    with open(out / "partA_checks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["check", "pass", "value", "threshold", "detail"])
        w.writeheader()
        w.writerows(checks)
    verdict = {"A1": a1, "A2": a2, "A3": a3, "A4": a4, "partA_pass": a1 and a2 and a3}
    (out / "partA_verdict.json").write_text(json.dumps(verdict, indent=2))
    for c in checks:
        print(f"{c['check']:10s} {'PASS' if c['pass'] else 'FAIL'}  {c['detail']}")
    print(verdict)


if __name__ == "__main__":
    main()
