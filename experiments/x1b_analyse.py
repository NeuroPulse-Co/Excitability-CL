"""Score x1 Part B against the pre-registered criteria B1 and B2 (seeds 42–46).

B1: on the 4 related pairs (20 pair-seed values), EXC's forward transfer exceeds
    both exc_no_boost and exc_random_boost; 95% CIs of the paired differences
    exclude zero.
B2: on the 4 unrelated pairs, EXC's forgetting minus exc_no_boost's has a 95% CI
    upper end below 1.0 point.

    python experiments/x1b_analyse.py --runs OUT/confirm --out results/
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.metrics import paired_ci  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
RELATED, UNRELATED = range(0, 4), range(4, 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    pat = re.compile(r"(.+)_chosen_s(\d+)_p(\d)$")
    for f in Path(a.runs).glob("*.json"):
        m = pat.match(f.stem)
        if m:
            res[(m[1], int(m[2]), int(m[3]))] = json.loads(f.read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "partB_runs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "seed", "pair", "kind", "first_before", "first_after", "forgetting", "second",
                    "second_scratch", "fwt", "split"])
        for (m, s, p), r in sorted(res.items()):
            w.writerow([m, s, p, r["kind"], r["first_before"], r["first_after"], r["forgetting"], r["second"],
                        r.get("second_scratch"), r.get("fwt"), "val"])

    def vals(method, pairs, key):
        keys = [(method, s, p) for p in pairs for s in SEEDS]
        missing = [k for k in keys if k not in res or key not in res[k]]
        if missing:
            raise SystemExit(f"missing {key} for {missing[:3]}... ({len(missing)})")
        return [res[k][key] for k in keys]

    checks = []
    b1 = True
    for other in ("exc_no_boost", "exc_random_boost"):
        ci = paired_ci(vals("exc", RELATED, "fwt"), vals(other, RELATED, "fwt"))
        ok = ci["lo"] > 0
        b1 &= ok
        checks.append({"check": f"B1 vs {other}", "pass": ok, "value": ci["mean"],
                       "detail": f"FWT diff {ci['mean']:.2f} [{ci['lo']:.2f}, {ci['hi']:.2f}] n={ci['n']}"})
    ci = paired_ci(vals("exc", UNRELATED, "forgetting"), vals("exc_no_boost", UNRELATED, "forgetting"))
    b2 = ci["hi"] < 1.0
    checks.append({"check": "B2", "pass": b2, "value": ci["mean"],
                   "detail": f"forgetting diff {ci['mean']:.2f} [{ci['lo']:.2f}, {ci['hi']:.2f}] n={ci['n']}"})
    with open(out / "partB_checks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["check", "pass", "value", "detail"])
        w.writeheader()
        w.writerows(checks)
    verdict = {"B1": b1, "B2": b2}
    (out / "partB_verdict.json").write_text(json.dumps(verdict, indent=2))
    for c in checks:
        print(f"{c['check']:22s} {'PASS' if c['pass'] else 'FAIL'}  {c['detail']}")
    print(verdict)


if __name__ == "__main__":
    main()
