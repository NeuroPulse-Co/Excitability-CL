"""Part B configuration selection (tuning seeds 0 and 1, all 8 pairs).

Objective (LOG): mean over pairs and tuning seeds of (first-task accuracy after
the second task + second-task accuracy) / 2. A configuration counts only if all
16 pair-seed runs finished; diverged runs count at chance (20%).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

N_PAIRS, TUNE_SEEDS = 8, (0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    got = defaultdict(dict)
    pat = re.compile(r"(.+)_c(\d\d)_s(\d+)_p(\d)$")
    for f in Path(a.runs).glob("*.json"):
        m = pat.match(f.stem)
        if not m:
            continue
        r = json.loads(f.read_text())
        got[(m[1], int(m[2]))][(int(m[3]), int(m[4]))] = r
    rows, best = [], {}
    for (meth, idx), runs in sorted(got.items()):
        need = {(s, p) for s in TUNE_SEEDS for p in range(N_PAIRS)}
        complete = need <= set(runs)
        obj = (sum((runs[k]["first_after"] + runs[k]["second"]) / 2 for k in need) / len(need)) if complete else None
        cfg = next(iter(runs.values()))["cfg"]
        rows.append({"method": meth, "config": idx, "complete": complete, "objective": obj, "n": len(runs),
                     "cfg": json.dumps(cfg)})
        if complete and (meth not in best or obj > best[meth][0]):
            best[meth] = (obj, idx, cfg)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({m: c for m, (_, _, c) in best.items()}, indent=2))
    with open(out.with_name("tuning_table_b.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for m, (obj, idx, _) in sorted(best.items()):
        print(f"{m:6s} best config {idx:2d}  objective {obj:.2f}")


if __name__ == "__main__":
    main()
