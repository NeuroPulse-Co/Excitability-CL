"""Pick each method's configuration from the tuning runs (seeds 0 and 1).

Objective (LOG 2026-12-09): mean over tuning seeds of (P + R) / 2. A configuration
counts only if both tuning seeds finished. Writes chosen.json ({method: cfg}) and
tuning_table.csv.

    python experiments/x1_select.py --runs OUT/tune --out OUT/chosen.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

TUNE_SEEDS = (0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    score = defaultdict(dict)  # (method, cfg_idx) -> {seed: (P, R, cfg)}
    for f in Path(a.runs).glob("*_c[0-9][0-9]_s*.json"):
        r = json.loads(f.read_text())
        idx = int(re.search(r"_c(\d\d)_s\d+$", f.stem).group(1))  # method names may contain "_c"
        score[(r["method"], idx)][r["seed"]] = (r["P"], r["R"], r["cfg"])
    rows, best = [], {}
    for (m, idx), by_seed in sorted(score.items()):
        complete = all(s in by_seed for s in TUNE_SEEDS)
        obj = (sum((by_seed[s][0] + by_seed[s][1]) / 2 for s in TUNE_SEEDS) / len(TUNE_SEEDS)) if complete else None
        cfg = next(iter(by_seed.values()))[2]
        rows.append({"method": m, "config": idx, "complete": complete, "objective": obj,
                     **{f"P_s{s}": by_seed.get(s, (None,))[0] for s in TUNE_SEEDS},
                     **{f"R_s{s}": by_seed.get(s, (None, None))[1] for s in TUNE_SEEDS},
                     "cfg": json.dumps(cfg)})
        if complete and (m not in best or obj > best[m][0]):
            best[m] = (obj, idx, cfg)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({m: c for m, (_, _, c) in best.items()}, indent=2))
    with open(out.with_name("tuning_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for m, (obj, idx, _) in sorted(best.items()):
        n = sum(1 for r in rows if r["method"] == m and r["complete"])
        print(f"{m:6s} best config {idx:2d}  objective {obj:.2f}  ({n} complete configs)")


if __name__ == "__main__":
    main()
