"""x5 phase 1 → 2: pick each arm's configuration per network and the best gate variant.

Rules (study.yaml, fixed before tuning):
* Objective per run: (P + ACC) / 2 on the tuning seed (0), validation data. Diverged runs score 0.
* Per network and arm, the configuration with the highest objective is chosen.
* Best gate variant: among ut_x1 and the six layer-normalised gates, rank the chosen objectives on
  each network (1 = best); the lowest mean rank wins; ties go to the higher CNN objective.

    python experiments/x5_select.py --runs OUT/tune --out OUT
writes OUT/chosen_mlp.json, OUT/chosen_cnn.json, OUT/best_variant.json, OUT/tuning_table.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.x5 import GATE_VARIANTS, METHODS_X5  # noqa: E402

TUNE_SEED = 0
GATES = ("ut_x1",) + tuple(GATE_VARIANTS)


def objective(r: dict) -> float:
    if r.get("diverged"):
        return 0.0
    return (r["P"] + r["ACC"]) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, best = [], {}
    for f in sorted(Path(a.runs).glob("*_main_*_c[0-9][0-9]_s*.json")):
        r = json.loads(f.read_text())
        if r["seed"] != TUNE_SEED:
            continue
        idx = int(re.search(r"_c(\d\d)_s\d+$", f.stem).group(1))
        obj = objective(r)
        rows.append({"net": r["net"], "method": r["method"], "config": idx, "objective": obj, "ACC": r["ACC"],
                     "P": r["P"], "diverged": r.get("diverged", False), "cfg": json.dumps(r["cfg"])})
        key = (r["net"], r["method"])
        if key not in best or obj > best[key][0]:
            best[key] = (obj, r["cfg"], idx)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for net in ("mlp", "cnn"):
        missing = [m for m in METHODS_X5 if (net, m) not in best]
        if missing:
            print(f"warning: {net}: no finished tuning runs for {missing}")
        (out / f"chosen_{net}.json").write_text(
            json.dumps({m: best[(net, m)][1] for m in METHODS_X5 if (net, m) in best}, indent=1))
    ranks = {}
    for net in ("mlp", "cnn"):
        order = sorted((g for g in GATES if (net, g) in best), key=lambda g: -best[(net, g)][0])
        for i, g in enumerate(order):
            ranks.setdefault(g, []).append(i + 1)
    complete = [g for g in GATES if len(ranks.get(g, [])) == 2]
    winner = min(complete, key=lambda g: (sum(ranks[g]) / 2, -best[("cnn", g)][0]))
    (out / "best_variant.json").write_text(json.dumps(
        {"best": winner, "mean_rank": {g: sum(ranks[g]) / 2 for g in complete},
         "objective": {f"{n}/{g}": best[(n, g)][0] for (n, g) in best if g in GATES}}, indent=1))
    with open(out / "tuning_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"best gate variant: {winner}; chosen configs in {out}")


if __name__ == "__main__":
    main()
