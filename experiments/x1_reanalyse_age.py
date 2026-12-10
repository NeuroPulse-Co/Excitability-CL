"""Exploratory (post hoc) reanalysis of x1 Part A: accuracy against task age, plasticity over the stream.

Reads the confirmation JSONs of a harvested Part A run and writes
  <study>/results/partA_age_curve.csv     mean final accuracy per method and task-age bucket
  <study>/results/partA_diag_blocks.csv   mean current-task accuracy per method and block of 10 tasks
Not part of the pre-registered verdict.

Usage: python experiments/x1_reanalyse_age.py studies/x1-excitability-pilot/runs/20261209-1836-server-partA
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

METHODS = ["sgd", "ewc", "upgd", "lbn", "cbp", "exc", "exc_no_trace", "exc_no_homeo", "exc_no_boost"]
BINS = [(0, 0), (1, 4), (5, 9), (10, 19), (20, 39), (40, 59), (60, 79), (80, 99)]


def load(run: Path) -> dict[str, list[dict]]:
    return {m: [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(run / "confirm" / f"{m}_chosen_s*.json")))]
            for m in METHODS}


def main(run: Path) -> None:
    data = load(run)
    out = run.parent.parent / "results"
    out.mkdir(exist_ok=True)
    with open(out / "partA_age_curve.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "age_from", "age_to", "final_acc", "n_seeds", "split"])
        for m, runs in data.items():
            final = np.mean([r["final"] for r in runs], 0)
            age = len(final) - 1 - np.arange(len(final))
            for a, b in BINS:
                w.writerow([m, a, b, round(float(final[(age >= a) & (age <= b)].mean()), 2), len(runs), "val"])
    with open(out / "partA_diag_blocks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "tasks", "current_task_acc", "n_seeds", "split"])
        for m, runs in data.items():
            diag = np.mean([r["diag"] for r in runs], 0)
            for i in range(0, len(diag), 10):
                w.writerow([m, f"{i + 1}-{i + 10}", round(float(diag[i:i + 10].mean()), 2), len(runs), "val"])
    print(f"wrote {out / 'partA_age_curve.csv'} and {out / 'partA_diag_blocks.csv'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
