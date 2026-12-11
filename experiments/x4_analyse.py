"""Score x4-use-maps against its pre-registered checks L1-L3 (study.yaml) and write the verdict.

    python experiments/x4_analyse.py --runs OUT [--out OUT/results]

L1 validity, at k = 2% per layer and on every map seed: damage(use) >= 3 x mean damage of the random
draws, and damage(use) > the largest random damage.
L2 competitive, same k and seeds: damage(use) >= 0.9 x max damage of Taylor, activation and Fisher-neuron.
L3 reliability: Spearman correlation of use maps between every pair of map seeds >= 0.8.
Damage = increase in Pile-validation next-token loss (nats per token) over the intact model.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import torch

K_PRIMARY = 2.0
ALTERNATIVES = ("taylor", "activation", "fisher")


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = a.flatten().double().argsort().argsort().double()
    rb = b.flatten().double().argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()))


def verdict(l1: bool, l2: bool, l3: bool) -> dict:
    if l1 and l3:
        if l2:
            return {"verdict": "GO", "status": "closed-positive"}
        return {"verdict": "NARROW", "status": "closed-inconclusive"}
    return {"verdict": "NO-GO", "status": "closed-negative"}


def check(rows: list[dict], maps: dict[int, dict]) -> dict:
    seeds = sorted({int(r["seed"]) for r in rows})
    per_seed = {}
    for s in seeds:
        at = [r for r in rows if int(r["seed"]) == s and float(r["k"]) == K_PRIMARY]
        dmg = {r["score"]: float(r["damage"]) for r in at if r["score"] != "random"}
        rnd = [float(r["damage"]) for r in at if r["score"] == "random"]
        best_alt = max(dmg[a] for a in ALTERNATIVES)
        per_seed[s] = {
            "use": dmg["use"], "random_mean": sum(rnd) / len(rnd), "random_max": max(rnd),
            **{a: dmg[a] for a in ALTERNATIVES},
            "ratio_to_random": dmg["use"] / max(sum(rnd) / len(rnd), 1e-12),
            "ratio_to_best_alternative": dmg["use"] / best_alt if best_alt > 0 else float("inf"),
            "L1": dmg["use"] >= 3 * sum(rnd) / len(rnd) and dmg["use"] > max(rnd),
            "L2": dmg["use"] >= 0.9 * best_alt,
        }
    rho = {f"{a}-{b}": spearman(maps[a]["use"], maps[b]["use"]) for a, b in itertools.combinations(sorted(maps), 2)}
    l1 = all(v["L1"] for v in per_seed.values())
    l2 = all(v["L2"] for v in per_seed.values())
    l3 = bool(rho) and all(v >= 0.8 for v in rho.values())
    return {"per_seed": per_seed, "spearman_use": rho, "L1": l1, "L2": l2, "L3": l3, **verdict(l1, l2, l3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = Path(a.runs)
    out = Path(a.out) if a.out else runs / "results"
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(runs / "x4_lesions.csv")))
    maps = {int(p.stem.split("_s")[1]): torch.load(p) for p in sorted(runs.glob("maps_s*.pt"))}
    res = check(rows, maps)
    (out / "x4_verdict.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
