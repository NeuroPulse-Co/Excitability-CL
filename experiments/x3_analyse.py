"""Score x3-lm-forgetting against its pre-registered checks M, P1 and P2 (study.yaml).

    python experiments/x3_analyse.py --runs OUT [--out OUT/results]

Part M: a score is lesion-valid for a (task, run) case if its accuracy drop is at least 3 times the mean
random drop (taken literally, as written). The primary map is the score valid in the most cases (ties:
larger mean drop). M holds if the primary map is valid in at least 75% of cases.
Part F: for each run and each pair (t, s>t), forgetting F = acc on t right after t minus acc on t after
s; W = importance-weighted mean change (primary map of t); A = mean change; R = mean over 10 random maps
(random permutations of the primary map across neurons) of the weighted mean change. P1: pooled
Spearman(W, F) - Spearman(A, F) > 0 with the 95% cluster-bootstrap interval over runs (10,000 resamples)
excluding 0. P2: the same with R in place of A.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

SCORES = ("activation", "taylor", "use", "fisher")
N_PERM = 10
N_BOOT = 10_000


def lesion_valid(drop: float, random_drops: list[float]) -> bool:
    return drop >= 3 * float(np.mean(random_drops))


def choose_primary(cases: list[dict]) -> tuple[str, dict]:
    """cases: [{score: drop, 'random': [...]}]. Returns (primary score, per-score summary)."""
    summ = {}
    for sc in SCORES:
        valid = [lesion_valid(c[sc], c["random"]) for c in cases]
        summ[sc] = {"valid": int(sum(valid)), "n": len(cases), "frac": float(np.mean(valid)),
                    "mean_drop": float(np.mean([c[sc] for c in cases]))}
    primary = max(SCORES, key=lambda s: (summ[s]["valid"], summ[s]["mean_drop"]))
    return primary, summ


def weighted_change(imp: torch.Tensor, d: torch.Tensor) -> float:
    imp, d = imp.flatten().double(), d.flatten().double()
    return float((imp * d).sum() / imp.sum())


def pair_table(runs: list[dict], score: str) -> list[dict]:
    """One row per (run, t, s): F, W, A, R for the given map score."""
    rows = []
    for r in runs:
        order, acc = r["order"], r["acc"]
        stages = [f"after_{k + 1}_{n}" for k, n in enumerate(order)]
        for i, t in enumerate(order[:-1]):
            imp = r["maps"][t][score].float()
            gen = torch.Generator().manual_seed(0)
            perms = [torch.randperm(imp.numel(), generator=gen) for _ in range(N_PERM)]
            for j in range(i + 1, len(order)):
                s = order[j]
                d = r["change"][f"{t}->{s}"].float()
                row = {
                    "run": r["tag"], "t": t, "s": s,
                    "F": acc[stages[i]][t] - acc[stages[j]][t],
                    "F_probe": r["probe"][stages[i]][t] - r["probe"][stages[j]][t],
                    "W": weighted_change(imp, d), "A": float(d.double().mean()),
                    "R": float(np.mean([weighted_change(imp.flatten()[p].reshape(imp.shape), d) for p in perms])),
                }
                # exploratory (added before any x3 result): recovery split and best-layer probe
                rec = r.get("recovery") or {}
                if stages[j] in rec and t in rec[stages[j]]:
                    got = rec[stages[j]][t]
                    row["rec"] = got
                    row["F_recov"] = got - acc[stages[j]][t]      # comes back after the brief fine-tune
                    row["F_resid"] = acc[stages[i]][t] - got      # does not come back
                    if t in rec.get("before", {}):
                        row["rec_adv"] = got - rec["before"][t]   # beyond what the fine-tune teaches from scratch
                pl = r.get("probe_layers") or {}
                if stages[i] in pl and stages[j] in pl:
                    row["F_probe_best"] = max(pl[stages[i]][t]) - max(pl[stages[j]][t])
                rows.append(row)
    return rows


def explore_recovery(rows, n_boot: int) -> dict:
    """Exploratory: how much forgetting comes back, and P1/P2 recomputed on each part."""
    out = {}
    if rows and all("F_resid" in r for r in rows):
        F = np.array([r["F"] for r in rows])
        out["mean_F"] = float(F.mean())
        out["mean_F_recov"] = float(np.mean([r["F_recov"] for r in rows]))
        out["mean_F_resid"] = float(np.mean([r["F_resid"] for r in rows]))
        if all("rec_adv" in r for r in rows):
            out["mean_rec_adv"] = float(np.mean([r["rec_adv"] for r in rows]))
        for y in ("F_resid", "F_recov"):
            out[f"{y}_P1"] = boot_diff(rows, "W", "A", y, n_boot=n_boot)
            out[f"{y}_P2"] = boot_diff(rows, "W", "R", y, n_boot=n_boot)
    if rows and all("F_probe_best" in r for r in rows):
        out["mean_F_probe_best"] = float(np.mean([r["F_probe_best"] for r in rows]))
        out["probe_best_P1"] = boot_diff(rows, "W", "A", "F_probe_best", n_boot=n_boot)
        out["probe_best_P2"] = boot_diff(rows, "W", "R", "F_probe_best", n_boot=n_boot)
    return out


def rho(rows, x, y="F") -> float:
    return float(spearmanr([r[x] for r in rows], [r[y] for r in rows]).statistic)


def boot_diff(rows, x, base, y="F", n_boot=N_BOOT, seed=0) -> dict:
    """Pooled Spearman(x, y) - Spearman(base, y) with a cluster bootstrap over runs."""
    runs = sorted({r["run"] for r in rows})
    by = {u: [r for r in rows if r["run"] == u] for u in runs}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = [r for u in rng.choice(runs, len(runs), replace=True) for r in by[u]]
        diffs.append(rho(pick, x, y) - rho(pick, base, y))
    diffs = np.array(diffs)
    diffs = diffs[~np.isnan(diffs)]
    return {"diff": rho(rows, x, y) - rho(rows, base, y), "lo": float(np.percentile(diffs, 2.5)),
            "hi": float(np.percentile(diffs, 97.5)), "rho_x": rho(rows, x, y), "rho_base": rho(rows, base, y)}


def verdict(m: bool, p1: bool, p2: bool) -> dict:
    if not m or not (p1 or p2):
        return {"verdict": "NO-GO", "status": "closed-negative"}
    if p1 and p2:
        return {"verdict": "GO", "status": "closed-positive"}
    return {"verdict": "NARROW", "status": "closed-inconclusive"}


def load_runs(path: Path) -> list[dict]:
    runs = []
    for j in sorted(path.glob("x3_*.json")):
        r = json.loads(j.read_text())
        pt = torch.load(j.with_suffix(".pt"))
        r.update(maps=pt["maps"], change=pt["change"], tag=j.stem)
        runs.append(r)
    return runs


def analyse(runs: list[dict], n_boot: int = N_BOOT) -> dict:
    cases = [r["lesions"][t] for r in runs for t in r["lesions"]]
    primary, summ = choose_primary(cases)
    m = summ[primary]["frac"] >= 0.75
    rows = pair_table(runs, primary)
    c1, c2 = boot_diff(rows, "W", "A", n_boot=n_boot), boot_diff(rows, "W", "R", n_boot=n_boot)
    p1, p2 = c1["diff"] > 0 and c1["lo"] > 0, c2["diff"] > 0 and c2["lo"] > 0
    explore = {"probe_P1": boot_diff(rows, "W", "A", "F_probe", n_boot=n_boot),
               "probe_P2": boot_diff(rows, "W", "R", "F_probe", n_boot=n_boot),
               "other_scores": {sc: {"rho_W": rho(pair_table(runs, sc), "W")} for sc in SCORES if sc != primary},
               "recovery_and_layer_probe": explore_recovery(rows, n_boot)}
    return {"primary": primary, "lesion_summary": summ, "n_runs": len(runs), "n_pairs": len(rows),
            "M": m, "P1": p1, "P2": p2, "P1_detail": c1, "P2_detail": c2, "exploratory": explore,
            **verdict(m, p1, p2)}, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs_dir = Path(a.runs)
    out = Path(a.out) if a.out else runs_dir / "results"
    out.mkdir(parents=True, exist_ok=True)
    res, rows = analyse(load_runs(runs_dir))
    (out / "x3_verdict.json").write_text(json.dumps(res, indent=2))
    with open(out / "x3_pairs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
