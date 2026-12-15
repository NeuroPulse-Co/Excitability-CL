"""x5 phase 2: score the pre-registered checks on the confirmation runs (seeds 42-46).

    python experiments/x5_analyse.py --runs OUT/confirm --best OUT/best_variant.json --out OUT/results

For X in {ut_x1, best variant} and each setting (mlp/main, cnn/main, cnn/heldout):
  C1  ACC(X) - ACC(sgd): 95% CI lower end > 0
  C2  ACC(X) - ACC(X_shuf): lower end > 0            (main benchmarks)
  C3  lesion: drop_top > drop_random on every seed    (main benchmarks)
  C4  mean P(X) >= mean P(sgd) - 2.0                  (main benchmarks)
  C5  ACC(X) - ACC(best of ewc, si, upgd, npc by mean ACC): lower end > -1.0
Verdict rules are in study.yaml; this script applies them to the best variant and reports ut_x1's
checks as the answer to the supervisor's question.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.metrics import paired_ci  # noqa: E402

SEEDS = (42, 43, 44, 45, 46)
BASELINES = ("ewc", "si", "upgd", "npc")
SETTINGS = (("mlp", "main"), ("cnn", "main"), ("cnn", "heldout"))


def load(runs: Path):
    d = defaultdict(dict)
    for f in runs.glob("*_chosen_s*.json"):
        r = json.loads(f.read_text())
        d[(r["net"], r["bench"], r["method"])][r["seed"]] = r
    return d


def vec(d, key, field):
    by = d.get(key, {})
    if not all(s in by for s in SEEDS):
        return None
    return [0.0 if (field == "ACC" and by[s].get("diverged")) else by[s][field] for s in SEEDS]


def checks(d, net, bench, x):
    k = lambda m: (net, bench, m)  # noqa: E731
    out = {"net": net, "bench": bench, "arm": x}
    acc_x, acc_sgd = vec(d, k(x), "ACC"), vec(d, k("sgd"), "ACC")
    if acc_x is None or acc_sgd is None:
        out["missing"] = True
        return out
    c1 = paired_ci(acc_x, acc_sgd)
    out.update(ACC=float(np.mean(acc_x)), C1_mean=c1["mean"], C1_lo=c1["lo"], C1=c1["lo"] > 0)
    means = {m: float(np.mean(v)) for m in BASELINES if (v := vec(d, k(m), "ACC")) is not None}
    if means:
        top = max(means, key=means.get)
        c5 = paired_ci(acc_x, vec(d, k(top), "ACC"))
        out.update(C5_vs=top, C5_mean=c5["mean"], C5_lo=c5["lo"], C5=c5["lo"] > -1.0)
    if bench == "main":
        acc_sh = vec(d, k(x + "_shuf"), "ACC")
        if acc_sh is not None:
            c2 = paired_ci(acc_x, acc_sh)
            out.update(C2_mean=c2["mean"], C2_lo=c2["lo"], C2=c2["lo"] > 0)
        les = [d[k(x)][s].get("lesion") for s in SEEDS]
        if all(les):
            out.update(C3_top=float(np.mean([l["drop_top"] for l in les])),
                       C3_random=float(np.mean([l["drop_random"] for l in les])),
                       C3=all(l["drop_top"] > l["drop_random"] for l in les))
        p_x, p_sgd = vec(d, k(x), "P"), vec(d, k("sgd"), "P")
        out.update(P=float(np.mean(p_x)), P_sgd=float(np.mean(p_sgd)),
                   C4=float(np.mean(p_x)) >= float(np.mean(p_sgd)) - 2.0)
    return out


def verdict(c):
    """c[(net, bench)] = checks dict of the best variant."""
    cm, ch, mm = c[("cnn", "main")], c[("cnn", "heldout")], c[("mlp", "main")]
    p = lambda r, *ks: all(r.get(x) is True for x in ks)  # noqa: E731
    if p(cm, "C1", "C2", "C3", "C4", "C5") and p(ch, "C1", "C5") and p(mm, "C1", "C2", "C3"):
        return "GO"
    if p(cm, "C1", "C2", "C3", "C4") and p(ch, "C1") and not cm.get("C5"):
        return "NARROW"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--best", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = load(Path(a.runs))
    best = json.loads(Path(a.best).read_text())["best"]
    rows, by = [], {}
    for arm in dict.fromkeys(["ut_x1", best]):
        for net, bench in SETTINGS:
            r = checks(d, net, bench, arm)
            rows.append(r)
            if arm == best:
                by[(net, bench)] = r
    v = verdict(by)
    if v is None:
        ut = next(r for r in rows if r["arm"] == "ut_x1" and r["net"] == "cnn" and r["bench"] == "main")
        bm = by[("cnn", "main")]
        fails = lambda r: r.get("C1") is False or r.get("C2") is False  # noqa: E731
        v = "NO-GO" if fails(ut) and fails(bm) else "INCONCLUSIVE"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda s: (s not in ("net", "bench", "arm"), s))
    with open(out / "x5_checks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    means = []
    for (net, bench, m), by_seed in sorted(d.items()):
        if all(s in by_seed for s in SEEDS):
            means.append({"net": net, "bench": bench, "method": m,
                          **{f: float(np.mean([by_seed[s][f] for s in SEEDS])) for f in ("ACC", "P", "F")
                             if all(f in by_seed[s] for s in SEEDS)}})
    with open(out / "x5_means.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["net", "bench", "method", "ACC", "P", "F"])
        w.writeheader()
        w.writerows(means)
    (out / "x5_verdict.json").write_text(json.dumps({"verdict": v, "best_variant": best}, indent=1))
    print(f"verdict: {v} (best variant {best}); tables in {out}")


if __name__ == "__main__":
    main()
