"""x5 stage B driver: tune, select, confirm, analyse (study x5-cnn-use-trace). Runs only if stage A's A2 passed.

    python experiments/x5_stageB_driver.py --stage-a CHECKS.json --phase tune    --data DIR --out OUT
    python experiments/x5_stageB_driver.py --stage-a CHECKS.json --phase select  --out OUT
    python experiments/x5_stageB_driver.py --stage-a CHECKS.json --phase confirm --data DIR --out OUT
    python experiments/x5_stageB_driver.py --stage-a CHECKS.json --phase analyse --out OUT

Arms: SGD, EWC, SI, NPC, soft use gate (ut_x1), PackNet, isolation by random, by the two measures stage A carries,
and by use if not among them. Tuning: 12 configurations, seeds 0-1, first 5 tasks of the main split (shares sized
for 20 tasks), objective mean ACC. Confirmation: main seeds 42-46 (20 tasks); held-out seeds 42-44 (10 tasks).
Every run is a JSON file; finished files are skipped, so any phase can be restarted.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x5_stageB as S  # noqa: E402
from exccl.x5 import split_cifar100  # noqa: E402

TUNE_SEEDS, TUNE_TASKS = (0, 1), 5
CONFIRM = {"main": (42, 43, 44, 45, 46), "heldout": (42, 43, 44)}
COMPETITORS = ("ewc", "si", "npc", "packnet")


def arms(checks: dict) -> list[str]:
    a2 = checks["A2"]
    if not a2["pass"]:
        raise SystemExit("A2 failed: by the pre-registered stopping rule, stage B is not run.")
    carry = [f"iso_{m}" for m in a2["carry_to_stage_B"]]
    iso = carry + ["iso_random"] + ([] if "iso_use" in carry else ["iso_use"])
    return list(S.SOFT) + ["packnet"] + iso


def _run(method, cfg, tag, seed, bench, tasks, out, dev, device_total):
    f = out / f"{bench}_{method}_{tag}_s{seed}.json"
    if f.exists():
        return
    r = S.run_one(method, cfg, seed, tasks, device_total, dev)
    r.update({"method": method, "config": cfg, "seed": seed, "bench": bench})
    f.write_text(json.dumps(r))
    print(f"{f.name}: ACC {r['ACC']:.2f}", flush=True)


def t_ci(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), (float(v.mean() - h), float(v.mean() + h))


def load(out: Path, bench: str, method: str) -> dict[int, float]:
    return {json.loads(p.read_text())["seed"]: json.loads(p.read_text())["ACC"]
            for p in sorted((out / "confirm").glob(f"{bench}_{method}_chosen_s*.json"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", required=True)
    ap.add_argument("--phase", required=True, choices=("tune", "select", "confirm", "analyse"))
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    import torch
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    checks = json.loads(Path(a.stage_a).read_text())
    methods = arms(checks)
    out = Path(a.out)

    if a.phase == "tune":
        d = out / "tune"
        d.mkdir(parents=True, exist_ok=True)
        tasks = split_cifar100("main", a.data)[:TUNE_TASKS]
        for m in methods:
            for i in range(S.N_CONFIGS):
                for s in TUNE_SEEDS:
                    _run(m, S.config(m, i), f"c{i:02d}", s, "main", tasks, d, dev, S.TOTAL_TASKS["main"])

    elif a.phase == "select":
        chosen, table = {}, {}
        for m in methods:
            best = None
            for i in range(S.N_CONFIGS):
                fs = [out / "tune" / f"main_{m}_c{i:02d}_s{s}.json" for s in TUNE_SEEDS]
                if not all(f.exists() for f in fs):
                    raise SystemExit(f"tuning incomplete: {m} c{i:02d}")
                accs = [json.loads(f.read_text())["ACC"] for f in fs]
                v = float(np.mean(accs))
                table.setdefault(m, []).append(v)
                if best is None or v > best[0]:
                    best = (v, i)
            chosen[m] = S.config(m, best[1])
            chosen[m]["_index"] = best[1]
        (out / "chosen.json").write_text(json.dumps(chosen, indent=1))
        (out / "tune_table.json").write_text(json.dumps(table, indent=1))
        print(json.dumps({m: c["_index"] for m, c in chosen.items()}))

    elif a.phase == "confirm":
        chosen = json.loads((out / "chosen.json").read_text())
        d = out / "confirm"
        d.mkdir(parents=True, exist_ok=True)
        for bench, seeds in CONFIRM.items():
            tasks = split_cifar100(bench, a.data)
            for m in methods:
                cfg = {k: v for k, v in chosen[m].items() if k != "_index"}
                for s in seeds:
                    _run(m, cfg, "chosen", s, bench, tasks, d, dev, S.TOTAL_TASKS[bench])

    else:  # analyse: B1, B2 as pre-registered
        best = f"iso_{checks['A2']['carry_to_stage_B'][0]}"
        res = {"best_stageA_measure": best}
        for bench in CONFIRM:
            x, r = load(out, bench, best), load(out, bench, "iso_random")
            seeds = sorted(set(x) & set(r))
            res[f"B1_{bench}"] = dict(zip(("mean", "ci95"), t_ci([x[s] - r[s] for s in seeds])), n=len(seeds))
        b1m = res["B1_main"]
        res["B1_pass"] = b1m["ci95"][0] > 0 and res["B1_heldout"]["mean"] > 0
        iso_arms = [m for m in methods if m.startswith("iso_")]
        means = {m: float(np.mean(list(load(out, "main", m).values()))) for m in iso_arms + list(COMPETITORS)}
        best_iso = max(iso_arms, key=means.get)
        best_comp = max(COMPETITORS, key=means.get)
        bi, bc = load(out, "main", best_iso), load(out, "main", best_comp)
        seeds = sorted(set(bi) & set(bc))
        mean, ci = t_ci([bi[s] - bc[s] for s in seeds])
        res["B2"] = {"best_isolation": best_iso, "best_competitor": best_comp, "mean": mean, "ci95": ci,
                     "pass": ci[0] > -1.0}
        res["ACC_main_means"] = means
        (out / "stageB_checks.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
