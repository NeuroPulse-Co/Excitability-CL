"""x7-what-to-protect driver (studies/x7-what-to-protect/study.yaml).

    # stage 0, blind calibration on the scratch learner (all 9 configurations of one seed)
    python experiments/x7_stream.py --mode calib --seed 900 --out OUT
    # shared scratch reference for forward transfer
    python experiments/x7_stream.py --mode scratch --seed 900 --epochs 5 --lr 0.03 --out OUT
    # one arm (partial protection or sgd); Part A measurements with --part-a; batch-norm twin with --shared-bn
    python experiments/x7_stream.py --mode run --arm need_frag --budget tight --seed 900 --epochs 5 --lr 0.03 --out OUT
    python experiments/x7_stream.py --mode run --arm sgd --budget none --part-a --seed 900 ... --out OUT
    # full isolation
    python experiments/x7_stream.py --mode run --arm iso_need --budget even --seed 900 ... --out OUT

Each run writes OUT/<name>.json (summary) and, for stream runs, OUT/<name>.pt (per-channel arrays). Existing outputs
are skipped. Validation data only; the CIFAR-100 test split is never loaded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl import x7  # noqa: E402
from exccl.x6 import load_conditions  # noqa: E402

CALIB_EPOCHS = (2, 5, 10)
CALIB_LRS = (0.01, 0.03, 0.1)


def name_of(a) -> str:
    if a.mode == "calib":
        return f"calib_s{a.seed}"
    if a.mode == "scratch":
        return f"scratch_e{a.epochs}_lr{a.lr:g}_s{a.seed}"
    extra = ("_partA" if a.part_a else "") + ("_sharedbn" if a.shared_bn else "")
    return f"run_{a.arm}_{a.budget}{extra}_e{a.epochs}_lr{a.lr:g}_s{a.seed}"


def main(argv=None, conds=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("calib", "scratch", "run"))
    ap.add_argument("--arm", choices=x7.ARMS)
    ap.add_argument("--budget", default="none", choices=tuple(x7.BUDGETS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--part-a", action="store_true")
    ap.add_argument("--shared-bn", action="store_true")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if a.mode != "calib" and (a.epochs is None or a.lr is None):
        ap.error("--epochs and --lr are required")
    if a.mode == "run":
        if a.arm is None:
            ap.error("--arm is required")
        if (a.arm == "sgd") != (a.budget == "none"):
            ap.error("sgd runs with budget none; every other arm needs budget tight or even")
        if (a.part_a or a.shared_bn) and a.arm != "sgd":
            ap.error("--part-a and --shared-bn are sgd-only")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = name_of(a)
    f = out / f"{name}.json"
    if f.exists():
        print(f"exists: {f}")
        return
    conds = conds if conds is not None else load_conditions(a.data)
    t0 = time.time()
    if a.mode == "calib":
        res = {"seed": a.seed, "grid": []}
        for e in CALIB_EPOCHS:
            for lr in CALIB_LRS:
                accs, _ = x7.run_scratch(a.seed, conds, e, lr, a.device)
                res["grid"].append({"epochs": e, "lr": lr, "acc": accs, "mean": sum(accs) / len(accs)})
                print(f"calib s{a.seed} E{e} lr{lr:g}: mean scratch acc {res['grid'][-1]['mean']:.3f}")
    elif a.mode == "scratch":
        accs, sha0 = x7.run_scratch(a.seed, conds, a.epochs, a.lr, a.device)
        res = {"seed": a.seed, "epochs": a.epochs, "lr": a.lr, "acc": accs, "sha_task1": sha0}
    else:
        if a.arm.startswith("iso_"):
            res, arrays = x7.run_iso(a.arm, a.budget, a.seed, conds, a.epochs, a.lr, a.device)
        else:
            res, arrays = x7.run_stream(a.arm, a.budget, a.seed, conds, a.epochs, a.lr, a.device,
                                        part_a=a.part_a, shared_bn=a.shared_bn)
        if arrays:
            torch.save(arrays, out / f"{name}.pt")
    res["seconds_total"] = time.time() - t0
    res["device"] = a.device
    f.write_text(json.dumps(res))
    print(f"wrote {f} ({res['seconds_total']:.0f}s)")


if __name__ == "__main__":
    main()
