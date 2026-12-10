"""x1 Part A: one run of the 100-task permuted-MNIST stream.

    python experiments/x1_stream.py --method exc --config-index 7 --seed 0 --out OUT
    python experiments/x1_stream.py --method exc_no_trace --config-json chosen.json --seed 42 --out OUT

Writes OUT/<method>_c<index|chosen>_s<seed>.json with plasticity P, retention R,
the per-task accuracy at the end of each task, the final accuracy on every task,
curves every 10 tasks, exploratory diagnostics, and (EXC family) the A4 lesion
check at the end of task 50. Validation data only; the MNIST test split is never
loaded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.baselines import ABLATIONS, build, config  # noqa: E402
from exccl.metrics import accuracy, dead_fraction, lesion_check  # noqa: E402
from exccl.streams import PermutedStream, load_mnist_train  # noqa: E402

LESION_TASK = 49  # 0-indexed: "task 50"


def run(method: str, cfg: dict, seed: int, stream: PermutedStream, tasks: int = 100,
        batch: int = 32, device: str = "cpu", log=print, builder=build, lesion_task: int = LESION_TASK) -> dict:
    b = builder(method, cfg, seed, device=device)
    model, opt, ctl = b.model, b.opt, b.ctl
    model.train()
    g = torch.Generator().manual_seed(seed + 7)
    # One unpermuted copy of the validation images on the device; each task's
    # permutation is applied on the fly (caching all 100 permuted copies costs ~3 GB).
    vx0 = stream.x[stream.val_idx].to(device)
    vy0 = stream.y[stream.val_idx].to(device)
    perms = {}

    def val(t):
        if t not in perms:
            perms[t] = stream.perm(t).to(device)
        return vx0[:, perms[t]], vy0

    diag, curves, diag_dead, lesion = [], [], [], None
    t0 = time.time()
    for t in range(tasks):
        x, y = stream.task(t)
        x, y = x.to(device), y.to(device)
        if ctl is not None and t == lesion_task:
            u_before = torch.cat([e.u for e in ctl.units]).clone()
        order = torch.randperm(len(x), generator=g).to(device)
        # Full batches only, for every method: the official CBPLinear feature log
        # assumes a constant batch size (10,000 // 32 = 312 batches = 9,984 images).
        for i in range(0, len(x) - batch + 1, batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            loss = F.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            if ctl is not None:
                ctl.scale_grads()
            opt.step()
            if ctl is not None:
                ctl.update()
        if not torch.isfinite(loss):
            log(f"non-finite loss at task {t}; stopping")
            break
        vx, vy = val(t)
        diag.append(accuracy(model, vx, vy))
        if ctl is not None and t == lesion_task:
            lesion = lesion_check(model, ctl.units, u_before, vx, vy, seed=seed)
        if (t + 1) % 10 == 0:
            curves.append({"after_task": t + 1, "acc": [accuracy(model, *val(k)) for k in range(t + 1)],
                           "dead": dead_fraction(model, vx)})
            log(f"[{method} s{seed}] task {t + 1}/{tasks} acc_cur {diag[-1]:.2f} "
                f"mean_seen {sum(curves[-1]['acc']) / (t + 1):.2f} ({time.time() - t0:.0f}s)")
    done = len(diag)
    final = [accuracy(model, *val(k)) for k in range(done)]
    last = diag[max(0, done - 20):]
    out = {"method": method, "cfg": cfg, "seed": seed, "tasks": tasks, "tasks_done": done,
           "P": sum(last) / len(last) if last else float("nan"),
           "R": sum(final) / tasks,  # tasks never reached count as 0 accuracy
           "diag": diag, "final": final, "curves": curves, "lesion": lesion,
           "seconds": time.time() - t0}
    if ctl is not None:
        out["exc_state"] = {f"layer{i}": {"u_mean": float(e.u.mean()), "p_mean": float(e.plasticity().mean()),
                                          "e_mean": float(e.e.mean()), "a_mean": float(e.a.mean())}
                            for i, e in enumerate(ctl.units)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--config-index", type=int)
    grp.add_argument("--config-json", help="file with {method: cfg} (selected configs)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tasks", type=int, default=100)
    ap.add_argument("--out", default=os.environ.get("NP_RUN_DIR", "outputs/x1"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    base = "exc" if a.method in ABLATIONS else a.method
    if a.config_index is not None:
        cfg, tag = config(base, a.config_index), f"c{a.config_index:02d}"
    else:
        cfg, tag = json.loads(Path(a.config_json).read_text())[base], "chosen"
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{a.method}_{tag}_s{a.seed}.json"
    if path.exists():
        print(f"exists, skipping: {path}")
        return
    x, y = load_mnist_train()
    res = run(a.method, cfg, a.seed, PermutedStream(x, y, a.seed), tasks=a.tasks, device=a.device)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.rename(path)
    print(f"{a.method} {tag} s{a.seed}: P={res['P']:.2f} R={res['R']:.2f} -> {path}")


if __name__ == "__main__":
    main()
