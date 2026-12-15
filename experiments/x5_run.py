"""x5: one run of one arm on one network.

    python experiments/x5_run.py --net cnn --method ut_x1 --config-index 3 --seed 0 --out OUT
    python experiments/x5_run.py --net cnn --method ut_x1_shuf --config-json OUT/chosen_cnn.json --seed 42 \
        --bench heldout --out OUT/confirm

MLP: x1 Part A's 100-task permuted-MNIST stream and runner (exccl via x1_stream.run), with x5's arms.
CNN: Split CIFAR-100 (main: 20 tasks x 5 classes; heldout: 10 x 10, another class order), reduced
ResNet-18, one head per task, per-task batch-norm statistics, 5 epochs per task, batch 64.
Writes OUT/<net>_<bench>_<method>_<c..|chosen>_s<seed>.json with ACC, P, F, the accuracy matrix and
(gate and NPC arms) the lesion check. Validation data only; no test split is loaded.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exccl.metrics import accuracy, lesion_check  # noqa: E402
from exccl.streams import PermutedStream, load_mnist_train  # noqa: E402
from exccl.third_party.upgd import UPGD  # noqa: E402
from exccl.x5 import (SI, augment_fast, base_method, build_cnn, build_mlp, config_x5,  # noqa: E402
                      set_task, split_cifar100)
from x1_stream import run as run_mlp_stream  # noqa: E402

BATCH, EPOCHS, LESION_TASK_CNN = 64, 5, 9  # lesion after "task 10"


def run_cnn(method: str, cfg: dict, seed: int, tasks, device: str = "cpu", epochs: int = EPOCHS,
            log=print) -> dict:
    n_tasks, n_classes = len(tasks), len(tasks[0].classes)
    b = build_cnn(method, cfg, seed, n_tasks, n_classes, device)
    model, opt, ctl, ewc = b.model, b.opt, b.ctl, b.ewc
    g = torch.Generator().manual_seed(seed + 11)
    val = [(t.x_val.to(device), t.y_val.to(device)) for t in tasks]
    acc = []  # acc[k][j]: accuracy on task j after training task k (j <= k)
    lesion, t0, diverged = None, time.time(), False
    for k, task in enumerate(tasks):
        set_task(model, k)
        model.train()
        if isinstance(opt, UPGD):
            opt.param_groups[1]["params"] = list(model.heads[k].parameters())
        if ctl is not None and k == LESION_TASK_CNN:
            u_before = torch.cat([e.u for e in ctl.units]).clone()
        x, y = task.x_train.to(device), task.y_train.to(device)
        nb = len(x) // BATCH
        for _ in range(epochs):
            order = torch.randperm(len(x), generator=g).to(device)
            for i in range(nb):
                idx = order[i * BATCH:(i + 1) * BATCH]
                opt.zero_grad()
                loss = F.cross_entropy(model(augment_fast(x[idx], g)), y[idx])
                if ewc is not None:
                    loss = loss + ewc.penalty()
                loss.backward()
                if ctl is not None:
                    ctl.scale_grads()
                opt.step()
                if ctl is not None:
                    ctl.update()
        if not torch.isfinite(loss):
            diverged = True
            log(f"non-finite loss at task {k}; stopping")
            break
        if isinstance(opt, SI):
            opt.task_end()
        if ewc is not None:
            set_task(model, k)
            ewc.consolidate(model, x, y)
        row = []
        for j in range(k + 1):
            set_task(model, j)
            row.append(accuracy(model, *val[j], batch=500))
        acc.append(row)
        if ctl is not None and k == LESION_TASK_CNN:
            set_task(model, k)
            lesion = lesion_check(model, ctl.units, u_before, *val[k], seed=seed)
        log(f"[{method} s{seed}] task {k + 1}/{n_tasks} cur {row[-1]:.1f} mean {sum(row) / len(row):.1f} "
            f"({time.time() - t0:.0f}s)")
    done = len(acc)
    final = acc[-1] + [0.0] * (n_tasks - done) if done else [0.0] * n_tasks
    diag = [acc[k][k] for k in range(done)]
    forget = [max(acc[k][j] for k in range(j, done)) - acc[-1][j] for j in range(done - 1)] if done > 1 else []
    out = {"ACC": sum(final) / n_tasks, "P": sum(diag) / len(diag) if diag else float("nan"),
           "F": sum(forget) / len(forget) if forget else float("nan"), "acc": acc, "lesion": lesion,
           "tasks": n_tasks, "tasks_done": done, "diverged": diverged, "seconds": time.time() - t0}
    if ctl is not None:
        out["gate_state"] = [{"u_mean": float(e.u.mean()), "p_mean": float(e.plasticity().mean())} for e in ctl.units]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", choices=("mlp", "cnn"), required=True)
    ap.add_argument("--method", required=True)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--config-index", type=int)
    grp.add_argument("--config-json", help="file with {method: cfg} for this network")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--bench", choices=("main", "heldout"), default="main")
    ap.add_argument("--tasks", type=int, default=None, help="MLP: number of tasks (default 100); CNN: truncate")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default=os.environ.get("NP_RUN_DIR", "outputs/x5"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.net == "mlp" and a.bench != "main":
        ap.error("the MLP has only the main benchmark")
    base = base_method(a.method)
    if a.config_index is not None:
        cfg, tag = config_x5(base, a.net, a.config_index), f"c{a.config_index:02d}"
    else:
        cfg, tag = json.loads(Path(a.config_json).read_text())[base], "chosen"
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{a.net}_{a.bench}_{a.method}_{tag}_s{a.seed}.json"
    if path.exists():
        print(f"exists, skipping: {path}")
        return
    if a.net == "mlp":
        x, y = load_mnist_train()
        res = run_mlp_stream(a.method, cfg, a.seed, PermutedStream(x, y, a.seed), tasks=a.tasks or 100,
                             device=a.device, builder=build_mlp)
        res["ACC"] = res["R"]
        res.pop("exc_state", None)
    else:
        tasks = split_cifar100(a.bench)
        if a.tasks:
            tasks = tasks[:a.tasks]
        res = run_cnn(a.method, cfg, a.seed, tasks, a.device, a.epochs)
    res.update({"net": a.net, "bench": a.bench, "method": a.method, "cfg": cfg, "seed": a.seed})
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.rename(path)
    print(f"{a.net}/{a.bench} {a.method} {tag} s{a.seed}: ACC={res['ACC']:.2f} P={res['P']:.2f} -> {path}")


if __name__ == "__main__":
    main()
