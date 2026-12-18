"""x5 stage B (pre-registered, study x5-cnn-use-trace): 20-task stream, run only if stage A's A2 passes.

One run of one arm:
    python experiments/x5_stageB.py --method iso_use --config-index 3 --seed 0 --n-tasks 5 --out OUT/tune
    python experiments/x5_stageB.py --method ewc --config-json OUT/chosen.json --seed 42 --bench heldout --out OUT/confirm

Soft arms (sgd, ewc, si, npc, ut_x1) reuse x5_run.run_cnn with 10 epochs; their batch-norm mode (shared or per-task)
is part of the tuning space. Isolation arms (iso_<measure>, packnet) use exccl.x5b: leak-free ownership, 2 retraining
epochs, per-task BN, logits of every earlier task checked after every task. Validation data only.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exccl import x5a  # noqa: E402
from exccl import x5b as B  # noqa: E402
from exccl.baselines import _logu  # noqa: E402
from exccl.metrics import accuracy  # noqa: E402
from exccl.x5 import augment_fast, config_x5, split_cifar100  # noqa: E402

EPOCHS, RETRAIN_EPOCHS, BATCH, MOM = 10, 2, 64, 0.9
N_CONFIGS = 12
SOFT = ("sgd", "ewc", "si", "npc", "ut_x1")
ISO = tuple(f"iso_{m}" for m in B.ISO_MEASURES) + ("packnet",)
TOTAL_TASKS = {"main": 20, "heldout": 10}
CHECK_IMAGES = 256


def config(method: str, index: int) -> dict:
    if not 0 <= index < N_CONFIGS:
        raise ValueError("config index out of range")
    if method in SOFT:
        cfg = dict(config_x5(method, "cnn", index))
        cfg["bn"] = ("shared", "pertask")[index % 2]
        return cfg
    if method in ISO:
        r = random.Random(f"x5B-{method}")
        return [{"lr": _logu(r, 1e-3, 1e-1)} for _ in range(N_CONFIGS)][index]
    raise ValueError(method)


def _train(model, iso, task, t, g, dev, lr, epochs, probe=False, fisher=None):
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOM, weight_decay=0.0)
    x, y = task.x_train.to(dev), task.y_train.to(dev)
    nb = len(x) // BATCH
    for u, _ in model.units:
        u.record = probe
    loss = torch.tensor(0.0)
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=g).to(dev)
        for i in range(nb):
            idx = order[i * BATCH:(i + 1) * BATCH]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(augment_fast(x[idx], g)), y[idx])
            loss.backward()
            if fisher is not None:
                x5a.add_fisher(model, fisher)
            iso.snap.mask_grads()
            opt.step()
            iso.snap.restore()
    for u, _ in model.units:
        u.record = False
    return bool(torch.isfinite(loss))


def run_iso(method: str, cfg: dict, seed: int, tasks, total_tasks: int, dev: str, log=print) -> dict:
    n_tasks, n_classes = len(tasks), len(tasks[0].classes)
    torch.manual_seed(seed)
    model = B.make_model(n_tasks, n_classes).to(dev)
    iso = B.WeightIso(model, total_tasks) if method == "packnet" else B.ChannelIso(model, total_tasks)
    measure = None if method == "packnet" else method[len("iso_"):]
    g = torch.Generator().manual_seed(seed + 11)
    gsel = torch.Generator().manual_seed(seed + 23)
    val = [(t.x_val.to(dev), t.y_val.to(dev)) for t in tasks]
    acc, drift, owned, t0, diverged = [], [], [], time.time(), False
    for t, task in enumerate(tasks):
        for bn in B.task_bns(model):
            bn.init_row(t)
        iso.freeze_for(t)
        iso.train_mode(t)
        for u, _ in model.units:
            for k in u.sums:
                u.sums[k].zero_()
        fisher = [torch.zeros(u.d) for u, _ in model.units] if measure == "fisher" else None
        ok = _train(model, iso, task, t, g, dev, cfg["lr"], EPOCHS, probe=measure in ("use", "taylor", "act"),
                    fisher=fisher)
        if measure in ("use", "taylor", "act"):
            scores = [u.sums[measure].clone() for u, _ in model.units]
        elif measure == "fisher":
            scores = fisher
        elif measure == "magnitude":
            scores = x5a.magnitude(model)
        else:
            scores = None
        iso.select(t, scores, gen=gsel if measure == "random" else None)
        iso.retrain_mode(t)
        ok = _train(model, iso, task, t, g, dev, cfg["lr"], RETRAIN_EPOCHS) and ok
        iso.check_frozen()
        iso.record_reference(t, val[t][0][:CHECK_IMAGES])
        drift.append(iso.check_references())
        owned.append(iso.owned_fraction())
        row = []
        for s in range(t + 1):
            iso.eval_mode(s)
            row.append(accuracy(model, *val[s], batch=500))
        acc.append(row)
        log(f"[{method} s{seed}] task {t + 1}/{n_tasks} cur {row[-1]:.1f} mean {sum(row) / len(row):.1f} "
            f"owned {owned[-1]:.2f} drift {drift[-1]:.1e} ({time.time() - t0:.0f}s)")
        if not ok:
            diverged = True
            log("non-finite loss; stopping")
            break
    return summarise(acc, n_tasks, t0, diverged, {"owned": owned, "max_logit_drift": max(drift) if drift else 0.0})


def summarise(acc, n_tasks, t0, diverged, extra):
    done = len(acc)
    final = acc[-1] + [0.0] * (n_tasks - done) if done else [0.0] * n_tasks
    diag = [acc[k][k] for k in range(done)]
    forget = [max(acc[k][j] for k in range(j, done)) - acc[-1][j] for j in range(done - 1)] if done > 1 else []
    return {"ACC": sum(final) / n_tasks, "P": sum(diag) / len(diag) if diag else float("nan"),
            "F": sum(forget) / len(forget) if forget else float("nan"), "acc": acc, "tasks": n_tasks,
            "tasks_done": done, "diverged": diverged, "seconds": time.time() - t0, **extra}


def run_one(method, cfg, seed, tasks, total_tasks, dev):
    if method in SOFT:
        import x5_run
        return x5_run.run_cnn(method, cfg, seed, tasks, dev, epochs=EPOCHS)
    return run_iso(method, cfg, seed, tasks, total_tasks, dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=SOFT + ISO)
    ap.add_argument("--config-index", type=int)
    ap.add_argument("--config-json")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--bench", default="main", choices=("main", "heldout"))
    ap.add_argument("--n-tasks", type=int, default=None, help="use only the first N tasks (tuning)")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if a.config_json:
        cfg, tag = json.loads(Path(a.config_json).read_text())[a.method], "chosen"
    else:
        cfg, tag = config(a.method, a.config_index), f"c{a.config_index:02d}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.bench}_{a.method}_{tag}_s{a.seed}.json"
    if f.exists():
        return
    tasks = split_cifar100(a.bench, a.data)
    if a.n_tasks:
        tasks = tasks[:a.n_tasks]
    r = run_one(a.method, cfg, a.seed, tasks, TOTAL_TASKS[a.bench], a.device)
    r.update({"method": a.method, "config": cfg, "seed": a.seed, "bench": a.bench})
    f.write_text(json.dumps(r))


if __name__ == "__main__":
    main()
