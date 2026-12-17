"""x5 stage A (pre-registered, study x5-cnn-use-trace): lesion damage versus protection on the same channel sets.

For each (task pair, seed): train the first task, compute six importance measures on its training images, build
the top set of each measure and 20 random sets at budgets 10/30/50% per layer. For every set: lesion damage
(mean-ablation; zero-ablation secondary) on the first task's validation images, then train the second task with the
set frozen under leak control and record the first task's forgetting. One JSON file per (pair, seed); finished
files are skipped, so the job can be restarted.

    python experiments/x5_stageA.py --seeds 42 43 44 45 46 --pairs 0 1 --data DIR --out OUT
    python experiments/x5_stageA.py --timing --data DIR --out OUT     # cost only; prints seconds, no results
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl import x5a as A  # noqa: E402
from exccl.x5 import augment_fast, set_task, split_cifar100  # noqa: E402

EPOCHS, BATCH, LR, MOM = 10, 64, 0.03, 0.9
PAIRS = {0: (0, 1), 1: (2, 3)}   # task pairs (1,2) and (3,4) of the main split
N_RANDOM = 20


def train_task(model, task, head, g, dev, freezer=None, probe=False, fisher=None):
    set_task(model, head)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOM, weight_decay=0.0)
    x, y = task.x_train.to(dev), task.y_train.to(dev)
    nb = len(x) // BATCH
    for u in A.units(model):
        u.record = probe
    for _ in range(EPOCHS):
        order = torch.randperm(len(x), generator=g).to(dev)
        for i in range(nb):
            idx = order[i * BATCH:(i + 1) * BATCH]
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(augment_fast(x[idx], g)), y[idx]).backward()
            if fisher is not None:
                A.add_fisher(model, fisher)
            if freezer is not None:
                freezer.mask_grads()
            opt.step()
            if freezer is not None:
                freezer.restore()
    for u in A.units(model):
        u.record = False


def val_acc(model, task, head, dev):
    set_task(model, head)
    return A.loss_acc(model, task.x_val.to(dev), task.y_val.to(dev))[1]


def run_pair_seed(tasks, pair, seed, dev, timing=False):
    t0 = time.time()
    ta, tb = (tasks[i] for i in PAIRS[pair])
    torch.manual_seed(seed)
    base = A.make_model().to(dev)
    g = torch.Generator().manual_seed(seed + 11)
    fisher = [torch.zeros(u.d) for u in A.units(base)]
    train_task(base, ta, 0, g, dev, probe=True, fisher=fisher)
    set_task(base, 0)
    xa, ya = ta.x_train.to(dev), ta.y_train.to(dev)
    acc_a = val_acc(base, ta, 0, dev)
    means = A.channel_means(base, xa)
    zeros = [torch.zeros(u.d) for u in A.units(base)]
    scores = {k: [u.sums[k].clone() for u in A.units(base)] for k in ("use", "taylor", "act")}
    scores["fisher"] = fisher
    scores["magnitude"] = A.magnitude(base)
    t_or = time.time()
    scores["oracle"] = A.oracle(base, xa, ya, means)
    t_or = time.time() - t_or
    state = copy.deepcopy(base.state_dict())
    dims = [u.d for u in A.units(base)]

    sets = []
    for b in A.BUDGETS:
        for m in A.MEASURES:
            sets.append({"kind": m, "budget": b, "sel": A.top_set(scores[m], b)})
        gen = torch.Generator().manual_seed(seed * 1000 + pair * 100 + int(b * 100))
        for r in range(N_RANDOM):
            sets.append({"kind": "random", "budget": b, "rep": r, "sel": A.random_set(dims, b, gen)})

    def lesion(sel, fill):
        A.set_ablation(base, sel, fill)
        a = val_acc(base, ta, 0, dev)
        A.clear_ablation(base)
        return acc_a - a

    def protect(sel):
        m = A.make_model().to(dev)
        m.load_state_dict(state)
        fr = A.Freezer(m, sel, frozen_modules=[m.heads[0]]) if sel is not None else None
        g2 = torch.Generator().manual_seed(seed + 99)
        torch.manual_seed(seed + 7)
        train_task(m, tb, 1, g2, dev, freezer=fr)
        if fr is not None:
            fr.check()
        return acc_a - val_acc(m, ta, 0, dev), val_acc(m, tb, 1, dev)

    out = {"pair": pair, "tasks": PAIRS[pair], "seed": seed, "acc_a": acc_a, "oracle_seconds": t_or}
    t1 = time.time()
    f_none, acc_b_none = protect(None)
    out["none"] = {"forgetting": f_none, "acc_b": acc_b_none}
    out["seconds_per_protect"] = time.time() - t1
    f_all, acc_b_all = protect([torch.ones(d) for d in dims])
    out["all"] = {"forgetting": f_all, "acc_b": acc_b_all}
    assert abs(f_all) < 0.1, f"leak: all-frozen forgetting {f_all}"
    if timing:
        return {"seconds_task_a_and_measures": t1 - t0 - 0, "oracle_seconds": t_or,
                "seconds_per_protect": out["seconds_per_protect"],
                "projected_seconds_per_pair_seed": (t1 - t0) + out["seconds_per_protect"] * (len(sets) + 2),
                "n_sets": len(sets)}
    rows = []
    for s in sets:
        f, ab = protect(s["sel"])
        rows.append({"kind": s["kind"], "budget": s["budget"], "rep": s.get("rep"),
                     "size": [int(v.sum()) for v in s["sel"]],
                     "lesion": lesion(s["sel"], means), "lesion_zero": lesion(s["sel"], zeros),
                     "forgetting": f, "protection": f_none - f, "acc_b": ab})
    out["sets"] = rows
    out["seconds"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    ap.add_argument("--pairs", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--timing", action="store_true")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = split_cifar100("main", a.data)
    if a.timing:
        r = run_pair_seed(tasks, 0, 0, a.device, timing=True)   # seed 0: not a confirmation seed
        (out / "timing.json").write_text(json.dumps(r, indent=1))
        print(json.dumps(r), flush=True)
        return
    for pair in a.pairs:
        for seed in a.seeds:
            f = out / f"stageA_p{pair}_s{seed}.json"
            if f.exists():
                continue
            r = run_pair_seed(tasks, pair, seed, a.device)
            f.write_text(json.dumps(r))
            print(f"done pair {pair} seed {seed} in {r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
