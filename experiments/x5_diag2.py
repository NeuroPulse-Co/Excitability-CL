"""x5 second diagnostic (exploratory, 2026-12-15): can any per-unit protection stop forgetting in a CNN?

Follows x5_diag.py, whose part C found that hard-freezing the incoming weights of the top 30% of channels
(by any signal) protects no better than random. Here, with shared batch normalisation (standard BatchNorm2d),
10 epochs per task and seeds 0-4, the first two tasks of x5's Split CIFAR-100 order:

* Rank channels after task 1 by the use trace (EXC's signal), accumulated Taylor, or at random.
* Freeze the top 30, 50 or 70% of channels per layer while task 2 trains, in two modes:
    in     - the channel's incoming conv weights and its batch-norm affine parameters (EXC's gate, at p = 0)
    inout  - also its outgoing weights: every conv weight slice that reads from a frozen channel
* References: none (plain SGD), all (every shared layer frozen; shared batch-norm statistics still move),
  and EWC on task 1's Fisher at lambda 10, 100, 1000 and 10000.
Reports task-1 forgetting and task-2 accuracy (validation).

    python experiments/x5_diag2.py --seeds 0 1 2 3 4 --data DIR --out OUT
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x5_diag as D  # noqa: E402
from x1_link import EWCPenalty  # noqa: E402
from exccl.x5 import augment_fast, set_task, split_cifar100  # noqa: E402

D.EPOCHS = 10
FRACS = (0.3, 0.5, 0.7)
SIGS = ("use", "taylor", "random")
MODES = ("in", "inout")
LAMBDAS = (10.0, 100.0, 1000.0, 10000.0)


def gate_grads(model, frozen, mode):
    """frozen: {unit module: 0/1 tensor}. Zero the gradients of protected weights."""
    for u, feeders in model.units:
        keep_out = 1 - frozen[u]
        for f in feeders:
            for name in ("weight", "bias"):
                t = getattr(f.module, name, None)
                if t is None or t.grad is None:
                    continue
                g = keep_out.to(t.grad.device).view(-1, *([1] * (t.grad.dim() - 1)))
                if mode == "inout" and name == "weight" and t.grad.dim() == 4 and f.in_unit is not None:
                    keep_in = (1 - frozen[f.in_unit]).to(t.grad.device).view(1, -1, 1, 1)
                    g = g * keep_in
                t.grad.mul_(g)


def train2(model, task, k, g, dev, frozen=None, mode="in", ewc=None):
    set_task(model, k)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=D.LR, momentum=D.MOM)
    x, y = task.x_train.to(dev), task.y_train.to(dev)
    nb = len(x) // D.BATCH
    for _ in range(D.EPOCHS):
        order = torch.randperm(len(x), generator=g).to(dev)
        for i in range(nb):
            idx = order[i * D.BATCH:(i + 1) * D.BATCH]
            opt.zero_grad()
            loss = F.cross_entropy(model(augment_fast(x[idx], g)), y[idx])
            if ewc is not None:
                loss = loss + ewc.penalty()
            loss.backward()
            if frozen is not None:
                gate_grads(model, frozen, mode)
            opt.step()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device
    t1, t2 = split_cifar100("main", a.data)[:2]
    res = []
    for seed in a.seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed + 11)
        base = D.make("shared").to(dev)
        D.train(base, t1, 0, g, dev, probe=True)
        acc1 = D.task_acc(base, t1, 0, dev)
        units = [u for u, _ in base.units]
        score = {"use": [u.sums["use"].clone() for u in units], "taylor": [u.sums["taylor"].clone() for u in units]}
        state = copy.deepcopy(base.state_dict())
        r = {"seed": seed, "acc1": acc1, "runs": {}}

        def run(name, frozen_layers=None, mode="in", lam=None):
            m = D.make("shared").to(dev)
            m.load_state_dict(state)
            mu = [u for u, _ in m.units]
            frozen = None if frozen_layers is None else {u: f for u, f in zip(mu, frozen_layers)}
            ewc = None
            if lam is not None:
                set_task(m, 0)
                ewc = EWCPenalty(m, t1, lam, dev)
            g2 = torch.Generator().manual_seed(seed + 99)
            train2(m, t2, 1, g2, dev, frozen, mode, ewc)
            r["runs"][name] = {"forgetting": acc1 - D.task_acc(m, t1, 0, dev), "acc2": D.task_acc(m, t2, 1, dev)}

        run("none")
        run("all", [torch.ones(u.d) for u in units], "inout")
        for lam in LAMBDAS:
            run(f"ewc_{lam:g}", lam=lam)
        for frac in FRACS:
            for sig in SIGS:
                if sig == "random":
                    sel = D.top_per_layer(score["use"], frac, torch.Generator().manual_seed(seed + 5))
                else:
                    sel = D.top_per_layer(score[sig], frac)
                for mode in MODES:
                    run(f"{sig}_{int(frac * 100)}_{mode}", sel, mode)
        r["seconds"] = time.time() - t0
        res.append(r)
        print(json.dumps(r), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "x5_diag2.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
