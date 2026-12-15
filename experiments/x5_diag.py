"""x5 pre-registration diagnostic (exploratory, 2026-12-15): why did the use trace not protect in x1 Part B's CNN?

Two Split CIFAR-100 tasks (the first two of x5's main order), reduced ResNet-18, plain SGD. Validation only.

A. Signals. While task 1 trains, each channel accumulates: use (firing rate x mean|dL/dh|, x1's trace),
   use_late (the same, last half of training only), act (mean|h|), taylor (mean|h.dL/dh|). After task 1, on the
   training images: act_end, taylor_end and fisher_end (summed squared gradient of the channel's incoming weights).
   - early: share of each channel's use trace gathered in the first 20% of steps (is the trace mostly early noise?)
   - lesion: per layer, silence the top 10% of channels by each signal; task-1 accuracy drop vs random 10% sets.
B. Where forgetting comes from. Train task 2 with plain SGD and measure task-1 forgetting with shared batch-norm
   statistics, with task 1's statistics restored afterwards, and with per-task statistics.
C. Can channel-level protection work at all? With per-task statistics, freeze the incoming weights of the top 30%
   of channels per layer (by each signal, or random) while training task 2. Report task-1 forgetting and task-2
   accuracy. "all" freezes every shared layer (only the new head learns).

    python experiments/x5_diag.py --seeds 0 1 2 --out OUT
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.layers import _bcast, _unit_dims  # noqa: E402
from exccl.metrics import accuracy  # noqa: E402
from exccl.resnet import ReducedResNet18  # noqa: E402
from exccl.x5 import TaskBatchNorm2d, augment_fast, set_task, split_cifar100  # noqa: E402

EPOCHS, BATCH, LR, MOM = 5, 64, 0.03, 0.9
SIGNALS = ("use", "use_late", "act", "taylor", "act_end", "taylor_end", "fisher_end")


class ProbeReLU(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.register_buffer("mask", torch.ones(d))
        self.register_buffer("p", torch.ones(d))
        self.sums = {k: torch.zeros(d) for k in ("use", "use_late", "act", "taylor", "use_early")}
        self.record, self.late, self.early, self._h = False, False, False, None

    def forward(self, z):
        h = F.relu(z) * _bcast(self.mask, z)
        if self.record and h.requires_grad:
            self._h = h.detach()
            h.register_hook(self._grab)
        return h

    def _grab(self, g):
        h, g = self._h, g.detach()
        dims = _unit_dims(h)
        use = ((h > 0).float().mean(dims) * g.abs().mean(dims)).cpu()
        self.sums["use"] += use
        if self.late:
            self.sums["use_late"] += use
        if self.early:
            self.sums["use_early"] += use
        self.sums["act"] += h.abs().mean(dims).cpu()
        self.sums["taylor"] += (h * g).abs().mean(dims).cpu()
        self._h = None


def make(bn: str):
    norm = (lambda c: TaskBatchNorm2d(c, 2)) if bn == "pertask" else nn.BatchNorm2d
    return ReducedResNet18(act=ProbeReLU, n_heads=2, n_classes=5, norm=norm)


def train(model, task, k, g, device, gate=False, probe=False):
    set_task(model, k)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOM)
    x, y = task.x_train.to(device), task.y_train.to(device)
    nb = len(x) // BATCH
    total, step = EPOCHS * nb, 0
    units = [u for u, _ in model.units]
    for _ in range(EPOCHS):
        order = torch.randperm(len(x), generator=g).to(device)
        for i in range(nb):
            for u in units:
                u.record = probe
                u.late = step >= total // 2
                u.early = step < total // 5
            idx = order[i * BATCH:(i + 1) * BATCH]
            opt.zero_grad()
            F.cross_entropy(model(augment_fast(x[idx], g)), y[idx]).backward()
            if gate:
                for u, feeders in model.units:
                    for f in feeders:
                        for name in ("weight", "bias"):
                            t = getattr(f.module, name, None)
                            if t is not None and t.grad is not None:
                                t.grad.mul_(u.p.view(-1, *([1] * (t.grad.dim() - 1))))
            opt.step()
            step += 1
    for u in units:
        u.record = False


def end_signals(model, task, device, n=1024):
    """act_end, taylor_end, fisher_end per channel, on training images, task-1 statistics, no update."""
    set_task(model, 0)
    model.eval()
    units = [u for u, _ in model.units]
    acc = {u: {"act_end": torch.zeros(u.d), "taylor_end": torch.zeros(u.d), "fisher_end": torch.zeros(u.d)}
           for u in units}
    hs = {}

    def fwd_hook(u):
        def f(mod, inp, out):
            out.retain_grad()
            hs[u] = out
        return f
    hooks = [u.register_forward_hook(fwd_hook(u)) for u in units]
    x, y = task.x_train[:n].to(device), task.y_train[:n].to(device)
    with torch.enable_grad():
        for i in range(0, n, BATCH):
            model.zero_grad()
            F.cross_entropy(model(x[i:i + BATCH]), y[i:i + BATCH]).backward()
            for u, feeders in model.units:
                h, gr = hs[u].detach(), hs[u].grad.detach()
                dims = _unit_dims(h)
                acc[u]["act_end"] += h.abs().mean(dims).cpu()
                acc[u]["taylor_end"] += (h * gr).abs().mean(dims).cpu()
                w = feeders[0].module.weight.grad
                acc[u]["fisher_end"] += (w ** 2).flatten(1).sum(1).cpu()
    for h in hooks:
        h.remove()
    model.zero_grad()
    return acc


def scores(model, end):
    out = {}
    for s in SIGNALS:
        out[s] = [end[u][s] if s.endswith("_end") else u.sums[s].clone() for u, _ in model.units]
    return out


def set_masks(model, sel):
    for (u, _), m in zip(model.units, sel):
        u.mask.copy_(m)


def top_per_layer(score_layers, frac, gen=None):
    sel = []
    for s in score_layers:
        k = max(1, int(round(frac * len(s))))
        idx = torch.randperm(len(s), generator=gen)[:k] if gen is not None else torch.topk(s, k).indices
        m = torch.zeros(len(s))
        m[idx] = 1.0
        sel.append(m)
    return sel


def task_acc(model, task, k, device):
    set_task(model, k)
    return accuracy(model, task.x_val.to(device), task.y_val.to(device), batch=500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device
    t1, t2 = split_cifar100("main", a.data)[:2]
    res = []
    for seed in a.seeds:
        t0 = time.time()
        r = {"seed": seed}
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed + 11)
        base = make("pertask").to(dev)
        train(base, t1, 0, g, dev, probe=True)
        r["acc1"] = task_acc(base, t1, 0, dev)
        end = end_signals(base, t1, dev)
        sc = scores(base, end)
        # A: early share and lesions
        use = torch.cat(sc["use"]); early = torch.cat([u.sums["use_early"] for u, _ in base.units])
        r["use_early_share"] = float((early.sum() / use.sum()))
        flat = {s: torch.cat(v).numpy() for s, v in sc.items()}
        r["spearman_vs_taylor_end"] = {s: float(stats.spearmanr(flat[s], flat["taylor_end"])[0]) for s in SIGNALS}
        r["lesion_drop"] = {}
        for s in SIGNALS:
            set_masks(base, [1 - m for m in top_per_layer(sc[s], 0.10)])
            r["lesion_drop"][s] = r["acc1"] - task_acc(base, t1, 0, dev)
        gen = torch.Generator().manual_seed(seed)
        drops = []
        for _ in range(10):
            set_masks(base, [1 - m for m in top_per_layer(sc["use"], 0.10, gen)])
            drops.append(r["acc1"] - task_acc(base, t1, 0, dev))
        r["lesion_drop"]["random"] = float(np.mean(drops))
        set_masks(base, [torch.ones(u.d) for u, _ in base.units])
        state = copy.deepcopy(base.state_dict())
        # B: where forgetting comes from (plain SGD on task 2)
        shared = make("shared").to(dev)
        torch.manual_seed(seed)
        g1 = torch.Generator().manual_seed(seed + 11)
        train(shared, t1, 0, g1, dev)
        a1 = task_acc(shared, t1, 0, dev)
        bn_t1 = {n: b.clone() for n, b in shared.named_buffers() if "running" in n}
        g2 = torch.Generator().manual_seed(seed + 99)
        train(shared, t2, 1, g2, dev)
        after = task_acc(shared, t1, 0, dev)
        bn_t2 = {n: b.clone() for n, b in shared.named_buffers() if "running" in n}
        sd = shared.state_dict(); sd.update(bn_t1); shared.load_state_dict(sd)
        restored = task_acc(shared, t1, 0, dev)
        r["B"] = {"shared_forgetting": a1 - after, "shared_forgetting_bn_restored": a1 - restored, "acc1_shared": a1}
        # C: hard channel freezing with per-task statistics
        r["C"] = {}
        variants = ["none", "all", "random"] + list(SIGNALS)
        for v in variants:
            m = make("pertask").to(dev)
            m.load_state_dict(state)
            if v == "none":
                gate = False
            else:
                gate = True
                if v == "all":
                    sel = [torch.ones(u.d) for u, _ in m.units]
                elif v == "random":
                    sel = top_per_layer(sc["use"], 0.30, torch.Generator().manual_seed(seed + 5))
                else:
                    sel = top_per_layer(sc[v], 0.30)
                for (u, _), s in zip(m.units, sel):
                    u.p.copy_(1 - s)
            g2 = torch.Generator().manual_seed(seed + 99)
            train(m, t2, 1, g2, dev, gate=gate)
            r["C"][v] = {"forgetting": r["acc1"] - task_acc(m, t1, 0, dev), "acc2": task_acc(m, t2, 1, dev)}
        r["seconds"] = time.time() - t0
        res.append(r)
        print(json.dumps(r), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "x5_diag.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
