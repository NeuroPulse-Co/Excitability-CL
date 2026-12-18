"""x5 stage B: leak-free isolation over a task stream (study x5-cnn-use-trace).

Two isolation families share one design: things (channels, or weights for PackNet) are free or owned by one task;
a task trains on free things and on things owned by earlier tasks, but cannot change anything both of whose ends
are owned by earlier tasks; at the end of task t a share of the free things becomes owned by t, the task is
retrained briefly with every unowned thing masked, and task s is always evaluated with only things owned by tasks
<= s. Each task has its own batch-norm statistics and affine parameters, and its own head.

* ``IsoUnit``: ReLU with a per-channel 0/1 mask (and use/taylor/act sums while recording).
* ``TaskBN2d``: per-task statistics and affine parameters; only the current task's row trains.
* ``ChannelIso``: channel ownership with residual groups, gradient masks, snapshot restore, the logit check.
* ``WeightIso``: PackNet at weight level (magnitude), with the same rules.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .layers import _bcast, _unit_dims
from .resnet import ReducedResNet18

ISO_MEASURES = ("use", "taylor", "act", "fisher", "magnitude", "random")


class IsoUnit(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.d = d
        self.register_buffer("mask", torch.ones(d))
        self.sums = {k: torch.zeros(d) for k in ("use", "taylor", "act")}
        self.record = False
        self._h = None

    def forward(self, z):
        h = F.relu(z) * _bcast(self.mask, z)
        if self.record and h.requires_grad:
            self._h = h.detach()
            h.register_hook(self._grab)
        return h

    def _grab(self, g):
        h, g = self._h, g.detach()
        dims = _unit_dims(h)
        self.sums["use"] += ((h > 0).float().mean(dims) * g.abs().mean(dims)).cpu()
        self.sums["taylor"] += (h * g).abs().mean(dims).cpu()
        self.sums["act"] += h.mean(dims).cpu()
        self._h = None


class TaskBN2d(nn.Module):
    """Batch norm with one row of statistics and affine parameters per task."""

    def __init__(self, c: int, n_tasks: int, momentum: float = 0.1, eps: float = 1e-5):
        super().__init__()
        self.c, self.momentum, self.eps, self.task = c, momentum, eps, 0
        self.weight = nn.Parameter(torch.ones(n_tasks, c))
        self.bias = nn.Parameter(torch.zeros(n_tasks, c))
        self.register_buffer("rm", torch.zeros(n_tasks, c))
        self.register_buffer("rv", torch.ones(n_tasks, c))

    def forward(self, x):
        t = self.task
        w, b = self.weight[t], self.bias[t]
        if self.training:
            mean = x.mean((0, 2, 3))
            var = x.var((0, 2, 3), unbiased=False)
            n = x.numel() / x.shape[1]
            with torch.no_grad():
                self.rm[t].mul_(1 - self.momentum).add_(self.momentum * mean)
                self.rv[t].mul_(1 - self.momentum).add_(self.momentum * var * n / max(n - 1, 1))
        else:
            mean, var = self.rm[t], self.rv[t]
        xh = (x - mean[None, :, None, None]) / torch.sqrt(var[None, :, None, None] + self.eps)
        return xh * w[None, :, None, None] + b[None, :, None, None]

    @torch.no_grad()
    def init_row(self, t: int) -> None:
        """Start task t's row from task t-1's."""
        if t > 0:
            for p in (self.weight, self.bias, self.rm, self.rv):
                p[t].copy_(p[t - 1])


def make_model(n_tasks: int, n_classes: int) -> ReducedResNet18:
    return ReducedResNet18(act=IsoUnit, n_heads=n_tasks, n_classes=n_classes, norm=lambda c: TaskBN2d(c, n_tasks))


def set_task(model, t: int) -> None:
    model.task = t
    for m in model.modules():
        if isinstance(m, TaskBN2d):
            m.task = t


def convs(model):
    return [m for m in model.modules() if isinstance(m, nn.Conv2d)]


def task_bns(model):
    return [m for m in model.modules() if isinstance(m, TaskBN2d)]


def residual_groups(model) -> list[list[int]]:
    """Indices into model.units of unit layers whose channels must share an owner (identity shortcuts)."""
    idx = {id(u): i for i, (u, _) in enumerate(model.units)}
    parent = list(range(len(model.units)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    prev = model.units[0][0]
    for b in model.blocks:
        if len(b.shortcut) == 0:  # identity: block output channel j = ... + input channel j
            parent[find(idx[id(b.act2)])] = find(idx[id(prev)])
        prev = b.act2
    groups: dict[int, list[int]] = {}
    for i in range(len(model.units)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values())


def share(n_free: int, t: int, n_total_tasks: int) -> int:
    """Channels (or weights) task t (0-based) takes: 1/(T-t) of the free ones; the last task takes all."""
    left = n_total_tasks - t
    return n_free if left <= 1 else int(math.floor(n_free / left + 0.5))


class _Snap:
    """Frozen entries of tensors: mask gradients before a step, restore after it, check bit-identity."""

    def __init__(self):
        self.items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def set(self, pairs):
        self.items = [(t, m.clone(), t.detach().clone()) for t, m in pairs if bool(m.any())]

    def mask_grads(self):
        for t, m, _ in self.items:
            if t.grad is not None:
                t.grad.masked_fill_(m, 0.0)

    @torch.no_grad()
    def restore(self):
        for t, m, s in self.items:
            t.copy_(torch.where(m, s, t))

    def check(self):
        for t, m, s in self.items:
            assert torch.equal(t.detach()[m], s[m]), "frozen entry moved"


class _IsoBase:
    def __init__(self, model, n_total_tasks: int):
        self.model, self.T = model, n_total_tasks
        self.snap = _Snap()
        self.ref: dict[int, torch.Tensor] = {}

    def frozen_common(self, t: int):
        """Heads of earlier tasks; earlier tasks' BN rows (affine)."""
        pairs = []
        for s in range(t):
            for p in self.model.heads[s].parameters():
                pairs.append((p, torch.ones_like(p, dtype=torch.bool)))
        for bn in task_bns(self.model):
            m = torch.zeros_like(bn.weight, dtype=torch.bool)
            m[:t] = True
            pairs += [(bn.weight, m), (bn.bias, m)]
        return pairs

    def bn_stats_snapshot(self, t: int):
        return [(bn, bn.rm[:t].clone(), bn.rv[:t].clone()) for bn in task_bns(self.model)]

    @torch.no_grad()
    def record_reference(self, s: int, x: torch.Tensor):
        """Store task s's logits on images x (call at the end of task s)."""
        self.eval_mode(s)
        self.ref[s] = (x, self.model(x).detach().clone())

    @torch.no_grad()
    def check_references(self, tol: float = 1e-4):
        """Every earlier task's logits must be unchanged (max diff <= tol, identical predictions)."""
        worst = 0.0
        for s, (x, ref) in self.ref.items():
            self.eval_mode(s)
            out = self.model(x)
            d = float((out - ref).abs().max())
            worst = max(worst, d)
            assert d <= tol and torch.equal(out.argmax(1), ref.argmax(1)), f"leak: task {s} logits moved by {d}"
        return worst


class ChannelIso(_IsoBase):
    def __init__(self, model, n_total_tasks: int):
        super().__init__(model, n_total_tasks)
        self.units = [u for u, _ in model.units]
        self.groups = residual_groups(model)
        dev = next(model.parameters()).device
        self.owner = [torch.full((u.d,), -1, dtype=torch.long, device=dev) for u in self.units]
        self.in_unit: dict[int, nn.Module | None] = {}
        self.out_unit: dict[int, nn.Module] = {}
        for u, fs in model.units:
            for f in fs:
                if isinstance(f.module, nn.Conv2d):
                    self.in_unit[id(f.module)] = f.in_unit
                    self.out_unit[id(f.module)] = u
        self.uidx = {id(u): i for i, u in enumerate(self.units)}

    # masks ----------------------------------------------------------------------------------------
    def _set_masks(self, active):
        for u, o in zip(self.units, self.owner):
            u.mask.copy_(active(o).float())

    def train_mode(self, t: int):
        """Training task t: free channels and channels owned by earlier tasks are active."""
        self._set_masks(lambda o: (o == -1) | (o < t))
        set_task(self.model, t)
        self.model.train()

    def retrain_mode(self, t: int):
        self._set_masks(lambda o: (o >= 0) & (o <= t))
        set_task(self.model, t)
        self.model.train()

    def eval_mode(self, s: int):
        self._set_masks(lambda o: (o >= 0) & (o <= s))
        set_task(self.model, s)
        self.model.eval()

    # freezing -------------------------------------------------------------------------------------
    def freeze_for(self, t: int):
        """While training task t: a conv weight is frozen iff both its endpoints are owned by tasks < t."""
        pairs = self.frozen_common(t)
        for c in convs(self.model):
            o_out = self.owner[self.uidx[id(self.out_unit[id(c)])]]
            old_out = (o_out >= 0) & (o_out < t)
            iu = self.in_unit[id(c)]
            if iu is None:  # the image: always "owned"
                old_in = torch.ones(c.weight.shape[1], dtype=torch.bool, device=o_out.device)
            else:
                o_in = self.owner[self.uidx[id(iu)]]
                old_in = (o_in >= 0) & (o_in < t)
            m = old_out.view(-1, 1, 1, 1) & old_in.view(1, -1, 1, 1)
            pairs.append((c.weight, m.expand_as(c.weight)))
        self.snap.set(pairs)
        self.stats = self.bn_stats_snapshot(t)

    def check_frozen(self):
        self.snap.check()
        for bn, rm, rv in self.stats:
            k = rm.shape[0]
            assert torch.equal(bn.rm[:k], rm) and torch.equal(bn.rv[:k], rv), "earlier BN statistics moved"

    # selection ------------------------------------------------------------------------------------
    def select(self, t: int, scores: list[torch.Tensor], gen: torch.Generator | None = None):
        """End of task t: per residual group, the top share of free channels by group score become owned by t.
        ``scores`` are per unit layer; a group's score sums each member layer's scores over that layer's mean.
        With ``gen``, scores are ignored and the choice is random."""
        for g in self.groups:
            o = self.owner[g[0]]
            free = (o == -1).nonzero().flatten()
            k = share(len(free), t, self.T)
            if k == 0:
                continue
            if gen is not None:
                pick = free[torch.randperm(len(free), generator=gen)[:k].to(free.device)]
            else:
                s = sum(scores[i] / (scores[i].mean() + 1e-12) for i in g).to(o.device)
                pick = free[torch.topk(s[free], k).indices]
            for i in g:
                self.owner[i][pick] = t

    def owned_fraction(self):
        tot = sum(len(o) for o in self.owner)
        return float(sum(int((o >= 0).sum()) for o in self.owner)) / tot


class WeightIso(_IsoBase):
    """PackNet: per-weight ownership of conv weights, magnitude selection, the same task rules."""

    def __init__(self, model, n_total_tasks: int):
        super().__init__(model, n_total_tasks)
        self.cs = convs(model)
        self.owner = [torch.full_like(c.weight, -1, dtype=torch.long) for c in self.cs]
        self.wmask = [torch.ones_like(c.weight) for c in self.cs]

    def _set(self, active):
        for i, (c, o) in enumerate(zip(self.cs, self.owner)):
            self.wmask[i] = active(o).float()

    def apply_masks(self):
        """Install the masks: conv forward uses weight * mask (functional reparametrisation)."""
        for c, m in zip(self.cs, self.wmask):
            c._iso_mask = m
            if not hasattr(c, "_iso_forward"):
                c._iso_forward = True

                def fwd(x, c=c):
                    return c._conv_forward(x, c.weight * c._iso_mask, c.bias)
                c.forward = fwd

    def train_mode(self, t):
        self._set(lambda o: (o == -1) | (o < t)); self.apply_masks()
        set_task(self.model, t); self.model.train()
        for u, _ in self.model.units:
            u.mask.fill_(1.0)

    def retrain_mode(self, t):
        self._set(lambda o: (o >= 0) & (o <= t)); self.apply_masks()
        set_task(self.model, t); self.model.train()

    def eval_mode(self, s):
        self._set(lambda o: (o >= 0) & (o <= s)); self.apply_masks()
        set_task(self.model, s); self.model.eval()

    def freeze_for(self, t):
        pairs = self.frozen_common(t)
        for c, o in zip(self.cs, self.owner):
            pairs.append((c.weight, (o >= 0) & (o < t)))
        self.snap.set(pairs)
        self.stats = self.bn_stats_snapshot(t)

    check_frozen = ChannelIso.check_frozen

    @torch.no_grad()
    def select(self, t, scores=None, gen=None):
        for c, o in zip(self.cs, self.owner):
            free = (o == -1).flatten().nonzero().flatten()
            k = share(len(free), t, self.T)
            if k == 0:
                continue
            mag = c.weight.detach().abs().flatten()[free]
            pick = free[torch.topk(mag, k).indices]
            o.view(-1)[pick] = t

    def owned_fraction(self):
        tot = sum(o.numel() for o in self.owner)
        return float(sum(int((o >= 0).sum()) for o in self.owner)) / tot
