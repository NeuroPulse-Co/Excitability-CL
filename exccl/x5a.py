"""x5 stage A: lesion damage versus protection on the same channel sets (study x5-cnn-use-trace).

Building blocks, kept free of any experiment loop so they can be unit-tested:

* ``ProbeUnit``: ReLU whose channels can be mean- or zero-ablated, and which accumulates per-channel use, Taylor
  and activation sums while ``record`` is on.
* ``FreezableBN2d``: BatchNorm2d whose frozen channels are normalised with their stored statistics in training and
  never update them. With nothing frozen it equals ``nn.BatchNorm2d``.
* ``Freezer``: freezes a set of channels (incoming conv weights, BN affine + statistics, outgoing conv weights),
  masks their gradients, restores them from a snapshot after every optimiser step, and asserts bit-identity.
* measure computation (use, taylor, act, fisher, magnitude, oracle) and set construction.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .layers import _bcast, _unit_dims
from .resnet import ReducedResNet18

MEASURES = ("use", "taylor", "act", "fisher", "magnitude", "oracle")
BUDGETS = (0.10, 0.30, 0.50)


class ProbeUnit(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.d = d
        self.register_buffer("keep", torch.ones(d))    # 1 = intact, 0 = ablated
        self.register_buffer("fill", torch.zeros(d))   # value an ablated channel takes (mean or 0)
        self.sums = {k: torch.zeros(d) for k in ("use", "taylor", "act")}
        self.record = False
        self._h = None

    def forward(self, z):
        h = F.relu(z)
        if not bool(self.keep.all()):
            k = _bcast(self.keep, h)
            h = h * k + (1 - k) * _bcast(self.fill, h)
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


class FreezableBN2d(nn.BatchNorm2d):
    def __init__(self, c: int):
        super().__init__(c)
        self.register_buffer("frozen", torch.zeros(c, dtype=torch.bool))

    def forward(self, x):
        if not self.training:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)
        mean = x.mean((0, 2, 3))
        var = x.var((0, 2, 3), unbiased=False)
        n = x.numel() / x.shape[1]
        fz = self.frozen
        with torch.no_grad():
            upd_m = (1 - self.momentum) * self.running_mean + self.momentum * mean
            upd_v = (1 - self.momentum) * self.running_var + self.momentum * var * n / max(n - 1, 1)
            self.running_mean.copy_(torch.where(fz, self.running_mean, upd_m))
            self.running_var.copy_(torch.where(fz, self.running_var, upd_v))
        m = torch.where(fz, self.running_mean, mean)
        v = torch.where(fz, self.running_var, var)
        xh = (x - m[None, :, None, None]) / torch.sqrt(v[None, :, None, None] + self.eps)
        return xh * self.weight[None, :, None, None] + self.bias[None, :, None, None]


def make_model(n_heads: int = 2) -> ReducedResNet18:
    return ReducedResNet18(act=ProbeUnit, n_heads=n_heads, n_classes=5, norm=FreezableBN2d)


def units(model):
    return [u for u, _ in model.units]


def convs_in(feeders):
    return [f.module for f in feeders if isinstance(f.module, nn.Conv2d)]


def bns_in(feeders):
    return [f.module for f in feeders if isinstance(f.module, nn.BatchNorm2d)]


def outgoing(model, unit):
    """Conv modules whose input channels are ``unit``'s channels."""
    return [f.module for _, fs in model.units for f in fs if isinstance(f.module, nn.Conv2d) and f.in_unit is unit]


# --- measures --------------------------------------------------------------------------------------
def reset_sums(model):
    for u in units(model):
        for k in u.sums:
            u.sums[k].zero_()


def add_fisher(model, acc):
    """After a backward pass: add each channel's summed squared incoming conv-weight gradients to ``acc``."""
    for i, (u, fs) in enumerate(model.units):
        s = torch.zeros(u.d)
        for c in convs_in(fs):
            if c.weight.grad is not None:
                s += (c.weight.grad.detach() ** 2).flatten(1).sum(1).cpu()
        acc[i] += s


def magnitude(model):
    out = []
    for u, fs in model.units:
        s = torch.zeros(u.d)
        for c in convs_in(fs):
            s += c.weight.detach().abs().flatten(1).sum(1).cpu()
        out.append(s)
    return out


@torch.no_grad()
def channel_means(model, x, batch: int = 500):
    """Mean activation of every channel over images ``x`` (eval mode, intact network)."""
    model.eval()
    us = units(model)
    tot = [torch.zeros(u.d) for u in us]
    def hook(k):
        def f(mod, inp, out):  # must return None, or it would replace the module's output
            tot[k].add_(out.mean((2, 3)).sum(0).cpu())
        return f
    hooks = [u.register_forward_hook(hook(k)) for k, u in enumerate(us)]
    for i in range(0, len(x), batch):
        model(x[i:i + batch])
    for h in hooks:
        h.remove()
    return [t / len(x) for t in tot]


def set_ablation(model, sel, fill):
    """sel[i]: 0/1 per channel of unit layer i (1 = ablate); fill[i]: values for ablated channels."""
    for u, s, f in zip(units(model), sel, fill):
        u.keep.copy_(1 - s.to(u.keep.device))
        u.fill.copy_(f.to(u.fill.device))


def clear_ablation(model):
    for u in units(model):
        u.keep.fill_(1.0)
        u.fill.zero_()


@torch.no_grad()
def loss_acc(model, x, y, batch: int = 500):
    model.eval()
    tl, tc = 0.0, 0
    for i in range(0, len(x), batch):
        out = model(x[i:i + batch])
        tl += F.cross_entropy(out, y[i:i + batch], reduction="sum").item()
        tc += (out.argmax(1) == y[i:i + batch]).sum().item()
    return tl / len(x), 100.0 * tc / len(x)


def oracle(model, x, y, means):
    """Per channel: increase in loss on (x, y) when that single channel is mean-ablated."""
    base, _ = loss_acc(model, x, y)
    out = []
    zeros = [torch.zeros(u.d) for u in units(model)]
    for i, u in enumerate(units(model)):
        s = torch.zeros(u.d)
        for c in range(u.d):
            sel = [z.clone() for z in zeros]
            sel[i][c] = 1.0
            set_ablation(model, sel, means)
            s[c] = loss_acc(model, x, y)[0] - base
        out.append(s)
    clear_ablation(model)
    return out


def top_set(scores, frac):
    sel = []
    for s in scores:
        k = max(1, int(round(frac * len(s))))
        m = torch.zeros(len(s))
        m[torch.topk(s, k).indices] = 1.0
        sel.append(m)
    return sel


def random_set(dims, frac, gen):
    sel = []
    for d in dims:
        k = max(1, int(round(frac * d)))
        m = torch.zeros(d)
        m[torch.randperm(d, generator=gen)[:k]] = 1.0
        sel.append(m)
    return sel


# --- partial freeze with leak control -------------------------------------------------------------
class Freezer:
    """Freeze channel sets: incoming conv weights, BN affine and statistics, outgoing conv weights, and whole
    modules (old heads). ``mask_grads`` before each step, ``restore`` after it, ``check`` at the end."""

    def __init__(self, model, sel, frozen_modules=()):
        self.entries = []  # (tensor, bool mask of frozen entries, snapshot)
        masks: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        def add(t, m):
            key = id(t)
            if key in masks:
                masks[key] = (t, masks[key][1] | m)
            else:
                masks[key] = (t, m)

        for (u, fs), s in zip(model.units, sel):
            f = s.bool().to(next(model.parameters()).device)
            if not f.any():
                continue
            for c in convs_in(fs):
                add(c.weight, f.view(-1, 1, 1, 1).expand_as(c.weight))
            for b in bns_in(fs):
                add(b.weight, f)
                add(b.bias, f)
                b.frozen |= f
            for c in outgoing(model, u):
                add(c.weight, f.view(1, -1, 1, 1).expand_as(c.weight))
        for mod in frozen_modules:
            for p in mod.parameters():
                add(p, torch.ones_like(p, dtype=torch.bool))
        for t, m in masks.values():
            self.entries.append((t, m.clone(), t.detach().clone()))
        self.bns = [(b, b.running_mean.clone(), b.running_var.clone())
                    for b in model.modules() if isinstance(b, FreezableBN2d) and b.frozen.any()]

    def mask_grads(self):
        for t, m, _ in self.entries:
            if t.grad is not None:
                t.grad.masked_fill_(m, 0.0)

    @torch.no_grad()
    def restore(self):
        for t, m, snap in self.entries:
            t.copy_(torch.where(m, snap, t))

    def check(self):
        for t, m, snap in self.entries:
            assert torch.equal(t.detach()[m], snap[m]), "frozen parameter moved"
        for b, rm, rv in self.bns:
            f = b.frozen
            assert torch.equal(b.running_mean[f], rm[f]) and torch.equal(b.running_var[f], rv[f]), \
                "frozen BN statistics moved"
