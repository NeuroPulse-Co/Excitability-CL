"""Hard Attention to the Task (HAT; Serra et al., ICML 2018), adapted to the reduced ResNet.

A gate per unit (channel) and task, a = sigmoid(s * e_t), multiplies the unit's
output. Following the paper: s is annealed from 1/s_max to s_max within each
epoch; the loss adds c * (gates used now that were free before) / (free before);
weight gradients are scaled by 1 - min(previous-task gate of the output unit,
previous-task gate of the input unit); embedding gradients are compensated for
the annealing and clamped; after each task the cumulative gate is max(old, new).
Defaults are the paper's: s_max = 400, c = 0.75, embedding clamp 6, cosh clamp 50.
For residual blocks, a block's output unit owns conv2/bn2 and the shortcut
conv/bn; each conv's input unit is the unit layer that feeds it (exccl.resnet).
"""
from __future__ import annotations

import torch
from torch import nn

THRES_COSH, THRES_EMB = 50.0, 6.0


class HATGate(nn.Module):
    def __init__(self, c: int, n_tasks: int):
        super().__init__()
        self.emb = nn.Embedding(n_tasks, c)
        nn.init.normal_(self.emb.weight, 0.0, 1.0)
        self.register_buffer("prev", torch.zeros(c))  # cumulative gate of earlier tasks
        self.task, self.s = 0, 1.0

    def gate(self, s: float | None = None) -> torch.Tensor:
        return torch.sigmoid((self.s if s is None else s) * self.emb.weight[self.task])

    def forward(self, z):
        return torch.relu(z) * self.gate().view(1, -1, 1, 1)


class HAT:
    def __init__(self, model, s_max: float = 400.0, c: float = 0.75):
        self.model, self.s_max, self.c = model, s_max, c
        self.gates = [(u, feeders) for u, feeders in model.units]

    def set(self, task: int, s: float) -> None:
        self.model.task = task
        for g, _ in self.gates:
            g.task, g.s = task, s

    def anneal(self, batch: int, n_batches: int) -> float:
        frac = batch / max(1, n_batches - 1)
        return 1.0 / self.s_max + (self.s_max - 1.0 / self.s_max) * frac

    def reg(self) -> torch.Tensor:
        num, den = 0.0, torch.zeros(())
        for g, _ in self.gates:
            a, free = g.gate(), 1.0 - g.prev
            num = num + (a * free).sum()
            den = den + free.sum()
        return self.c * num / torch.clamp(den, min=1e-6)  # nothing free -> 0

    @torch.no_grad()
    def condition(self, s: float) -> None:
        for g, feeders in self.gates:
            for f in feeders:
                w = f.module.weight
                if w.grad is None:
                    continue
                if w.dim() == 4 and f.in_unit is not None:
                    keep = 1.0 - torch.minimum(g.prev.view(-1, 1), f.in_unit.prev.view(1, -1))
                    w.grad.mul_(keep.view(*keep.shape, 1, 1))
                else:
                    w.grad.mul_((1.0 - g.prev).view(-1, *([1] * (w.dim() - 1))))
                b = getattr(f.module, "bias", None)
                if b is not None and b.grad is not None:
                    b.grad.mul_(1.0 - g.prev)
            e = g.emb.weight
            if e.grad is not None:
                num = torch.cosh(torch.clamp(s * e, -THRES_COSH, THRES_COSH)) + 1
                den = torch.cosh(e) + 1
                e.grad.mul_(self.s_max / s * num / den)

    @torch.no_grad()
    def clamp(self) -> None:
        for g, _ in self.gates:
            g.emb.weight.clamp_(-THRES_EMB, THRES_EMB)

    @torch.no_grad()
    def consolidate(self) -> None:
        for g, _ in self.gates:
            g.prev.copy_(torch.maximum(g.prev, g.gate(self.s_max)))
