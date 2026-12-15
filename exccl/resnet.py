"""Reduced ResNet-18 (20 base channels, as in GEM / A-GEM) with configurable units.

Every ReLU position is a *unit layer* whose channels are the units EXC, HAT and
the lesion masks act on. The network records, for each unit layer, which
modules feed its channels and which unit layer feeds each conv's input
channels. EXC uses the feeders to scale gradients; HAT also needs the input
units to condition conv weights.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Feeder:
    module: nn.Module          # conv or batch-norm whose output channels are this unit layer's channels
    in_unit: nn.Module | None  # unit layer feeding the conv's input channels (None: image, or BN)


class BasicBlock(nn.Module):
    def __init__(self, cin: int, planes: int, stride: int, act: Callable[[int], nn.Module], reg: list,
                 norm: Callable[[int], nn.Module] = nn.BatchNorm2d):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, planes, 3, stride, 1, bias=False)
        self.bn1 = norm(planes)
        self.act1 = act(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = norm(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or cin != planes:
            self.shortcut = nn.Sequential(nn.Conv2d(cin, planes, 1, stride, bias=False), norm(planes))
        self.act2 = act(planes)
        self._reg = reg

    def register(self, in_unit: nn.Module) -> nn.Module:
        self._reg.append((self.act1, [Feeder(self.conv1, in_unit), Feeder(self.bn1, None)]))
        out = [Feeder(self.conv2, self.act1), Feeder(self.bn2, None)]
        if len(self.shortcut):
            out += [Feeder(self.shortcut[0], in_unit), Feeder(self.shortcut[1], None)]
        self._reg.append((self.act2, out))
        return self.act2

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out)) + self.shortcut(x)
        return self.act2(out)


class ReducedResNet18(nn.Module):
    """Multi-head reduced ResNet-18; `task` selects the output head (task-incremental)."""

    def __init__(self, act: Callable[[int], nn.Module] = lambda c: nn.ReLU(), n_heads: int = 2,
                 n_classes: int = 5, nf: int = 20, norm: Callable[[int], nn.Module] = nn.BatchNorm2d):
        super().__init__()
        self.units: list[tuple[nn.Module, list[Feeder]]] = []
        self.conv1 = nn.Conv2d(3, nf, 3, 1, 1, bias=False)
        self.bn1 = norm(nf)
        self.act1 = act(nf)
        self.units.append((self.act1, [Feeder(self.conv1, None), Feeder(self.bn1, None)]))
        blocks, cin, prev = [], nf, self.act1
        for planes, stride in ((nf, 1), (2 * nf, 2), (4 * nf, 2), (8 * nf, 2)):
            for s in (stride, 1):
                b = BasicBlock(cin, planes, s, act, self.units, norm)
                prev = b.register(prev)
                blocks.append(b)
                cin = planes
        self.blocks = nn.Sequential(*blocks)
        self.heads = nn.ModuleList(nn.Linear(8 * nf, n_classes) for _ in range(n_heads))
        self.task = 0

    def features(self, x):
        out = self.blocks(self.act1(self.bn1(self.conv1(x))))
        return F.avg_pool2d(out, 4).flatten(1)

    def forward(self, x):
        return self.heads[self.task](self.features(x))

    def shared_parameters(self):
        heads = {id(p) for p in self.heads.parameters()}
        return [p for p in self.parameters() if id(p) not in heads]
