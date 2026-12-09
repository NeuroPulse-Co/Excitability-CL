"""Task streams for x1.

Part A: permuted MNIST. The 60,000 MNIST training images are split once (fixed
seed) into 50,000 for training and 10,000 for validation. Task t of a run with
seed s uses its own pixel permutation and 10,000 training images, both drawn
from a generator seeded by (s, t). Validation always uses all 10,000 held-out
images under the task's permutation. The MNIST test split is not loaded here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch

SPLIT_SEED = 20261209
N_VAL = 10_000
PER_TASK = 10_000


def load_mnist_train(root: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """MNIST *training* split as (N, 784) floats in [0, 1] and int64 labels."""
    from torchvision.datasets import MNIST

    root = root or os.environ.get("EXCCL_DATA", "data")
    ds = MNIST(root, train=True, download=True)
    x = ds.data.reshape(len(ds.data), -1).float().div_(255.0)
    return x, ds.targets.clone()


@dataclass
class PermutedStream:
    x: torch.Tensor   # (N, D) pool from which train/val are carved
    y: torch.Tensor
    seed: int
    n_val: int = N_VAL
    per_task: int = PER_TASK

    def __post_init__(self):
        g = torch.Generator().manual_seed(SPLIT_SEED)
        order = torch.randperm(len(self.x), generator=g)
        self.val_idx, self.train_idx = order[: self.n_val], order[self.n_val:]

    def _gen(self, t: int) -> torch.Generator:
        return torch.Generator().manual_seed(self.seed * 100_003 + t)

    def perm(self, t: int) -> torch.Tensor:
        return torch.randperm(self.x.shape[1], generator=self._gen(t))

    def task(self, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Training images (permuted) and labels for task t."""
        g = self._gen(t)
        p = torch.randperm(self.x.shape[1], generator=g)
        pick = self.train_idx[torch.randperm(len(self.train_idx), generator=g)[: self.per_task]]
        return self.x[pick][:, p], self.y[pick]

    def val(self, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[self.val_idx][:, self.perm(t)], self.y[self.val_idx]
