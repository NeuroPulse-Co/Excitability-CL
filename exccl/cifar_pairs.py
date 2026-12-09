"""x1 Part B: two-task pairs from CIFAR-100 superclasses.

Each task is a 5-way problem over the five fine classes of one superclass.
From the superclass's 2,500 training images, a fixed split (seeded by the
superclass index, identical for every run and method) gives 2,000 training and
250 validation images; the remaining 250 are not used. The CIFAR-100 test split
is never loaded. Pairs are fixed in study.yaml.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import torch

RELATED = [("vehicles_1", "vehicles_2"), ("large_carnivores", "large_omnivores_and_herbivores"),
           ("medium_mammals", "small_mammals"), ("insects", "non-insect_invertebrates")]
UNRELATED = [("vehicles_1", "insects"), ("flowers", "large_man-made_outdoor_things"),
             ("fish", "household_furniture"), ("people", "trees")]
PAIRS = [("related", a, b) for a, b in RELATED] + [("unrelated", a, b) for a, b in UNRELATED]

N_TRAIN, N_VAL = 2_000, 250
MEAN = torch.tensor([0.5071, 0.4865, 0.4409]).view(1, 3, 1, 1)
STD = torch.tensor([0.2673, 0.2564, 0.2762]).view(1, 3, 1, 1)


@dataclass
class Task:
    name: str
    x_train: torch.Tensor  # (2000, 3, 32, 32) normalised
    y_train: torch.Tensor  # 0..4
    x_val: torch.Tensor
    y_val: torch.Tensor


def load_cifar100_train(root: str | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """Training split: images (N,3,32,32) in [0,1], fine labels, coarse labels, coarse names."""
    root = Path(root or os.environ.get("EXCCL_CIFAR100", os.path.join(os.environ.get("EXCCL_DATA", "data"))))
    d = root / "cifar-100-python"
    if not d.exists():
        from torchvision.datasets import CIFAR100
        CIFAR100(str(root), train=True, download=True)
    with open(d / "train", "rb") as fh:
        tr = pickle.load(fh, encoding="latin1")
    with open(d / "meta", "rb") as fh:
        meta = pickle.load(fh, encoding="latin1")
    x = torch.tensor(tr["data"], dtype=torch.uint8).view(-1, 3, 32, 32).float().div_(255.0)
    return x, torch.tensor(tr["fine_labels"]), torch.tensor(tr["coarse_labels"]), list(meta["coarse_label_names"])


def make_task(x, fine, coarse, names, superclass: str) -> Task:
    ci = names.index(superclass)
    idx = (coarse == ci).nonzero().flatten()
    g = torch.Generator().manual_seed(1000 + ci)
    idx = idx[torch.randperm(len(idx), generator=g)]
    classes = sorted(fine[idx].unique().tolist())
    remap = {c: i for i, c in enumerate(classes)}
    y = torch.tensor([remap[int(c)] for c in fine[idx]])
    xs = (x[idx] - MEAN) / STD
    return Task(superclass, xs[:N_TRAIN], y[:N_TRAIN], xs[N_TRAIN:N_TRAIN + N_VAL], y[N_TRAIN:N_TRAIN + N_VAL])


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Random crop (pad 4) and horizontal flip, applied on the tensor's device."""
    n = x.shape[0]
    padded = torch.nn.functional.pad(x, (4, 4, 4, 4))
    dx = torch.randint(0, 9, (n,), generator=g).tolist()
    dy = torch.randint(0, 9, (n,), generator=g).tolist()
    flip = torch.rand(n, generator=g) < 0.5
    out = torch.stack([padded[i, :, dy[i]:dy[i] + 32, dx[i]:dx[i] + 32] for i in range(n)])
    out[flip.to(out.device)] = out[flip.to(out.device)].flip(-1)
    return out
