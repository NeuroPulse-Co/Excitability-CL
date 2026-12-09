"""Evaluation, the lesion check, and paired confidence intervals for x1."""
from __future__ import annotations

import numpy as np
import torch
from scipy import stats

from .layers import ExcitableReLU


class evaluating:
    """eval() mode that also keeps CBPLinear's forward-hook feature log untouched.

    The official CBPLinear logs features in a forward hook even under no_grad, so
    without this, validation data from other tasks would leak into its utility.
    """

    def __init__(self, model):
        self.model = model

    def __enter__(self):
        self.was = self.model.training
        self.saved = [(m, m.features, m.decay_rate) for m in self.model.modules()
                      if hasattr(m, "features") and hasattr(m, "util")]
        for m, _, _ in self.saved:
            m.decay_rate = 0  # hook then overwrites instead of mixing differently sized eval batches
        self.model.eval()
        return self.model

    def __exit__(self, *exc):
        for m, f, d in self.saved:
            m.features, m.decay_rate = f, d
        self.model.train(self.was)


@torch.no_grad()
def accuracy(model, x: torch.Tensor, y: torch.Tensor, batch: int = 2_000) -> float:
    correct = 0
    with evaluating(model):
        for i in range(0, len(x), batch):
            correct += (model(x[i:i + batch]).argmax(1) == y[i:i + batch]).sum().item()
    return 100.0 * correct / len(x)


@torch.no_grad()
def dead_fraction(model, x: torch.Tensor) -> float:
    """Fraction of hidden units that never fire on x (exploratory diagnostic)."""
    with evaluating(model):
        hs = model.hidden(x)
    dead = sum(int((h > 0).sum(0).eq(0).sum()) for h in hs)
    return dead / sum(h.shape[1] for h in hs)


def set_mask(units: list[ExcitableReLU], flat_idx: torch.Tensor | None) -> None:
    """Silence the given units (indices into all hidden units pooled), or restore all if None."""
    off = 0
    for exc in units:
        exc.mask.fill_(1.0)
        if flat_idx is not None:
            local = flat_idx[(flat_idx >= off) & (flat_idx < off + exc.d)] - off
            exc.mask[local] = 0.0
        off += exc.d


def lesion_check(model, units: list[ExcitableReLU], u_before: torch.Tensor, x, y,
                 frac: float = 0.10, n_random: int = 20, seed: int = 0) -> dict:
    """A4: silence the top-`frac` units by use-trace growth vs random sets of the same size."""
    u_after = torch.cat([e.u for e in units])
    growth = u_after - u_before
    k = max(1, int(round(frac * len(growth))))
    top = torch.topk(growth, k).indices
    base = accuracy(model, x, y)
    set_mask(units, top)
    acc_top = accuracy(model, x, y)
    g = torch.Generator().manual_seed(seed)
    rand = []
    for _ in range(n_random):
        set_mask(units, torch.randperm(len(growth), generator=g)[:k].to(growth.device))
        rand.append(accuracy(model, x, y))
    set_mask(units, None)
    return {"acc": base, "acc_top": acc_top, "acc_random_mean": float(np.mean(rand)),
            "drop_top": base - acc_top, "drop_random": base - float(np.mean(rand)),
            "pass": bool(base - acc_top > base - float(np.mean(rand))), "k": k}


def paired_ci(a, b, level: float = 0.95) -> dict:
    """Mean of a - b with a t-distribution CI (pairs matched by position)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    m = float(d.mean())
    if n < 2:
        return {"mean": m, "lo": float("nan"), "hi": float("nan"), "n": n}
    half = float(stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n))
    return {"mean": m, "lo": m - half, "hi": m + half, "n": n}
