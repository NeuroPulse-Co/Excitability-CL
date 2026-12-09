"""Per-unit excitability (EXC) and the load-balancing baseline.

EXC gives every hidden unit three states that are never trained by gradient:

* ``u`` – use trace: cumulative (firing rate x mean |dL/dh|), no decay.
  Plasticity ``p = exp(-u / kappa)`` scales the gradients of the parameters
  entering the unit (protection).
* ``e`` – homeostatic threshold: ``e += eta_e * p * (rho - rbar)``.  Only
  plastic units are pulled towards the target firing rate (allocation and
  revival of silent units).
* ``a`` – transient boost: ``a = max(a * exp(-1/tau_link), beta * g / max(g))``.
  Units that just learned fire more easily for a while (linking).

The unit computes ``h = relu(z + e + a)`` (times a lesion mask that is all
ones except in the lesion check).  Pre-registered in
``studies/x1-excitability-pilot/study.yaml``; implementation choices are in the
study LOG (2026-12-09).

Training step order::

    loss.backward(); ctl.scale_grads(); opt.step(); ctl.update()
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn


def _bcast(v: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Shape a per-unit vector (C,) to broadcast over (N, C, ...)."""
    return v.view(1, -1, *([1] * (like.dim() - 2)))


def _unit_dims(x: torch.Tensor) -> list[int]:
    """Dimensions to average over to get one value per unit (batch and space)."""
    return [0, *range(2, x.dim())]


class ExcitableReLU(nn.Module):
    """ReLU with per-unit excitability states (see module docstring)."""

    def __init__(self, d: int, kappa: float = 1.0, eta_e: float = 1e-3, rho: float = 0.1,
                 beta: float = 0.0, tau_link: float = 100.0, use_trace: bool = True,
                 boost_mode: str = "recent", momentum: float = 0.99, seed: int = 0):
        super().__init__()
        if boost_mode not in ("recent", "random"):
            raise ValueError(f"boost_mode must be 'recent' or 'random', got {boost_mode!r}")
        self.d, self.kappa, self.eta_e, self.rho = d, kappa, eta_e, rho
        self.beta, self.tau_link, self.use_trace = beta, tau_link, use_trace
        self.boost_mode, self.momentum = boost_mode, momentum
        self.register_buffer("u", torch.zeros(d))
        self.register_buffer("e", torch.zeros(d))
        self.register_buffer("a", torch.zeros(d))
        self.register_buffer("rbar", torch.full((d,), float(rho)))
        self.register_buffer("mask", torch.ones(d))
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("perm", torch.randperm(d, generator=g))
        self._rate: torch.Tensor | None = None
        self._g: torch.Tensor | None = None

    def extra_repr(self) -> str:
        return (f"d={self.d}, kappa={self.kappa:g}, eta_e={self.eta_e:g}, rho={self.rho:g}, "
                f"beta={self.beta:g}, tau_link={self.tau_link:g}, use_trace={self.use_trace}, "
                f"boost_mode={self.boost_mode}")

    def plasticity(self) -> torch.Tensor:
        if not self.use_trace:
            return torch.ones_like(self.u)
        return torch.exp(-self.u / self.kappa)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = z + _bcast(self.e + self.a, z)
        h = F.relu(x) * _bcast(self.mask, x)
        if self.training and torch.is_grad_enabled():
            with torch.no_grad():
                self._rate = (x > 0).float().mean(_unit_dims(x))
            if h.requires_grad:
                h.register_hook(self._grab)
        return h

    def _grab(self, grad: torch.Tensor) -> None:
        self._g = grad.detach().abs().mean(_unit_dims(grad))

    @torch.no_grad()
    def update(self) -> None:
        """Advance u, e and a after an optimiser step. No-op without a fresh forward/backward."""
        if self._rate is None or self._g is None:
            self._rate = self._g = None
            return
        r, g = self._rate, self._g
        self._rate = self._g = None
        self.rbar.mul_(self.momentum).add_((1.0 - self.momentum) * r)
        if self.use_trace:
            self.u.add_(r * g)
        self.e.add_(self.eta_e * self.plasticity() * (self.rho - self.rbar))
        decay = math.exp(-1.0 / self.tau_link)
        self.a.mul_(decay)
        if self.beta > 0:
            gn = g / (g.max() + 1e-12)
            if self.boost_mode == "random":
                gn = gn[self.perm]
            torch.maximum(self.a, self.beta * gn, out=self.a)


@dataclass
class ExcController:
    """Links each ExcitableReLU to the modules whose parameters feed it."""

    pairs: list[tuple[list[nn.Module], ExcitableReLU]] = field(default_factory=list)

    @torch.no_grad()
    def scale_grads(self) -> None:
        for feeders, exc in self.pairs:
            p = exc.plasticity()
            for mod in feeders:
                for name in ("weight", "bias"):
                    t = getattr(mod, name, None)
                    if t is not None and t.grad is not None:
                        t.grad.mul_(p.view(-1, *([1] * (t.grad.dim() - 1))))

    def update(self) -> None:
        for _, exc in self.pairs:
            exc.update()

    @property
    def units(self) -> list[ExcitableReLU]:
        return [exc for _, exc in self.pairs]


# --- Baseline: Load Balancing Neurons (Robine, Höftmann, Harmeling, arXiv:2611.32691) -------------
# Algorithm 1, verbatim, with the paper's stated change for 3D (conv) inputs folded in via ndim.
class LoadBalancer(nn.Module):

    def __init__(self, d, min_rate, max_rate, momentum=0.99, step=0.001):
        super().__init__()
        self.min_rate, self.max_rate = min_rate, max_rate
        self.momentum, self.step = momentum, step
        self.register_buffer("avg_rate", 0.5 * torch.ones(d))
        self.register_buffer("offset", torch.zeros(d))

    def forward(self, x):
        if x.dim() == 4:  # paper: "for 3D inputs" (conv feature maps)
            x = x + self.offset.reshape(1, -1, 1, 1)
        else:
            x = x + self.offset.unsqueeze(0)
        if self.training:
            with torch.no_grad():
                rate = (x > 0).float().mean(dim=[0, 2, 3] if x.dim() == 4 else 0)
                self.avg_rate += (1 - self.momentum) * (rate - self.avg_rate)
                too_low = (self.avg_rate < self.min_rate).float()
                too_high = (self.avg_rate > self.max_rate).float()
                self.offset += self.step * (too_low - too_high)
        return x
