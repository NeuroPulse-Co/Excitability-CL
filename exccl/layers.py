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


def cascade_step(levels: torch.Tensor, inflow: torch.Tensor, g: float) -> None:
    """One step of a Benna-Fusi-form chain, in place (study x2-unit-cascade).

    ``levels`` has shape (K, d): level 0 is the visible trace u_1. Level k has
    capacity C_k = 2**k and is coupled to level k+1 with g_k = g * 2**-k; the last
    level leaks to zero. Flows use the values before the step, then ``inflow`` is
    added to level 0. Timescale of level k is about 4**k / g steps. With
    g <= 0.5 every level stays non-negative for non-negative inflow.
    """
    K = levels.shape[0]
    shape = (-1, *([1] * (levels.dim() - 1)))
    nxt = torch.cat([levels[1:], torch.zeros_like(levels[:1])])
    cap = torch.tensor([2.0 ** k for k in range(K)], device=levels.device, dtype=levels.dtype).view(shape)
    gk = torch.tensor([g * 2.0 ** -k for k in range(K)], device=levels.device, dtype=levels.dtype).view(shape)
    flow = gk * (levels - nxt)                      # level k -> k+1 (the last one leaks out)
    inn = torch.cat([torch.zeros_like(flow[:1]), flow[:-1]])
    levels.add_((inn - flow) / cap)
    if not (isinstance(inflow, (int, float)) and inflow == 0):
        levels[0].add_(inflow)


TRACES = ("nodecay", "exp", "cascade")


class ExcitableReLU(nn.Module):
    """ReLU with per-unit excitability states (see module docstring).

    ``trace`` sets how the use trace forgets (x2-unit-cascade): ``nodecay`` (x1,
    the default), ``exp`` (u <- (1 - 1/tau) u + I) or ``cascade`` (a chain of
    ``levels`` traces, see :func:`cascade_step`, with g = 1/tau1). Plasticity is
    always exp(-u/kappa) on the visible trace ``u``.
    """

    def __init__(self, d: int, kappa: float = 1.0, eta_e: float = 1e-3, rho: float = 0.1,
                 beta: float = 0.0, tau_link: float = 100.0, use_trace: bool = True,
                 boost_mode: str = "recent", momentum: float = 0.99, seed: int = 0,
                 trace: str = "nodecay", tau: float = 1e4, tau1: float = 100.0, levels: int = 6):
        super().__init__()
        if boost_mode not in ("recent", "random"):
            raise ValueError(f"boost_mode must be 'recent' or 'random', got {boost_mode!r}")
        if trace not in TRACES:
            raise ValueError(f"trace must be one of {TRACES}, got {trace!r}")
        if trace == "exp" and tau < 1.0:
            raise ValueError("tau must be >= 1 batch")
        if trace == "cascade" and (tau1 < 2.0 or levels < 2):
            raise ValueError("cascade needs tau1 >= 2 batches (g <= 0.5) and at least 2 levels")
        self.d, self.kappa, self.eta_e, self.rho = d, kappa, eta_e, rho
        self.beta, self.tau_link, self.use_trace = beta, tau_link, use_trace
        self.boost_mode, self.momentum = boost_mode, momentum
        self.trace, self.tau, self.tau1, self.levels = trace, tau, tau1, levels
        self.register_buffer("u", torch.zeros(d))
        if trace == "cascade":
            self.register_buffer("deep", torch.zeros(levels - 1, d))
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
                f"boost_mode={self.boost_mode}, trace={self.trace}")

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
    def _advance_trace(self, inflow: torch.Tensor) -> None:
        if self.trace == "nodecay":
            self.u.add_(inflow)
        elif self.trace == "exp":
            self.u.mul_(1.0 - 1.0 / self.tau).add_(inflow)
        else:
            levels = torch.cat([self.u.unsqueeze(0), self.deep])
            cascade_step(levels, inflow, 1.0 / self.tau1)
            self.u.copy_(levels[0])
            self.deep.copy_(levels[1:])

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
            self._advance_trace(r * g)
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


# --- Baseline: NPC (Paik, Oh, Kwak, Kim, AAAI 2020, arXiv:1907.13322, Eqs. 2-4, 11, Algorithm 1) ---
class NPCReLU(nn.Module):
    """ReLU that keeps NPC's per-neuron importance and learning-rate rule.

    c_i = batch mean of |h_i * dL/dh_i| (h = post-activation; the paper says only
    "activation"), normalised by the layer mean (Eq. 3). C_i <- (1 - delta) C_i +
    delta * c_i, with C_i = 0 at the start. The paper writes delta and (1 - delta)
    the other way round but calls delta a decay rate; searching delta up to 1 covers
    both readings (x2 LOG). The learning rate of neuron i's incoming weights and
    bias is eta_i = min(eta_max, alpha * sqrt(max(beta / C_i - 1, 0))) (Eq. 11);
    the optimiser runs at eta_max and gradients are scaled by eta_i / eta_max.
    Exposes the same interface as ExcitableReLU for ExcController and the lesion check
    (``u`` is C; ``e`` and ``a`` are zero).
    """

    def __init__(self, d: int, eta_max: float, alpha: float, beta: float, delta: float):
        super().__init__()
        self.d, self.eta_max, self.alpha, self.beta_npc, self.delta = d, eta_max, alpha, beta, delta
        for name in ("u", "e", "a"):
            self.register_buffer(name, torch.zeros(d))
        self.register_buffer("mask", torch.ones(d))
        self._h: torch.Tensor | None = None
        self._c: torch.Tensor | None = None

    def plasticity(self) -> torch.Tensor:
        ratio = self.beta_npc / self.u.clamp_min(1e-12) - 1.0
        eta = torch.clamp(self.alpha * torch.sqrt(ratio.clamp_min(0.0)), max=self.eta_max)
        return eta / self.eta_max

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(z) * _bcast(self.mask, z)
        if self.training and torch.is_grad_enabled() and h.requires_grad:
            self._h = h.detach()
            h.register_hook(self._grab)
        return h

    def _grab(self, grad: torch.Tensor) -> None:
        prod = self._h * grad.detach()
        if prod.dim() > 2:  # conv: average over positions before the absolute value (paper)
            prod = prod.mean([*range(2, prod.dim())])
        self._c = prod.abs().mean(0)
        self._h = None

    @torch.no_grad()
    def update(self) -> None:
        if self._c is None:
            return
        c = self._c / (self._c.mean() + 1e-12)
        self._c = None
        self.u.mul_(1.0 - self.delta).add_(self.delta * c)


class CascadeSGD(torch.optim.SGD):
    """SGD on weights that are the visible level of a per-weight Benna-Fusi chain.

    After each SGD step (which moves level 1, the weight itself), every parameter's
    chain of ``levels`` variables advances one step of :func:`cascade_step` with
    g = 1/tau1; the last level leaks to zero. This follows Kaplanis, Shanahan and
    Clopath (ICML 2018) in form; our constants (C_k = 2^(k-1), g_k = g * 2^-(k-1),
    one chain step per update, no warm-up) are the same as the unit cascade's.
    """

    def __init__(self, params, lr: float, tau1: float, levels: int = 6):
        if tau1 < 2.0 or levels < 2:
            raise ValueError("need tau1 >= 2 and levels >= 2")
        super().__init__(params, lr=lr)
        self.g, self.levels = 1.0 / tau1, levels

    @torch.no_grad()
    def step(self, closure=None):
        loss = super().step(closure)
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                if "deep" not in st:
                    st["deep"] = p.detach().unsqueeze(0).repeat(self.levels - 1, *([1] * p.dim()))
                lv = torch.cat([p.detach().unsqueeze(0), st["deep"]])
                cascade_step(lv, 0, self.g)
                p.copy_(lv[0])
                st["deep"].copy_(lv[1:])
        return loss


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
