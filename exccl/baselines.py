"""Methods compared in x1 Part A: networks, optimisers and seeded search spaces.

Every method gets the same multilayer perceptron (784-1000-1000-10, ReLU, one
shared output head, no normalisation) and the same random-search budget. Only
the unit nonlinearity and the optimiser differ.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn

from .layers import ExcController, ExcitableReLU, LoadBalancer
from .third_party.cbp_linear import CBPLinear
from .third_party.ewc_online import EWC
from .third_party.upgd import UPGD

SIZES = (784, 1000, 1000, 10)

METHODS = ("sgd", "lbn", "upgd", "cbp", "ewc", "exc")
# Ablations reuse EXC's selected configuration with one component switched off.
ABLATIONS = {
    "exc_no_trace": {"use_trace": False},
    "exc_no_homeo": {"eta_e": 0.0},
    "exc_no_boost": {"beta": 0.0},
    "exc_random_boost": {"boost_mode": "random"},
}


class MLP(nn.Module):
    """Linear layers with one activation module after each hidden layer."""

    def __init__(self, sizes=SIZES):
        super().__init__()
        self.fc = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.acts = nn.ModuleList(nn.ReLU() for _ in sizes[1:-1])

    def forward(self, x):
        for fc, act in zip(self.fc[:-1], self.acts):
            x = act(fc(x))
        return self.fc[-1](x)

    def hidden(self, x) -> list[torch.Tensor]:
        """Hidden-layer outputs (post-activation), for dead-unit and rank diagnostics."""
        out = []
        for fc, act in zip(self.fc[:-1], self.acts):
            x = act(fc(x))
            out.append(x)
        return out


@dataclass
class Built:
    model: MLP
    opt: torch.optim.Optimizer
    ctl: ExcController | None = None


EXC_KEYS = ("kappa", "eta_e", "rho", "beta", "tau_link", "use_trace", "boost_mode")


def build(method: str, cfg: dict, seed: int, sizes=SIZES, device="cpu") -> Built:
    """Network + optimiser for one method and configuration. Weight init is seeded."""
    torch.manual_seed(seed)
    model = MLP(sizes)
    ctl = None
    base = method if method not in ABLATIONS else "exc"
    if base == "exc":
        kw = {k: cfg[k] for k in EXC_KEYS if k in cfg}
        kw.update(ABLATIONS.get(method, {}))
        model.acts = nn.ModuleList(ExcitableReLU(d, seed=seed + i, **kw) for i, d in enumerate(sizes[1:-1]))
        ctl = ExcController([([fc], exc) for fc, exc in zip(model.fc[:-1], model.acts)])
    elif base == "lbn":
        lo, hi = cfg["band"]
        model.acts = nn.ModuleList(nn.Sequential(LoadBalancer(d, lo, hi), nn.ReLU()) for d in sizes[1:-1])
    elif base == "cbp":
        model.acts = nn.ModuleList(
            nn.Sequential(nn.ReLU(), CBPLinear(model.fc[i], model.fc[i + 1],
                                               replacement_rate=cfg["replacement_rate"],
                                               maturity_threshold=cfg["maturity_threshold"],
                                               decay_rate=cfg["decay_rate"], init="kaiming", act_type="relu"))
            for i in range(len(sizes) - 2))
    elif base not in ("sgd", "upgd", "ewc"):
        raise ValueError(f"unknown method {method!r}")
    model.to(device)
    lr = cfg["lr"]
    if base == "upgd":
        opt = UPGD(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"],
                   beta_utility=cfg["beta_utility"], sigma=cfg["sigma"])
    elif base == "ewc":
        opt = EWC(list(model.named_parameters()), lr=lr, lamda=cfg["lamda"],
                  beta_weight=cfg["beta_weight"], beta_fisher=cfg["beta_fisher"])
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr)
    return Built(model, opt, ctl)


# --- Seeded search spaces (fixed before tuning; see LOG 2026-12-09) ---------------------------------
def _logu(r: random.Random, lo: float, hi: float) -> float:
    return 10 ** r.uniform(math.log10(lo), math.log10(hi))


LR = (1e-3, 3e-1)
KAPPA = (1e-3, 3e1)  # fixed 2026-12-09 from the use-trace scale check (LOG), before tuning

SPACES: dict[str, Callable[[random.Random], dict]] = {
    "sgd": lambda r: {"lr": _logu(r, *LR)},
    "lbn": lambda r: {"lr": _logu(r, *LR),
                      "band": r.choice([(0.05, 0.95), (0.20, 0.80), (0.40, 0.60), (0.49, 0.51)])},
    "upgd": lambda r: {"lr": _logu(r, *LR), "weight_decay": _logu(r, 1e-5, 1e-2),
                       "beta_utility": r.choice([0.9, 0.99, 0.999, 0.9999]), "sigma": _logu(r, 1e-4, 1e-1)},
    "cbp": lambda r: {"lr": _logu(r, *LR), "replacement_rate": _logu(r, 1e-6, 1e-3),
                      "maturity_threshold": r.choice([100, 500, 1000]), "decay_rate": r.choice([0.0, 0.99])},
    "ewc": lambda r: {"lr": _logu(r, *LR), "lamda": _logu(r, 1e-2, 1e3),
                      "beta_weight": r.choice([0.99, 0.999, 0.9999]), "beta_fisher": r.choice([0.99, 0.999, 0.9999])},
    "exc": lambda r: {"lr": _logu(r, *LR), "kappa": _logu(r, *KAPPA), "eta_e": _logu(r, 1e-4, 1e-2),
                      "rho": r.uniform(0.05, 0.5), "beta": _logu(r, 1e-2, 1.0), "tau_link": _logu(r, 10, 3000)},
}

N_CONFIGS = 40


def config(method: str, index: int) -> dict:
    """Configuration ``index`` (0..39) of a method's seeded random search."""
    if not 0 <= index < N_CONFIGS:
        raise ValueError(f"config index must be in [0, {N_CONFIGS})")
    r = random.Random(f"x1-{method}")
    cfgs = [SPACES[method](r) for _ in range(N_CONFIGS)]
    return cfgs[index]
