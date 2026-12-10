"""Arms of study x2-unit-cascade: networks, optimisers and seeded search spaces.

Same multilayer perceptron as x1 Part A (784-1000-1000-10, ReLU, one shared head).
The EXC arms keep x1's homeostatic threshold and switch the boost off; they differ
only in how the use trace forgets (exccl.layers.ExcitableReLU ``trace``).
Search spaces are fixed in the x2 LOG before tuning.
"""
from __future__ import annotations

import random
from typing import Callable

import torch
from torch import nn

from .baselines import KAPPA, LR, MLP, SIZES, SPACES, Built, _logu
from .layers import CascadeSGD, ExcController, ExcitableReLU, NPCReLU
from .third_party.ewc_online import EWC
from .third_party.upgd import UPGD

TRACE_OF = {"exc_nodecay": "nodecay", "exc_exp": "exp", "exc_cascade": "cascade"}
METHODS_X2 = ("exc_cascade", "exc_exp", "exc_nodecay", "npc", "weight_cascade", "sgd", "ewc", "upgd")
LEVELS = 6
TAU1 = (10.0, 3e3)            # fastest cascade timescale, in batches (312 batches per task)
TAU_EXP = (10.0, 3e3 * 4 ** (LEVELS - 1))  # the whole span of the cascade's timescales


def _exc_common(r: random.Random) -> dict:
    return {"lr": _logu(r, *LR), "kappa": _logu(r, *KAPPA), "eta_e": _logu(r, 1e-4, 1e-2),
            "rho": r.uniform(0.05, 0.5)}


SPACES_X2: dict[str, Callable[[random.Random], dict]] = {
    "exc_nodecay": _exc_common,
    "exc_exp": lambda r: {**_exc_common(r), "tau": _logu(r, *TAU_EXP)},
    "exc_cascade": lambda r: {**_exc_common(r), "tau1": _logu(r, *TAU1)},
    "npc": lambda r: {"lr": _logu(r, *LR), "alpha": _logu(r, 1e-3, 1.0), "beta": _logu(r, 0.1, 10.0),
                      "delta": _logu(r, 1e-5, 1.0)},
    "weight_cascade": lambda r: {"lr": _logu(r, *LR), "tau1": _logu(r, *TAU1)},
    "sgd": SPACES["sgd"],
    "ewc": SPACES["ewc"],
    "upgd": SPACES["upgd"],
}

N_CONFIGS = 40


def config_x2(method: str, index: int) -> dict:
    """Configuration ``index`` (0..39) of an x2 arm's seeded random search."""
    if not 0 <= index < N_CONFIGS:
        raise ValueError(f"config index must be in [0, {N_CONFIGS})")
    r = random.Random(f"x2-{method}")
    return [SPACES_X2[method](r) for _ in range(N_CONFIGS)][index]


def build_x2(method: str, cfg: dict, seed: int, sizes=SIZES, device="cpu") -> Built:
    """Network + optimiser for one x2 arm. Weight init is seeded."""
    if method not in METHODS_X2:
        raise ValueError(f"unknown x2 method {method!r}")
    torch.manual_seed(seed)
    model = MLP(sizes)
    ctl = None
    hidden = sizes[1:-1]
    if method in TRACE_OF:
        trace = TRACE_OF[method]
        kw = {"kappa": cfg["kappa"], "eta_e": cfg["eta_e"], "rho": cfg["rho"], "beta": 0.0, "trace": trace,
              "levels": LEVELS}
        if trace == "exp":
            kw["tau"] = cfg["tau"]
        if trace == "cascade":
            kw["tau1"] = cfg["tau1"]
        model.acts = nn.ModuleList(ExcitableReLU(d, seed=seed + i, **kw) for i, d in enumerate(hidden))
    elif method == "npc":
        model.acts = nn.ModuleList(NPCReLU(d, eta_max=cfg["lr"], alpha=cfg["alpha"], beta=cfg["beta"],
                                           delta=cfg["delta"]) for d in hidden)
    if method in TRACE_OF or method == "npc":
        ctl = ExcController([([fc], act) for fc, act in zip(model.fc[:-1], model.acts)])
    model.to(device)
    lr = cfg["lr"]
    if method == "upgd":
        opt = UPGD(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"],
                   beta_utility=cfg["beta_utility"], sigma=cfg["sigma"])
    elif method == "ewc":
        opt = EWC(list(model.named_parameters()), lr=lr, lamda=cfg["lamda"],
                  beta_weight=cfg["beta_weight"], beta_fisher=cfg["beta_fisher"])
    elif method == "weight_cascade":
        opt = CascadeSGD(model.parameters(), lr=lr, tau1=cfg["tau1"], levels=LEVELS)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr)
    return Built(model, opt, ctl)
