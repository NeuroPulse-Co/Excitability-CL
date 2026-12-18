"""Study x5-cnn-use-trace: per-unit plasticity gates in an MLP and a CNN.

Everything x5 adds lives here:

* ``GatedReLU``: one per-unit importance trace ``u`` and a plasticity gate
  ``p = exp(-u / kappa)`` on the unit's incoming weights. The importance signal,
  its memory and its normalisation are switchable, so x1's use trace and its
  rivals differ only in the signal. ``shuffle=True`` hands out the same gate values
  to randomly permuted units at every step (the control for "which units").
* ``SI``: Synaptic Intelligence (Zenke, Poole and Ganguli 2017) as an SGD optimiser.
* ``OnlineEWC``: EWC with task boundaries for the CNN (Fisher summed over tasks).
* ``TaskBatchNorm2d``: per-task running statistics, shared affine parameters.
* Split CIFAR-100 streams and a vectorised crop-and-flip augmentation.
* Builders and seeded search spaces for both networks.

Interface of the gate modules (``u``, ``mask``, ``d``, ``plasticity()``,
``update()``) matches ``ExcitableReLU``, so ``ExcController`` and
``metrics.lesion_check`` work unchanged.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

from .baselines import MLP, SIZES, Built, _logu
from .cifar_pairs import MEAN, STD, load_cifar100_train
from .layers import ExcController, NPCReLU, _bcast, _unit_dims
from .resnet import ReducedResNet18
from .third_party.ewc_online import EWC
from .third_party.upgd import UPGD

SIGNALS = ("use", "act", "taylor")
MEMORIES = ("sum", "leak")


# --- The gate ------------------------------------------------------------------------------------
class GatedReLU(nn.Module):
    """ReLU whose incoming weights learn at rate exp(-u / kappa).

    Per training step, with h the unit's output and g = dL/dh, averaged over the batch and positions:
      use:    c = (fraction of inputs with h > 0) * mean|g|   (x1's use trace)
      act:    c = mean|h|
      taylor: c = mean|h * g|
    ``norm="layer"`` divides c by its mean over the layer's units. Memory: ``sum`` (u += c, x1)
    or ``leak`` (u <- (1 - 1/tau) u + c).
    """

    def __init__(self, d: int, signal: str = "use", memory: str = "sum", norm: str = "raw",
                 kappa: float = 1.0, tau: float = 1e4, shuffle: bool = False, seed: int = 0):
        super().__init__()
        if signal not in SIGNALS or memory not in MEMORIES or norm not in ("raw", "layer"):
            raise ValueError(f"bad gate spec {signal}/{memory}/{norm}")
        if memory == "leak" and tau < 1.0:
            raise ValueError("tau must be >= 1 step")
        self.d, self.signal, self.memory, self.norm = d, signal, memory, norm
        self.kappa, self.tau, self.shuffle = kappa, tau, shuffle
        self.register_buffer("u", torch.zeros(d))
        self.register_buffer("e", torch.zeros(d))  # interface parity with ExcitableReLU
        self.register_buffer("a", torch.zeros(d))
        self.register_buffer("mask", torch.ones(d))
        self._gen = torch.Generator().manual_seed(seed)
        self._h: torch.Tensor | None = None
        self._c: torch.Tensor | None = None

    def extra_repr(self) -> str:
        return (f"d={self.d}, signal={self.signal}, memory={self.memory}, norm={self.norm}, "
                f"kappa={self.kappa:g}, tau={self.tau:g}, shuffle={self.shuffle}")

    def plasticity(self) -> torch.Tensor:
        p = torch.exp(-self.u / self.kappa)
        if self.shuffle:
            p = p[torch.randperm(self.d, generator=self._gen).to(p.device)]
        return p

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(z) * _bcast(self.mask, z)
        if self.training and torch.is_grad_enabled() and h.requires_grad:
            self._h = h.detach()
            h.register_hook(self._grab)
        return h

    def _grab(self, grad: torch.Tensor) -> None:
        h, g = self._h, grad.detach()
        dims = _unit_dims(h)
        if self.signal == "use":
            c = (h > 0).float().mean(dims) * g.abs().mean(dims)
        elif self.signal == "act":
            c = h.abs().mean(dims)
        else:
            c = (h * g).abs().mean(dims)
        self._c, self._h = c, None

    @torch.no_grad()
    def update(self) -> None:
        if self._c is None:
            return
        c, self._c = self._c, None
        if self.norm == "layer":
            c = c / (c.mean() + 1e-12)
        if self.memory == "leak":
            self.u.mul_(1.0 - 1.0 / self.tau)
        self.u.add_(c)


# --- Synaptic Intelligence -----------------------------------------------------------------------
class SI(torch.optim.SGD):
    """SGD with the Synaptic Intelligence penalty, applied as an extra gradient.

    During a task, omega += -g * delta (g: gradient of the task loss only; delta: the actual update).
    At a task boundary (``task_end()``, or automatically every ``steps_per_task`` steps):
    Omega += omega / (total change^2 + xi), the anchor moves to the current weights and omega resets.
    The penalty c * sum Omega (theta - anchor)^2 enters as gradient 2 c Omega (theta - anchor).
    """

    def __init__(self, params, lr: float, c: float, xi: float = 1e-3, momentum: float = 0.0,
                 steps_per_task: int | None = None):
        super().__init__(params, lr=lr, momentum=momentum)
        self.c, self.xi, self.steps_per_task, self._steps = c, xi, steps_per_task, 0
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                st["omega"] = torch.zeros_like(p)
                st["Omega"] = torch.zeros_like(p)
                st["anchor"] = p.detach().clone()

    @torch.no_grad()
    def step(self, closure=None):
        grads, before = {}, {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                grads[p] = p.grad.clone()
                before[p] = p.detach().clone()
                p.grad.add_(2.0 * self.c * st["Omega"] * (p - st["anchor"]))
        loss = super().step(closure)
        for p, g in grads.items():
            self.state[p]["omega"].add_(-g * (p.detach() - before[p]))
        self._steps += 1
        if self.steps_per_task and self._steps % self.steps_per_task == 0:
            self.task_end()
        return loss

    @torch.no_grad()
    def task_end(self) -> None:
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                change = p.detach() - st["anchor"]
                st["Omega"].add_(st["omega"] / (change ** 2 + self.xi))
                st["anchor"] = p.detach().clone()
                st["omega"].zero_()


# --- EWC with task boundaries (CNN) --------------------------------------------------------------
class OnlineEWC:
    """After each task: Fisher (diagonal, empirical, shared parameters) is added to a running sum and
    the anchor moves to the current weights. Penalty: lamda / 2 * sum F (theta - anchor)^2."""

    def __init__(self, model, lamda: float):
        self.lamda = lamda
        self.params = model.shared_parameters()
        self.fisher = [torch.zeros_like(p) for p in self.params]
        self.anchor = [p.detach().clone() for p in self.params]
        self.active = False

    def consolidate(self, model, x, y, batch: int = 64, batches: int = 32) -> None:
        was = model.training
        model.eval()
        task_f = [torch.zeros_like(p) for p in self.params]
        n = 0
        for i in range(0, min(len(x), batches * batch), batch):
            model.zero_grad()
            F.cross_entropy(model(x[i:i + batch]), y[i:i + batch]).backward()
            for f, p in zip(task_f, self.params):
                if p.grad is not None:
                    f.add_(p.grad.detach() ** 2)
            n += 1
        model.zero_grad()
        model.train(was)
        for f, tf in zip(self.fisher, task_f):  # each task's Fisher enters as its batch mean
            f.add_(tf / max(n, 1))
        self.anchor = [p.detach().clone() for p in self.params]
        self.active = True

    def penalty(self):
        if not self.active:
            return 0.0
        return self.lamda / 2 * sum((f * (p - a) ** 2).sum() for f, p, a in zip(self.fisher, self.params, self.anchor))


# --- Per-task batch-norm statistics --------------------------------------------------------------
class TaskBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d with one set of running statistics per task; affine weight and bias are shared."""

    def __init__(self, c: int, n_tasks: int):
        super().__init__(c)
        self.register_buffer("rm_all", torch.zeros(n_tasks, c))
        self.register_buffer("rv_all", torch.ones(n_tasks, c))
        self.task = 0

    def forward(self, x):
        rm, rv = self.rm_all[self.task], self.rv_all[self.task]
        if self.training:
            mean = x.mean((0, 2, 3))
            var = x.var((0, 2, 3), unbiased=False)
            n = x.numel() / x.shape[1]
            with torch.no_grad():
                rm.mul_(1 - self.momentum).add_(self.momentum * mean)
                rv.mul_(1 - self.momentum).add_(self.momentum * var * n / max(n - 1, 1))
            xh = (x - mean[None, :, None, None]) / torch.sqrt(var[None, :, None, None] + self.eps)
        else:
            xh = (x - rm[None, :, None, None]) / torch.sqrt(rv[None, :, None, None] + self.eps)
        return xh * self.weight[None, :, None, None] + self.bias[None, :, None, None]


def set_task(model: nn.Module, t: int) -> None:
    """Select head t and, if present, task t's batch-norm statistics."""
    model.task = t
    for m in model.modules():
        if isinstance(m, TaskBatchNorm2d):
            m.task = t


# --- Split CIFAR-100 -----------------------------------------------------------------------------
@dataclass
class SplitTask:
    classes: list[int]
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor


ORDER_SEEDS = {"main": 20261215, "heldout": 20261216}
SHAPES = {"main": (20, 5), "heldout": (10, 10)}
VAL_PER_CLASS = 50


def split_cifar100(bench: str = "main", root: str | None = None) -> list[SplitTask]:
    """Tasks of a fixed class order. Per class, 50 of the 500 training images are validation (fixed
    split, identical for every run). The CIFAR-100 test split is not loaded here."""
    x, fine, _, _ = load_cifar100_train(root)
    n_tasks, per = SHAPES[bench]
    order = torch.randperm(100, generator=torch.Generator().manual_seed(ORDER_SEEDS[bench])).tolist()
    xs = (x - MEAN) / STD
    tasks = []
    for t in range(n_tasks):
        cls = order[t * per:(t + 1) * per]
        tr_i, va_i, tr_y, va_y = [], [], [], []
        for k, c in enumerate(cls):
            idx = (fine == c).nonzero().flatten()
            idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(3000 + c))]
            va_i.append(idx[:VAL_PER_CLASS]); tr_i.append(idx[VAL_PER_CLASS:])
            va_y.append(torch.full((VAL_PER_CLASS,), k)); tr_y.append(torch.full((len(idx) - VAL_PER_CLASS,), k))
        tr, va = torch.cat(tr_i), torch.cat(va_i)
        tasks.append(SplitTask(cls, xs[tr], torch.cat(tr_y), xs[va], torch.cat(va_y)))
    return tasks


def augment_fast(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """Random crop (pad 4) and horizontal flip, vectorised; same distribution as cifar_pairs.augment."""
    n, dev = x.shape[0], x.device
    padded = F.pad(x, (4, 4, 4, 4))
    dx = torch.randint(0, 9, (n,), generator=g).to(dev)
    dy = torch.randint(0, 9, (n,), generator=g).to(dev)
    flip = (torch.rand(n, generator=g) < 0.5).to(dev)
    ar = torch.arange(32, device=dev)
    rows = (dy[:, None] + ar)[:, None, :, None]
    cols = (dx[:, None] + ar)
    cols = torch.where(flip[:, None], cols.flip(1), cols)[:, None, None, :]
    return padded[torch.arange(n, device=dev)[:, None, None, None], torch.arange(3, device=dev)[None, :, None, None],
                  rows, cols]


# --- Arms and search spaces ----------------------------------------------------------------------
GATE_VARIANTS = {f"g_{s}_{m}": (s, m) for s in SIGNALS for m in MEMORIES}  # layer-normalised
BASELINES = ("sgd", "ewc", "si", "upgd", "npc")
METHODS_X5 = BASELINES + ("ut_x1",) + tuple(GATE_VARIANTS)


def gate_spec(method: str) -> dict | None:
    """Gate keyword arguments of a gate arm (``*_shuf`` adds the shuffled control), or None."""
    shuffle = method.endswith("_shuf")
    base = method[:-5] if shuffle else method
    if base == "ut_x1":
        return {"signal": "use", "memory": "sum", "norm": "raw", "shuffle": shuffle}
    if base in GATE_VARIANTS:
        s, m = GATE_VARIANTS[base]
        return {"signal": s, "memory": m, "norm": "layer", "shuffle": shuffle}
    return None


def base_method(method: str) -> str:
    return method[:-5] if method.endswith("_shuf") else method


LR = {"mlp": (1e-3, 3e-1), "cnn": (1e-3, 1e-1)}
TAU = (10.0, 1e5)          # leak timescale in steps (CNN main: ~175 steps per task; MLP: 312)
KAPPA_RAW = (1e-4, 1e2)    # covers x1's chosen kappas (MLP 3.07, CNN 0.0085)
KAPPA_NORM = (1.0, 1e5)    # normalised inflow averages 1 per unit per step


def _space(method: str, net: str) -> Callable[[random.Random], dict]:
    lr = LR[net]
    if method == "sgd":
        return lambda r: {"lr": _logu(r, *lr)}
    if method == "ewc":
        if net == "mlp":  # x1's boundary-free online EWC optimiser
            return lambda r: {"lr": _logu(r, *lr), "lamda": _logu(r, 1e-2, 1e3),
                              "beta_weight": r.choice([0.99, 0.999, 0.9999]),
                              "beta_fisher": r.choice([0.99, 0.999, 0.9999])}
        return lambda r: {"lr": _logu(r, *lr), "lamda": _logu(r, 1.0, 1e4)}
    if method == "si":
        return lambda r: {"lr": _logu(r, *lr), "c": _logu(r, 1e-3, 10.0)}
    if method == "upgd":
        return lambda r: {"lr": _logu(r, *lr), "weight_decay": _logu(r, 1e-5, 1e-2),
                          "beta_utility": r.choice([0.9, 0.99, 0.999, 0.9999]), "sigma": _logu(r, 1e-4, 1e-1)}
    if method == "npc":
        return lambda r: {"lr": _logu(r, *lr), "alpha": _logu(r, 1e-3, 1.0), "beta": _logu(r, 0.1, 10.0),
                          "delta": _logu(r, 1e-5, 1.0)}
    if method == "ut_x1":
        return lambda r: {"lr": _logu(r, *lr), "kappa": _logu(r, *KAPPA_RAW)}
    if method in GATE_VARIANTS:
        if GATE_VARIANTS[method][1] == "leak":
            return lambda r: {"lr": _logu(r, *lr), "kappa": _logu(r, *KAPPA_NORM), "tau": _logu(r, *TAU)}
        return lambda r: {"lr": _logu(r, *lr), "kappa": _logu(r, *KAPPA_NORM)}
    raise ValueError(f"unknown x5 method {method!r}")


N_CONFIGS = 16


def config_x5(method: str, net: str, index: int) -> dict:
    """Configuration ``index`` (0..15) of an arm's seeded random search on one network."""
    if not 0 <= index < N_CONFIGS:
        raise ValueError(f"config index must be in [0, {N_CONFIGS})")
    r = random.Random(f"x5-{net}-{method}")
    space = _space(method, net)
    return [space(r) for _ in range(N_CONFIGS)][index]


def _act_factory(method: str, cfg: dict, seed: int, lr_max: float) -> Callable[[int], nn.Module]:
    spec = gate_spec(method)
    counter = iter(range(100_000))
    if spec is not None:
        kw = {**spec, "kappa": cfg["kappa"], "tau": cfg.get("tau", 1e4)}
        return lambda d: GatedReLU(d, seed=seed * 1000 + next(counter), **kw)
    if base_method(method) == "npc":
        return lambda d: NPCReLU(d, eta_max=lr_max, alpha=cfg["alpha"], beta=cfg["beta"], delta=cfg["delta"])
    return lambda d: nn.ReLU()


MLP_STEPS_PER_TASK = 10_000 // 32  # x1 Part A: full batches of 32 over 10,000 images


def build_mlp(method: str, cfg: dict, seed: int, sizes=SIZES, device: str = "cpu") -> Built:
    """x1 Part A's MLP (784-1000-1000-10, one shared head, no normalisation) for an x5 arm."""
    base = base_method(method)
    torch.manual_seed(seed)
    model = MLP(sizes)
    ctl = None
    if gate_spec(method) is not None or base == "npc":
        act = _act_factory(method, cfg, seed, cfg["lr"])
        model.acts = nn.ModuleList(act(d) for d in sizes[1:-1])
        ctl = ExcController([([fc], a) for fc, a in zip(model.fc[:-1], model.acts)])
    model.to(device)
    lr = cfg["lr"]
    if base == "upgd":
        opt = UPGD(model.parameters(), lr=lr, weight_decay=cfg["weight_decay"],
                   beta_utility=cfg["beta_utility"], sigma=cfg["sigma"])
    elif base == "ewc":
        opt = EWC(list(model.named_parameters()), lr=lr, lamda=cfg["lamda"],
                  beta_weight=cfg["beta_weight"], beta_fisher=cfg["beta_fisher"])
    elif base == "si":
        opt = SI(model.parameters(), lr=lr, c=cfg["c"], steps_per_task=MLP_STEPS_PER_TASK)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr)
    return Built(model, opt, ctl)


CNN_MOMENTUM = 0.9


@dataclass
class BuiltCNN:
    model: ReducedResNet18
    opt: torch.optim.Optimizer
    ctl: ExcController | None = None
    ewc: OnlineEWC | None = None


def build_cnn(method: str, cfg: dict, seed: int, n_tasks: int, n_classes: int, device: str = "cpu") -> BuiltCNN:
    """Reduced ResNet-18, one head per task, per-task batch-norm statistics."""
    base = base_method(method)
    torch.manual_seed(seed)
    act = _act_factory(method, cfg, seed, cfg["lr"])
    if cfg.get("bn", "pertask") == "shared":   # stage B tunes the BN mode of soft arms
        norm = nn.BatchNorm2d
    else:
        norm = lambda c: TaskBatchNorm2d(c, n_tasks)  # noqa: E731
    model = ReducedResNet18(act=act, n_heads=n_tasks, n_classes=n_classes, norm=norm)
    ctl = None
    if gate_spec(method) is not None or base == "npc":
        ctl = ExcController([([f.module for f in feeders], u) for u, feeders in model.units])
    model.to(device)
    ewc = None
    lr = cfg["lr"]
    if base == "upgd":
        opt = UPGD([{"params": model.shared_parameters()}, {"params": list(model.heads[0].parameters())}],
                   lr=lr, weight_decay=cfg["weight_decay"], beta_utility=cfg["beta_utility"], sigma=cfg["sigma"])
    elif base == "si":
        opt = SI(model.parameters(), lr=lr, c=cfg["c"], momentum=CNN_MOMENTUM)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=CNN_MOMENTUM)
        if base == "ewc":
            ewc = OnlineEWC(model, cfg["lamda"])
    return BuiltCNN(model, opt, ctl, ewc)
