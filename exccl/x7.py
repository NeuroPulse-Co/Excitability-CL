"""x7-what-to-protect: which channels are worth protecting over a 16-task stream (studies/x7-what-to-protect).

A reduced ResNet-18 learns 16 Split CIFAR-100 tasks in a row, task-incremental, with one 5-way head and one batch-norm
row per task (x5 stage B's model, exccl/x5b.py). Four further tasks are never trained and give the generic baseline.

Protection (Part B). At the end of task t a budget of free channels per residual group becomes owned by t:
  select -> close inputs (weights from free channels into newly owned ones are set to 0) -> recovery retraining
  (RETRAIN_EPOCHS, equal for every arm, with closed inputs held at 0 and earlier owned channels frozen) -> from now
  on every incoming weight of an owned channel is frozen.
  * partial protection (this study's own setting): an old task reads ALL channels, owned and free, with its own head
    and batch-norm row, so free channels can still drift under it.
  * full isolation (``BudgetIso``, x5b's ChannelIso with a fixed budget; NISPA's and CLNP's setting): an old task
    reads only channels owned by tasks <= it, and cannot forget.

Measurements (Part A, plain SGD): need (use trace), damage actually done (restoring one channel's incoming weights),
fragility probe, leak split (own weights vs inputs), connectedness, reuse, when needs settle, recoverability.
Readouts: R1 own head; R2 ridge head refit on key-pool images; R3 30-step relearning; generic R2/R3 (latest
batch-norm row recalibrated, fresh head) for seen and never-seen tasks, whose difference is the savings.

Nothing here reads the CIFAR-100 test split.
"""
from __future__ import annotations

import copy
import hashlib
import math
import random
import time

import torch
import torch.nn.functional as F
from torch import nn

from . import x5a
from . import x5b as B
from .x5 import augment_fast
from .x6 import Condition

N_COND, N_STREAM, N_NEVER, PER = 20, 16, 4, 5
BATCH, MOM, RETRAIN_EPOCHS = 64, 0.9, 2
BUDGETS = {"none": 0.0, "tight": 0.03, "even": 0.06}
SELECT_ARMS = ("need", "need_frag", "frag", "need_path", "activation", "magnitude", "random", "untrained_need")
ISO_ARMS = ("iso_need", "iso_activation", "iso_random")
ARMS = ("sgd",) + SELECT_ARMS + ISO_ARMS
CHECKPOINTS = (3, 7, 11, 15)          # stream positions (0-based) after which the readouts run
PART_A_TASKS = (0, 3, 7)              # tasks 1, 4 and 8
A7_FRACTIONS = (0.1, 0.25, 0.5)
RIDGE_PER, RELEARN_PER, PROBE_PER = 10, 5, 20   # key-pool images per class
RELEARN_STEPS, RELEARN_LR, RIDGE_LAMBDA = 30, 0.01, 1.0
PROBE_FRACTION = 0.1
A2_PER_STAGE = 32
TOP_FRAC = 0.1
N_RANDOM_SETS = 200
_KIND = {"train": 1, "retrain": 2, "probe": 3, "select": 4, "relearn": 5, "head": 6, "a2": 7, "untrained": 8,
         "conn": 9}


# --- Schedule, generators, data -------------------------------------------------------------------
def make_schedule(seed: int) -> tuple[list[int], list[int]]:
    """Stream order of 16 condition ids, and the 4 never-seen ids, drawn from the seed."""
    rng = random.Random(seed * 7919 + 7)
    conds = list(range(N_COND))
    rng.shuffle(conds)
    return conds[N_NEVER:], sorted(conds[:N_NEVER])


def gen(seed: int, kind: str, i: int = 0) -> torch.Generator:
    """An independent CPU generator per (seed, purpose, index): no measurement draws from a training generator."""
    return torch.Generator().manual_seed(seed * 100003 + _KIND[kind] * 1_000_003 + i)


def to_dev(c: Condition, dev) -> Condition:
    return Condition(c.classes, *(t.to(dev) for t in (c.x_train, c.y_train, c.x_key, c.y_key, c.x_val, c.y_val)))


def key_subset(c: Condition, per: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The first `per` key-pool images of each class (fixed)."""
    idx = torch.cat([(c.y_key == k).nonzero().flatten()[:per] for k in range(PER)])
    return c.x_key[idx], c.y_key[idx]


# --- Model ------------------------------------------------------------------------------------------
def make_model(shared_bn: bool = False) -> nn.Module:
    """Heads and batch-norm rows: stream positions 0-15, never-seen tasks 16-19. ``shared_bn``: every task uses
    batch-norm row 0 (the twin run for the batch-norm part of the leak)."""
    m = B.make_model(N_COND, PER)
    m.shared_bn = shared_bn
    return m


def set_task(model: nn.Module, t: int) -> None:
    model.task = t
    r = 0 if getattr(model, "shared_bn", False) else t
    for bn in B.task_bns(model):
        bn.task = r


def units(model) -> list[nn.Module]:
    return [u for u, _ in model.units]


def conv_links(model) -> list[tuple[nn.Conv2d, int, int | None]]:
    """(conv, index of the unit layer it feeds, index of the unit layer feeding it or None for the image)."""
    uidx = {id(u): i for i, (u, _) in enumerate(model.units)}
    out = []
    for u, fs in model.units:
        for f in fs:
            if isinstance(f.module, nn.Conv2d):
                out.append((f.module, uidx[id(u)], None if f.in_unit is None else uidx[id(f.in_unit)]))
    return out


def unit_stages(model) -> list[int]:
    """Residual stage (1-4) of every unit layer: the stem belongs to stage 1."""
    st = [1]
    for k, _ in enumerate(model.blocks):
        st += [k // 2 + 1, k // 2 + 1]
    return st


def reset_sums(model) -> None:
    for u in units(model):
        for k in u.sums:
            u.sums[k].zero_()


def get_sums(model, key: str) -> list[torch.Tensor]:
    return [u.sums[key].clone() for u in units(model)]


def weights_sha(model) -> str:
    """Hash of every parameter and buffer (bit-level identity checks)."""
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def group_k(size: int, n_free: int, budget: float) -> int:
    if budget <= 0 or n_free == 0:
        return 0
    return min(n_free, max(1, int(math.floor(budget * size + 0.5))))


# --- Training and evaluation ----------------------------------------------------------------------
def train_task(model, x, y, epochs: int, lr: float, g: torch.Generator, snap=None, record: bool = False,
               max_steps: int | None = None, on_step=None) -> bool:
    """SGD (momentum 0.9, no weight decay), batch 64, crop-and-flip augmentation; batches drawn without replacement
    within an epoch. ``snap``: frozen entries (gradients masked, values restored after every step)."""
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=MOM)
    us = units(model)
    for u in us:
        u.record = record
    model.train()
    n = len(x)
    nb = max(1, n // BATCH)
    total = epochs * nb if max_steps is None else max_steps
    step, loss = 0, torch.tensor(0.0)
    while step < total:
        order = torch.randperm(n, generator=g).to(x.device)
        for i in range(nb):
            if step >= total:
                break
            idx = order[i * BATCH:(i + 1) * BATCH]
            loss = F.cross_entropy(model(augment_fast(x[idx], g)), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if snap is not None:
                snap.mask_grads()
            opt.step()
            if snap is not None:
                snap.restore()
            step += 1
            if on_step is not None:
                on_step(step, total)
    for u in us:
        u.record = False
    return bool(torch.isfinite(loss))


@torch.no_grad()
def evaluate(model, t: int, x, y, bs: int = 500) -> tuple[float, float]:
    """Accuracy and mean cross-entropy of head t (eval mode: no batch-norm update)."""
    model.eval()
    set_task(model, t)
    correct, loss = 0, 0.0
    for i in range(0, len(x), bs):
        out = model(x[i:i + bs])
        correct += (out.argmax(1) == y[i:i + bs]).sum().item()
        loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
    return correct / len(x), loss / len(x)


@torch.no_grad()
def features(model, t: int, x, bs: int = 500) -> torch.Tensor:
    model.eval()
    set_task(model, t)
    return torch.cat([model.features(x[i:i + bs]) for i in range(0, len(x), bs)])


def ridge_acc(ftr, ytr, fva, yva, lam: float = RIDGE_LAMBDA) -> float:
    """Closed-form ridge head (one-hot targets, bias column) fitted on (ftr, ytr), scored on (fva, yva)."""
    a = torch.cat([ftr, torch.ones(len(ftr), 1, device=ftr.device)], 1).double()
    yo = F.one_hot(ytr, PER).double()
    w = torch.linalg.solve(a.T @ a + lam * torch.eye(a.shape[1], dtype=a.dtype, device=a.device), a.T @ yo)
    av = torch.cat([fva, torch.ones(len(fva), 1, device=fva.device)], 1).double()
    return ((av @ w).argmax(1) == yva).float().mean().item()


def relearn_acc(model, t: int, xk, yk, xv, yv, g: torch.Generator) -> float:
    """x6's protocol on a copy: RELEARN_STEPS full-batch steps (lr 0.01, momentum 0.9, augmentation) on head t and
    the body, then accuracy. The original network is untouched."""
    m = copy.deepcopy(model)
    set_task(m, t)
    opt = torch.optim.SGD(list(m.shared_parameters()) + list(m.heads[t].parameters()), lr=RELEARN_LR, momentum=MOM)
    m.train()
    for _ in range(RELEARN_STEPS):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(m(augment_fast(xk, g)), yk).backward()
        opt.step()
    return evaluate(m, t, xv, yv)[0]


@torch.no_grad()
def recalibrate_bn(model, row: int, x, bs: int = 250) -> None:
    """Batch-norm statistics of `row` set to the running average over `x` (train-mode forward, no gradients)."""
    bns = B.task_bns(model)
    saved = [bn.momentum for bn in bns]
    set_task(model, row)
    model.train()
    for k, i in enumerate(range(0, len(x), bs)):
        for bn in bns:
            bn.momentum = 1.0 / (k + 1)
        model(x[i:i + bs])
    for bn, mo in zip(bns, saved):
        bn.momentum = mo
    model.eval()


@torch.no_grad()
def fresh_head(model, r: int, g: torch.Generator) -> None:
    """Re-initialise head r like nn.Linear's default, from generator g (never the global generator)."""
    h = model.heads[r]
    bound = 1.0 / math.sqrt(h.in_features)
    h.weight.copy_((torch.rand(h.weight.shape, generator=g) * 2 - 1).mul_(bound).to(h.weight.device))
    h.bias.copy_((torch.rand(h.bias.shape, generator=g) * 2 - 1).mul_(bound).to(h.bias.device))


def generic_readouts(model, latest: int, r: int, cond: Condition, g: torch.Generator) -> tuple[float, float]:
    """Generic protocol, identical for seen and never-seen tasks: on a copy, row r takes the latest task's affine
    parameters with statistics recalibrated on the target's ridge images, and head r is fresh. Returns (R2g, R3g)."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        for bn in B.task_bns(m):
            bn.weight[r].copy_(bn.weight[latest])
            bn.bias[r].copy_(bn.bias[latest])
    xr, yr = key_subset(cond, RIDGE_PER)
    recalibrate_bn(m, r, xr)
    fresh_head(m, r, g)
    r2 = ridge_acc(features(m, r, xr), yr, features(m, r, cond.x_val), cond.y_val)
    r3 = relearn_acc(m, r, *key_subset(cond, RELEARN_PER), cond.x_val, cond.y_val, g)
    return r2, r3


# --- Channel maps, drift, untrained network --------------------------------------------------------
@torch.no_grad()
def channel_maps(model, t: int, x, bs: int = 250) -> list[torch.Tensor]:
    """Post-ReLU (post-BN) activation maps of every unit layer on images x, eval mode."""
    us = units(model)
    store: list[list[torch.Tensor]] = [[] for _ in us]
    hooks = [u.register_forward_hook(lambda mod, inp, out, i=i: store[i].append(out.detach()))
             for i, u in enumerate(us)]
    model.eval()
    set_task(model, t)
    for i in range(0, len(x), bs):
        model(x[i:i + bs])
    for h in hooks:
        h.remove()
    return [torch.cat(s) for s in store]


def map_drift(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per channel: 1 - Pearson correlation of its maps over images and positions. A channel silent in both is 0."""
    a = a.transpose(0, 1).flatten(1).double()
    b = b.transpose(0, 1).flatten(1).double()
    a = a - a.mean(1, keepdim=True)
    b = b - b.mean(1, keepdim=True)
    na, nb = a.norm(dim=1), b.norm(dim=1)
    r = (a * b).sum(1) / (na * nb).clamp_min(1e-12)
    both_dead = (na < 1e-9) & (nb < 1e-9)
    r = torch.where(both_dead, torch.ones_like(r), r)
    return (1 - r).float().cpu()


def untrained_copy(model, init_state: dict, t: int, x) -> nn.Module:
    """The network at initialisation, with row t's batch-norm statistics recalibrated on x (e1's control)."""
    m = copy.deepcopy(model)
    m.load_state_dict(init_state)
    reset_sums(m)
    recalibrate_bn(m, t, x)
    return m


def use_pass(model, t: int, x, y, bs: int = BATCH) -> list[torch.Tensor]:
    """Use trace of one pass over (x, y) without augmentation or weight updates (eval-mode batch norm)."""
    reset_sums(model)
    for u in units(model):
        u.record = True
    model.eval()
    set_task(model, t)
    for i in range(0, len(x), bs):
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x[i:i + bs]), y[i:i + bs]).backward()
    for u in units(model):
        u.record = False
    model.zero_grad(set_to_none=True)
    return get_sums(model, "use")


# --- Partial protection ----------------------------------------------------------------------------
class Protector:
    """Channel ownership with closed inputs and a shared readout (see the module docstring)."""

    def __init__(self, model, budget: float):
        self.budget = budget
        self.groups = B.residual_groups(model)
        dev = next(model.parameters()).device
        self.owner = [torch.full((u.d,), -1, dtype=torch.long, device=dev) for u in units(model)]
        self.snap = B._Snap()
        self.ref: dict[int, torch.Tensor] = {}

    def common_pairs(self, model, t: int):
        """Earlier heads, and earlier tasks' batch-norm rows (unless batch norm is shared)."""
        pairs = []
        for s in range(t):
            for p in model.heads[s].parameters():
                pairs.append((p, torch.ones_like(p, dtype=torch.bool)))
        if not getattr(model, "shared_bn", False):
            for bn in B.task_bns(model):
                m = torch.zeros_like(bn.weight, dtype=torch.bool)
                m[:t] = True
                pairs += [(bn.weight, m), (bn.bias, m)]
        return pairs

    def pairs(self, model, t: int, extra=None):
        """Frozen entries while task t trains: every incoming weight of a channel owned by a task < t."""
        pairs = self.common_pairs(model, t)
        for c, o, _ in conv_links(model):
            own = self.owner[o]
            rows = (own >= 0) & (own < t)
            pairs.append((c.weight, rows.view(-1, 1, 1, 1).expand_as(c.weight)))
        if extra:
            pairs += extra
        return pairs

    def select(self, model, t: int, scores, g: torch.Generator | None = None):
        """Per residual group, the top-k free channels by group score (a sum of each member layer's scores over that
        layer's mean, as in x5b) become owned by t; with ``g`` the choice is random. Then inputs from free channels
        into the new channels are set to 0. Returns the closed entries (to hold at 0 during recovery)."""
        for grp in self.groups:
            o = self.owner[grp[0]]
            free = (o == -1).nonzero().flatten()
            k = group_k(len(o), len(free), self.budget)
            if k == 0:
                continue
            if g is not None:
                pick = free[torch.randperm(len(free), generator=g)[:k].to(free.device)]
            else:
                s = sum(scores[i].to(o.device) / (scores[i].mean().to(o.device) + 1e-12) for i in grp)
                pick = free[torch.topk(s[free], k).indices]
            for i in grp:
                self.owner[i][pick] = t
        closed = []
        with torch.no_grad():
            for c, o, i in conv_links(model):
                if i is None:
                    continue
                m2 = (self.owner[o] == t)[:, None] & (self.owner[i] == -1)[None, :]
                if bool(m2.any()):
                    c.weight[m2] = 0.0
                    closed.append((c.weight, m2[:, :, None, None].expand_as(c.weight)))
        return closed

    def check(self, model, t: int) -> None:
        """Incoming weights of channels owned before task t are bit-identical to their values at the end of t-1."""
        for k, (c, o, _) in enumerate(conv_links(model)):
            if k in self.ref:
                rows = (self.owner[o] >= 0) & (self.owner[o] < t)
                assert torch.equal(c.weight.detach()[rows], self.ref[k][rows]), "owned weights moved"
            self.ref[k] = c.weight.detach().clone()

    def counts(self) -> list[int]:
        return [int((self.owner[g[0]] >= 0).sum()) for g in self.groups]


class BudgetIso(B.ChannelIso):
    """x5b's full isolation (old tasks read only channels owned by tasks <= them) with this study's fixed budget."""

    def __init__(self, model, budget: float):
        super().__init__(model, N_STREAM)
        self.budget = budget

    def select(self, t: int, scores, gen: torch.Generator | None = None):
        for grp in self.groups:
            o = self.owner[grp[0]]
            free = (o == -1).nonzero().flatten()
            k = group_k(len(o), len(free), self.budget)
            if k == 0:
                continue
            if gen is not None:
                pick = free[torch.randperm(len(free), generator=gen)[:k].to(free.device)]
            else:
                s = sum(scores[i].to(o.device) / (scores[i].mean().to(o.device) + 1e-12) for i in grp)
                pick = free[torch.topk(s[free], k).indices]
            for i in grp:
                self.owner[i][pick] = t

    def counts(self) -> list[int]:
        return [int((self.owner[g[0]] >= 0).sum()) for g in self.groups]


# --- Scores --------------------------------------------------------------------------------------------
def _norm(v: torch.Tensor) -> torch.Tensor:
    return v / (v.mean() + 1e-12)


def probe_fragility(model, prot: Protector, t: int, old: Condition, nxt: Condition, steps: int, lr: float,
                    g: torch.Generator) -> list[torch.Tensor]:
    """On a copy: train `steps` steps on the next task (its own head and batch-norm row, current protection), then
    per channel the drift (1 - correlation) of its maps on the old task's probe images. The copy is discarded."""
    xp, _ = key_subset(old, PROBE_PER)
    before = channel_maps(model, t, xp)
    m = copy.deepcopy(model)
    if not getattr(m, "shared_bn", False):
        for bn in B.task_bns(m):
            bn.init_row(t + 1)
    set_task(m, t + 1)
    snap = B._Snap()
    snap.set(prot.pairs(m, t + 1))
    train_task(m, nxt.x_train, nxt.y_train, 1, lr, g, snap=snap, max_steps=steps)
    after = channel_maps(m, t, xp)
    return [map_drift(a, b) for a, b in zip(before, after)]


def path_scores(model, owner, need, act, budget: float) -> list[torch.Tensor]:
    """need_path: sqrt(need / layer mean x conn), where conn is the share of a channel's incoming contribution flow
    (|kernel| summed x mean activation of the input channel) that comes from channels owned, or among the k free
    channels of highest need, in the layer feeding it. The image and identity shortcuts are not counted."""
    groups = B.residual_groups(model)
    size_k = {}
    for grp in groups:
        o = owner[grp[0]]
        for i in grp:
            size_k[i] = group_k(len(o), int((o == -1).sum()), budget)
    chosen = []
    for i, o in enumerate(owner):
        c = (o >= 0).cpu()
        free = (o == -1).nonzero().flatten().cpu()
        if size_k[i] > 0 and len(free):
            c[free[torch.topk(need[i][free], size_k[i]).indices]] = True
        chosen.append(c)
    num = [torch.zeros(len(o)) for o in owner]
    den = [torch.zeros(len(o)) for o in owner]
    has_in = [False] * len(owner)
    for conv, o, i in conv_links(model):
        if i is None:
            continue
        f = conv.weight.detach().abs().sum((2, 3)).cpu() * act[i][None, :].clamp_min(0)
        num[o] += f[:, chosen[i]].sum(1)
        den[o] += f.sum(1)
        has_in[o] = True
    out = []
    for i in range(len(owner)):
        conn = num[i] / den[i].clamp_min(1e-12) if has_in[i] else torch.ones(len(owner[i]))
        out.append(torch.sqrt(_norm(need[i]).clamp_min(0) * conn))
    return out


def connectedness(model, need, act, g: torch.Generator, frac: float = TOP_FRAC) -> list[dict]:
    """A5, per conv link: share of contribution flow into the top-`frac` needed channels of a layer that comes from
    the top-`frac` needed channels of the layer feeding it; and the mean share for random sets of the same sizes."""
    st = unit_stages(model)
    out = []
    for conv, o, i in conv_links(model):
        if i is None:
            continue
        f = conv.weight.detach().abs().sum((2, 3)).cpu().double() * act[i][None, :].clamp_min(0).double()
        do, di = f.shape
        ko, ki = max(1, round(frac * do)), max(1, round(frac * di))
        to, ti = torch.topk(need[o], ko).indices, torch.topk(need[i], ki).indices
        obs = float(f[to][:, ti].sum() / f[to].sum().clamp_min(1e-12))
        rs = []
        for _ in range(N_RANDOM_SETS):
            ro, ri = torch.randperm(do, generator=g)[:ko], torch.randperm(di, generator=g)[:ki]
            rs.append(float(f[ro][:, ri].sum() / f[ro].sum().clamp_min(1e-12)))
        out.append({"out": o, "in": i, "stage": st[o], "obs": obs, "random": sum(rs) / len(rs)})
    return out


# --- Part A helpers ----------------------------------------------------------------------------------
def conv_weights(model) -> list[torch.Tensor]:
    return [c.weight.detach().clone() for c, _, _ in conv_links(model)]


@torch.no_grad()
def conv_inputs(model, t: int, x) -> list[torch.Tensor]:
    """The input tensor of every linked conv on images x (eval mode)."""
    links = conv_links(model)
    store: list[torch.Tensor | None] = [None] * len(links)
    hooks = [c.register_forward_pre_hook(lambda mod, inp, k=k: store.__setitem__(k, inp[0].detach()))
             for k, (c, _, _) in enumerate(links)]
    model.eval()
    set_task(model, t)
    model(x)
    for h in hooks:
        h.remove()
    return store


@torch.no_grad()
def leak_split(model, w_old, x_old, w_new, x_new) -> tuple[list[dict], float]:
    """A4: for every unit layer, per channel, the norm of the own-weight part (W_new - W_old) * x_old and of the input
    part W_new * (x_new - x_old) of its pre-activation change, summed over its feeding convs. Also the worst relative
    error of own + input against the total change (control: <= 1e-4)."""
    links = conv_links(model)
    n_units = len(model.units)
    own_sq = [None] * n_units
    inp_sq = [None] * n_units
    worst = 0.0
    for k, (c, o, _) in enumerate(links):
        conv = lambda x, w: F.conv2d(x.double(), w.double(), None, c.stride, c.padding)
        own = conv(x_old[k], w_new[k] - w_old[k])
        inp = conv(x_new[k] - x_old[k], w_new[k])
        tot = conv(x_new[k], w_new[k]) - conv(x_old[k], w_old[k])
        worst = max(worst, float((own + inp - tot).norm() / tot.norm().clamp_min(1e-12)))
        a, b = own.pow(2).mean((0, 2, 3)), inp.pow(2).mean((0, 2, 3))
        own_sq[o] = a if own_sq[o] is None else own_sq[o] + a
        inp_sq[o] = b if inp_sq[o] is None else inp_sq[o] + b
    st = unit_stages(model)
    out = [{"unit": i, "stage": st[i], "own": own_sq[i].sqrt().float().cpu().tolist(),
            "input": inp_sq[i].sqrt().float().cpu().tolist()} for i in range(n_units)]
    return out, worst


def a2_picks(model, need, g: torch.Generator) -> list[tuple[int, int]]:
    """A2 channels: per stage, A2_PER_STAGE (unit layer, channel) pairs, stratified by quartile of need over the
    layer's mean, drawn with generator g."""
    st = unit_stages(model)
    picks = []
    for s in sorted(set(st)):
        cand = [(i, j, float(_norm(need[i])[j])) for i in range(len(st)) if st[i] == s for j in range(len(need[i]))]
        cand.sort(key=lambda r: r[2])
        q = len(cand) // 4
        for k in range(4):
            part = cand[k * q:(k + 1) * q] if k < 3 else cand[3 * q:]
            perm = torch.randperm(len(part), generator=g)[:A2_PER_STAGE // 4].tolist()
            picks += [(part[p][0], part[p][1]) for p in perm]
    return picks


@torch.no_grad()
def restoration(model, w_old, t: int, x, y, picks) -> list[float]:
    """A2: for each picked channel, restore its incoming conv weights to w_old and return the drop in task t's
    validation loss (positive: leaving it free did damage). The network is restored after each probe."""
    links = conv_links(model)
    base = evaluate(model, t, x, y)[1]
    out = []
    for i, j in picks:
        saved = []
        for k, (c, o, _) in enumerate(links):
            if o == i:
                saved.append((c, c.weight[j].clone()))
                c.weight[j] = w_old[k][j]
        out.append(base - evaluate(model, t, x, y)[1])
        for c, w in saved:
            c.weight[j] = w
    return out


# --- Runs --------------------------------------------------------------------------------------------------
def _readouts(model, p: int, tasks, never, seed: int, generic: bool, iso=None) -> dict:
    rec = {"pos": p, "R1": [], "R2": [], "R3": [], "R2g_seen": [], "R3g_seen": [], "R2g_never": [],
           "R3g_never": []}
    for s in range(p + 1):
        if iso is not None:
            iso.eval_mode(s)
        c = tasks[s]
        rec["R1"].append(evaluate(model, s, c.x_val, c.y_val)[0])
        xr, yr = key_subset(c, RIDGE_PER)
        rec["R2"].append(ridge_acc(features(model, s, xr), yr, features(model, s, c.x_val), c.y_val))
        rec["R3"].append(relearn_acc(model, s, *key_subset(c, RELEARN_PER), c.x_val, c.y_val,
                                     gen(seed, "relearn", 100 * p + s)))
        if generic:
            r2, r3 = generic_readouts(model, p, s, c, gen(seed, "head", 100 * p + s))
            rec["R2g_seen"].append(r2)
            rec["R3g_seen"].append(r3)
    if generic:
        for n, c in enumerate(never):
            r2, r3 = generic_readouts(model, p, N_STREAM + n, c, gen(seed, "head", 100 * p + 50 + n))
            rec["R2g_never"].append(r2)
            rec["R3g_never"].append(r3)
    return rec


def run_stream(arm: str, budget: str, seed: int, conds: list[Condition], epochs: int, lr: float, dev="cpu",
               part_a: bool = False, shared_bn: bool = False, log=print) -> tuple[dict, dict]:
    """One run of one arm (sgd or a selection arm, partial protection). Returns (summary, arrays)."""
    if arm not in ("sgd",) + SELECT_ARMS:
        raise ValueError(arm)
    b = 0.0 if arm == "sgd" else BUDGETS[budget]
    stream, never_ids = make_schedule(seed)
    tasks = [to_dev(conds[c], dev) for c in stream]
    never = [to_dev(conds[c], dev) for c in never_ids]
    torch.manual_seed(seed)
    model = make_model(shared_bn).to(dev)
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    prot = Protector(model, b)
    gsel = gen(seed, "select")
    t0 = time.time()
    acc, just, after_close, counts, checks, readouts = [], [], [], [], [], []
    arrays: dict = {"need": [], "act": [], "frag": [], "drift_next": [], "a7": [], "a2": {}, "a4": {}, "a5": {},
                    "bn_restored": []}
    nb = max(1, len(tasks[0].x_train) // BATCH)
    probe_steps = max(1, math.ceil(PROBE_FRACTION * epochs * nb))
    prev_maps, a_state, bn_stats, ok = None, {}, [], True
    for p, task in enumerate(tasks):
        if not shared_bn:
            for bn in B.task_bns(model):
                bn.init_row(p)
        set_task(model, p)
        prot.snap.set(prot.pairs(model, p))
        reset_sums(model)
        snaps = {}

        def on_step(step, total, snaps=snaps):
            for f in A7_FRACTIONS:
                if step == max(1, math.ceil(f * total)):
                    snaps[f] = get_sums(model, "use")
        ok = train_task(model, task.x_train, task.y_train, epochs, lr, gen(seed, "train", p), snap=prot.snap,
                        record=True, on_step=on_step if part_a else None) and ok
        just.append(evaluate(model, p, task.x_val, task.y_val)[0])
        if p == 0:
            sha_task1 = weights_sha(model)
        need, act = get_sums(model, "use"), get_sums(model, "act")
        arrays["need"].append(need)
        arrays["act"].append(act)
        if part_a:
            arrays["a7"].append([snaps.get(f) for f in A7_FRACTIONS])
        frag = None
        if p < N_STREAM - 1 and (part_a or (b > 0 and arm in ("frag", "need_frag"))):
            frag = probe_fragility(model, prot, p, task, tasks[p + 1], probe_steps, lr, gen(seed, "probe", p))
        arrays["frag"].append(frag)
        if part_a:
            xp, _ = key_subset(task, PROBE_PER)
            maps = channel_maps(model, p, xp)
            if prev_maps is not None:
                arrays["drift_next"].append([map_drift(a, c) for a, c in zip(prev_maps[0], channel_maps(
                    model, p - 1, prev_maps[1]))])
            prev_maps = (maps, xp)
        if b > 0:
            if arm == "need":
                scores = need
            elif arm == "activation":
                scores = act
            elif arm == "magnitude":
                scores = x5a.magnitude(model)
            elif arm == "frag":
                scores = frag if frag is not None else need
            elif arm == "need_frag":
                scores = [_norm(n) * f for n, f in zip(need, frag)] if frag is not None else need
            elif arm == "need_path":
                scores = path_scores(model, prot.owner, need, act, b)
            elif arm == "untrained_need":
                um = untrained_copy(model, init_state, p, task.x_train)
                scores = use_pass(um, p, task.x_train, task.y_train)
            else:
                scores = None
            closed = prot.select(model, p, scores, g=gsel if arm == "random" else None)
            after_close.append([evaluate(model, s, tasks[s].x_val, tasks[s].y_val)[0] for s in range(p + 1)])
            prot.snap.set(prot.pairs(model, p, extra=closed))
            ok = train_task(model, task.x_train, task.y_train, RETRAIN_EPOCHS, lr, gen(seed, "retrain", p),
                            snap=prot.snap) and ok
        prot.check(model, p)
        counts.append(prot.counts())
        if shared_bn:
            bn_stats.append([(bn.rm[0].clone(), bn.rv[0].clone()) for bn in B.task_bns(model)])
        # Part A at tasks 1, 4, 8 and their checkpoints
        if part_a and p in PART_A_TASKS:
            xp, _ = key_subset(task, PROBE_PER)
            um = untrained_copy(model, init_state, p, task.x_train)
            u_need = use_pass(um, p, task.x_train, task.y_train)
            u_act = [m.mean((0, 2, 3)).cpu() for m in channel_maps(um, p, xp)]
            t_act = [m.mean((0, 2, 3)).cpu() for m in channel_maps(model, p, xp)]
            arrays["a5"][p] = {"trained": connectedness(model, need, t_act, gen(seed, "conn", p)),
                               "untrained": connectedness(um, u_need, u_act, gen(seed, "conn", 50 + p)),
                               "untrained_need": u_need}
            a_state[p] = {"w": conv_weights(model), "x": conv_inputs(model, p, xp), "xp": xp,
                          "picks": a2_picks(model, need, gen(seed, "a2", p))}
            arrays["a2"][p] = {"picks": a_state[p]["picks"], "after": {}}
            arrays["a4"][p] = {}
        if part_a:
            for q, st in a_state.items():
                if p in (q + 1, q + 4, N_STREAM - 1) and p > q:
                    c = tasks[q]
                    arrays["a2"][q]["after"][p] = restoration(model, st["w"], q, c.x_val, c.y_val, st["picks"])
                    split, worst = leak_split(model, st["w"], st["x"], conv_weights(model),
                                              conv_inputs(model, q, st["xp"]))
                    arrays["a4"][q][p] = split
                    checks.append(("leak_split_error", worst))
        acc.append([evaluate(model, s, tasks[s].x_val, tasks[s].y_val)[0] for s in range(p + 1)])
        if shared_bn:
            row = []
            for s in range(p + 1):
                cur = [(bn.rm[0].clone(), bn.rv[0].clone()) for bn in B.task_bns(model)]
                for bn, (rm, rv) in zip(B.task_bns(model), bn_stats[s]):
                    bn.rm[0].copy_(rm)
                    bn.rv[0].copy_(rv)
                row.append(evaluate(model, s, tasks[s].x_val, tasks[s].y_val)[0])
                for bn, (rm, rv) in zip(B.task_bns(model), cur):
                    bn.rm[0].copy_(rm)
                    bn.rv[0].copy_(rv)
            arrays["bn_restored"].append(row)
        if p in CHECKPOINTS:
            readouts.append(_readouts(model, p, tasks, never, seed, generic=not shared_bn))
        log(f"[{arm}/{budget} s{seed}] task {p + 1}/{N_STREAM} just {just[-1]:.3f} mean {sum(acc[-1]) / len(acc[-1]):.3f}"
            f" owned {sum(counts[-1])} ({time.time() - t0:.0f}s)")
        if not ok:
            log("non-finite loss; stopping")
            break
    summary = {"arm": arm, "budget": budget, "seed": seed, "epochs": epochs, "lr": lr, "part_a": part_a,
               "shared_bn": shared_bn, "stream": stream, "never": never_ids, "acc": acc, "just": just,
               "after_close": after_close, "counts": counts, "readouts": readouts, "diverged": not ok,
               "probe_steps": probe_steps, "seconds": time.time() - t0, "weights_sha": weights_sha(model), "sha_task1": sha_task1,
               "checks": {k: max(v for kk, v in checks if kk == k) for k, _ in checks}}
    return summary, arrays


def run_iso(arm: str, budget: str, seed: int, conds: list[Condition], epochs: int, lr: float, dev="cpu",
            log=print) -> tuple[dict, dict]:
    """Full isolation (x5b's rules, fixed budget): iso_need, iso_activation or iso_random."""
    if arm not in ISO_ARMS:
        raise ValueError(arm)
    stream, never_ids = make_schedule(seed)
    tasks = [to_dev(conds[c], dev) for c in stream]
    never = [to_dev(conds[c], dev) for c in never_ids]
    torch.manual_seed(seed)
    model = make_model().to(dev)
    iso = BudgetIso(model, BUDGETS[budget])
    gsel = gen(seed, "select")
    t0 = time.time()
    acc, just, counts, readouts, drift, ok = [], [], [], [], [], True
    for p, task in enumerate(tasks):
        for bn in B.task_bns(model):
            bn.init_row(p)
        iso.freeze_for(p)
        iso.train_mode(p)
        reset_sums(model)
        ok = train_task(model, task.x_train, task.y_train, epochs, lr, gen(seed, "train", p), snap=iso.snap,
                        record=True) and ok
        just.append(evaluate(model, p, task.x_val, task.y_val)[0])
        measure = arm[len("iso_"):]
        scores = None if measure == "random" else get_sums(model, {"need": "use", "activation": "act"}[measure])
        iso.select(p, scores, gen=gsel if measure == "random" else None)
        iso.retrain_mode(p)
        ok = train_task(model, task.x_train, task.y_train, RETRAIN_EPOCHS, lr, gen(seed, "retrain", p),
                        snap=iso.snap) and ok
        iso.check_frozen()
        iso.record_reference(p, task.x_val[:256])
        drift.append(iso.check_references())
        counts.append(iso.counts())
        row = []
        for s in range(p + 1):
            iso.eval_mode(s)
            row.append(evaluate(model, s, tasks[s].x_val, tasks[s].y_val)[0])
        acc.append(row)
        if p in CHECKPOINTS:
            readouts.append(_readouts(model, p, tasks, never, seed, generic=False, iso=iso))
        log(f"[{arm}/{budget} s{seed}] task {p + 1}/{N_STREAM} just {just[-1]:.3f} mean {sum(row) / len(row):.3f}"
            f" owned {sum(counts[-1])} ({time.time() - t0:.0f}s)")
        if not ok:
            log("non-finite loss; stopping")
            break
    summary = {"arm": arm, "budget": budget, "seed": seed, "epochs": epochs, "lr": lr, "stream": stream,
               "never": never_ids, "acc": acc, "just": just, "counts": counts, "readouts": readouts,
               "diverged": not ok, "seconds": time.time() - t0, "checks": {"max_logit_drift": max(drift)}}
    return summary, {}


def run_scratch(seed: int, conds: list[Condition], epochs: int, lr: float, dev="cpu",
                n_tasks: int = N_STREAM) -> tuple[list[float], str]:
    """Each stream task trained alone on a fresh network with the stream's initialisation, head, batch-norm row and
    data order. For sgd, task 1 of the stream is this exact computation (scratch identity). Returns the accuracies
    and the weight hash of task 1's scratch network."""
    stream, _ = make_schedule(seed)
    out, sha0 = [], ""
    for p, c in enumerate(stream[:n_tasks]):
        task = to_dev(conds[c], dev)
        torch.manual_seed(seed)
        m = make_model().to(dev)
        set_task(m, p)
        train_task(m, task.x_train, task.y_train, epochs, lr, gen(seed, "train", p))
        out.append(evaluate(m, p, task.x_val, task.y_val)[0])
        if p == 0:
            sha0 = weights_sha(m)
    return out, sha0
