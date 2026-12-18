"""x6-recovery-cost: recovering a returning condition on a backbone that keeps learning.

A stream of recurring Split CIFAR-100 conditions trains a reduced ResNet-18, with one stored 5-way head per condition.
At the end of each visit to a condition, the stream stores one recovery key of each type. Later, on copies of the
network, every key is applied and the condition is scored; see studies/x6-recovery-cost/study.yaml.

Key families:
- replace: put stored values back (stage-4 BN, all BN, full stage 4, full body), int8.
- additive: add the change Δ made during the visit (BN Δ, low-rank Δ of conv weights, sparse top-k Δ), int8.
- replay: stored training images of the condition, then k fine-tuning steps.
- relearn: n new labelled images per class from a key pool never used in training, then k steps.

Every stored key's byte size is counted from its packed tensors (values, indices, scales) and must fit a budget tier.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from .cifar_pairs import MEAN, STD, load_cifar100_train
from .resnet import ReducedResNet18
from .x5 import augment_fast

# --- Budgets -------------------------------------------------------------------------------------
TIERS = {"b4": 4 * 1024, "b12": 12 * 1024, "b50": 50 * 1024, "b180": 180 * 1024, "b1100": 1100 * 1024}
IMAGE_BYTES = 32 * 32 * 3 + 1           # one uint8 image plus its label


def tier_of(nbytes: int) -> str | None:
    """Smallest budget tier the key fits in, or None if it exceeds every tier."""
    for name, b in TIERS.items():
        if nbytes <= b:
            return name
    return None


# --- Data ----------------------------------------------------------------------------------------
ORDER_SEED = 20261215                   # same class order as x5's main split
N_COND, PER = 20, 5
VAL_PER_CLASS, KEY_PER_CLASS = 100, 50  # the remaining 350 per class are training images


@dataclass
class Condition:
    classes: list[int]
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_key: torch.Tensor                 # labelled pool for relearning; never used in stream training
    y_key: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor


def split_conditions(x: torch.Tensor, fine: torch.Tensor, n_cond: int = N_COND, per: int = PER,
                     val: int = VAL_PER_CLASS, key: int = KEY_PER_CLASS) -> list[Condition]:
    """Fixed split, identical for every run: class order from ORDER_SEED; per class, a seeded shuffle gives
    `val` validation, `key` key-pool and the rest training images. `x` is (N,3,32,32) in [0,1]."""
    order = torch.randperm(int(fine.max()) + 1, generator=torch.Generator().manual_seed(ORDER_SEED)).tolist()
    xs = (x - MEAN) / STD
    out = []
    for t in range(n_cond):
        cls = order[t * per:(t + 1) * per]
        parts = {"tr": [], "ky": [], "va": []}
        labels = {"tr": [], "ky": [], "va": []}
        for k, c in enumerate(cls):
            idx = (fine == c).nonzero().flatten()
            idx = idx[torch.randperm(len(idx), generator=torch.Generator().manual_seed(3000 + c))]
            for name, sl in (("va", idx[:val]), ("ky", idx[val:val + key]), ("tr", idx[val + key:])):
                parts[name].append(sl)
                labels[name].append(torch.full((len(sl),), k))
        cat = {n: torch.cat(parts[n]) for n in parts}
        lab = {n: torch.cat(labels[n]) for n in labels}
        out.append(Condition(cls, xs[cat["tr"]], lab["tr"], xs[cat["ky"]], lab["ky"], xs[cat["va"]], lab["va"]))
    return out


def load_conditions(root: str | None = None) -> list[Condition]:
    x, fine, _, _ = load_cifar100_train(root)   # CIFAR-100 training split only; the test split is never loaded
    return split_conditions(x, fine)


# --- Stream schedule -----------------------------------------------------------------------------
def make_schedule(seed: int, n_segments: int = 100, n_cond: int = N_COND, n_heldout: int = 4):
    """Seen conditions each appear once in the first len(seen) segments (random order), then recur at random
    with no immediate repeat. `n_heldout` conditions, drawn from the seed, never appear."""
    rng = random.Random(seed * 7919 + 1)
    conds = list(range(n_cond))
    rng.shuffle(conds)
    heldout, seen = sorted(conds[:n_heldout]), conds[n_heldout:]
    first = seen[:]
    rng.shuffle(first)
    sched = first[:n_segments]
    while len(sched) < n_segments:
        c = rng.choice(seen)
        if c != sched[-1]:
            sched.append(c)
    return sched, sorted(seen), heldout


# --- Model helpers -------------------------------------------------------------------------------
def make_model(width: int, n_cond: int = N_COND) -> ReducedResNet18:
    return ReducedResNet18(n_heads=n_cond, n_classes=PER, nf=width)


def body_items(model: nn.Module) -> list[tuple[str, torch.Tensor]]:
    """Body parameters and BN running statistics (everything except heads and BN batch counters)."""
    sd = model.state_dict()
    return [(k, v) for k, v in sd.items() if not k.startswith("heads.") and not k.endswith("num_batches_tracked")]


def stage_of(name: str) -> str:
    if name.startswith(("conv1", "bn1")):
        return "stem"
    if name.startswith("blocks."):
        return f"stage{int(name.split('.')[1]) // 2 + 1}"
    return "head"


def is_bn(model: nn.Module, name: str) -> bool:
    mod_name = name.rsplit(".", 1)[0]
    return isinstance(dict(model.named_modules()).get(mod_name), nn.BatchNorm2d)


def select(model: nn.Module, part: str) -> list[str]:
    """Names of state entries in a key's scope: bn4, bn_all, stage4, body, conv4, conv_all."""
    names = []
    for k, v in body_items(model):
        bn, st = is_bn(model, k), stage_of(k)
        conv = v.dim() == 4
        keep = {"bn4": bn and st == "stage4", "bn_all": bn, "stage4": st == "stage4", "body": True,
                "conv4": conv and st == "stage4", "conv_all": conv}[part]
        if keep:
            names.append(k)
    return names


@torch.no_grad()
def accuracy(model: nn.Module, cond: int, x: torch.Tensor, y: torch.Tensor, bs: int = 500) -> float:
    was = model.training
    model.eval()
    model.task = cond
    correct = 0
    for i in range(0, len(x), bs):
        correct += (model(x[i:i + bs]).argmax(1) == y[i:i + bs]).sum().item()
    model.train(was)
    return correct / len(x)


def train_steps(model: nn.Module, cond: int, x: torch.Tensor, y: torch.Tensor, steps: int, lr: float, wd: float,
                g: torch.Generator, batch: int = 64) -> None:
    """`steps` SGD steps (momentum 0.9) on head `cond` and the body, with crop-and-flip augmentation. Batches are
    drawn without replacement within an epoch; a set smaller than `batch` is used whole each step."""
    model.train()
    model.task = cond
    params = list(model.shared_parameters()) + list(model.heads[cond].parameters())
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    n, b = len(x), min(batch, len(x))
    order, pos = torch.randperm(n, generator=g).to(x.device), 0
    for _ in range(steps):
        if pos + b > n:
            order, pos = torch.randperm(n, generator=g).to(x.device), 0
        idx = order[pos:pos + b]
        pos += b
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(augment_fast(x[idx], g)), y[idx]).backward()
        opt.step()


# --- Int8 packing ------------------------------------------------------------------------------
def q8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-tensor int8: values and one fp32 scale."""
    s = t.abs().max().clamp_min(1e-12) / 127.0
    return torch.round(t / s).clamp(-127, 127).to(torch.int8), s.float().reshape(1)


def dq8(v: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return v.float() * s


def nbytes(tensors) -> int:
    return sum(t.numel() * t.element_size() for t in tensors)


@dataclass
class Key:
    name: str
    family: str                          # replace | additive
    payload: dict = field(default_factory=dict)   # name -> packed tensors
    nbytes: int = 0
    tier: str | None = None


def replace_key(name: str, state: dict, names: list[str]) -> Key:
    pay = {k: q8(state[k].float()) for k in names}
    nb = nbytes([t for v in pay.values() for t in v])
    return Key(name, "replace", pay, nb, tier_of(nb))


def bn_delta_key(name: str, after: dict, before: dict, names: list[str]) -> Key:
    pay = {k: q8((after[k] - before[k]).float()) for k in names}
    nb = nbytes([t for v in pay.values() for t in v])
    return Key(name, "additive", {k: ("dense",) + v for k, v in pay.items()}, nb, tier_of(nb))


def lowrank_key(name: str, after: dict, before: dict, names: list[str], rank: int) -> Key:
    """Rank-r truncated SVD of each conv weight's Δ, reshaped (out, in*kh*kw); factors U*sqrt(S), sqrt(S)*Vt,
    each packed int8. A layer whose full Δ is smaller than its factors is stored dense instead."""
    pay, packed = {}, []
    for k in names:
        d = (after[k] - before[k]).float()
        m = d.reshape(d.shape[0], -1)
        r = min(rank, *m.shape)
        if r * (m.shape[0] + m.shape[1]) >= m.numel():
            v = q8(d)
            pay[k] = ("dense",) + v
            packed += list(v)
            continue
        u, s, vt = torch.linalg.svd(m, full_matrices=False)
        a, b = u[:, :r] * s[:r].sqrt(), s[:r].sqrt()[:, None] * vt[:r]
        qa, qb = q8(a), q8(b)
        pay[k] = ("lowrank",) + qa + qb
        packed += list(qa) + list(qb)
    nb = nbytes(packed)
    return Key(name, "additive", pay, nb, tier_of(nb))


def sparse_key(name: str, after: dict, before: dict, names: list[str], budget: int) -> Key:
    """Top-k |Δ| over the whole scope; values int8 with one fp32 scale, indices int32. k fills `budget`."""
    flat = torch.cat([(after[k] - before[k]).float().flatten() for k in names])
    k = max(1, min(flat.numel(), (budget - 4) // 5))
    idx = flat.abs().topk(k).indices.to(torch.int32)
    vals, s = q8(flat[idx.long()])
    nb = nbytes([vals, s, idx])
    shapes = [(n, after[n].shape, after[n].numel()) for n in names]
    return Key(name, "additive", {"__sparse__": (idx, vals, s, shapes)}, nb, tier_of(nb))


def make_keys(after: dict, before: dict, model: nn.Module) -> dict[str, Key]:
    """All stored parameter keys for one visit. `after`/`before`: body state at the end / start of the visit."""
    sel = {p: select(model, p) for p in ("bn4", "bn_all", "stage4", "body", "conv4", "conv_all")}
    bn_aff = [k for k in sel["bn_all"] if k.endswith((".weight", ".bias"))]
    learn = sel["conv_all"] + bn_aff
    keys = [
        replace_key("rep_bn4", after, sel["bn4"]),
        replace_key("rep_bn_all", after, sel["bn_all"]),
        replace_key("rep_stage4", after, sel["stage4"]),
        replace_key("rep_body", after, sel["body"]),
        bn_delta_key("add_bn_all", after, before, sel["bn_all"]),
        lowrank_key("add_lr4_s4", after, before, sel["conv4"], 4),
        lowrank_key("add_lr4_body", after, before, sel["conv_all"], 4),
        lowrank_key("add_lr8_s4", after, before, sel["conv4"], 8),
        lowrank_key("add_lr8_body", after, before, sel["conv_all"], 8),
        sparse_key("add_sp_b50", after, before, learn, TIERS["b50"]),
        sparse_key("add_sp_b180", after, before, learn, TIERS["b180"]),
    ]
    for k in keys:
        assert k.tier is not None, f"byte audit: key {k.name} has {k.nbytes} bytes, over every tier"
    return {k.name: k for k in keys}


@torch.no_grad()
def apply_key(model: nn.Module, key: Key, scale: float = 1.0) -> None:
    """Apply a stored key to `model` in place. Replace keys overwrite; additive keys add `scale` × Δ."""
    sd = model.state_dict()
    if "__sparse__" in key.payload:
        idx, vals, s, shapes = key.payload["__sparse__"]
        delta = torch.zeros(sum(n for _, _, n in shapes), device=vals.device)
        delta[idx.long()] = dq8(vals, s)
        off = 0
        for n, shp, num in shapes:
            sd[n].add_(scale * delta[off:off + num].view(shp).to(sd[n].dtype))
            off += num
    else:
        for n, p in key.payload.items():
            if key.family == "replace":
                sd[n].copy_(dq8(*p).view_as(sd[n]).to(sd[n].dtype))
            elif p[0] == "dense":
                sd[n].add_(scale * dq8(p[1], p[2]).view_as(sd[n]).to(sd[n].dtype))
            else:
                a, b = dq8(p[1], p[2]), dq8(p[3], p[4])
                sd[n].add_(scale * (a @ b).view_as(sd[n]).to(sd[n].dtype))
    for n, v in sd.items():                 # keep BN variances valid after additive updates
        if n.endswith("running_var"):
            v.clamp_(min=1e-5)


def random_like(key: Key, g: torch.Generator) -> Key:
    """Control: a random additive key with the same structure (rank / sparsity pattern size) and the same norm
    per packed tensor as `key`."""
    def rnd(v, s):
        r = torch.randn(v.shape, generator=g).to(v.device)
        target = dq8(v, s).norm()
        return q8(r * (target / r.norm().clamp_min(1e-12)))
    pay = {}
    for n, p in key.payload.items():
        if n == "__sparse__":
            idx, vals, s, shapes = p
            total = sum(m for _, _, m in shapes)
            ridx = torch.randperm(total, generator=g)[:len(idx)].to(idx.device).to(torch.int32)
            pay[n] = (ridx,) + rnd(vals, s) + (shapes,)
        elif p[0] == "dense":
            pay[n] = ("dense",) + rnd(p[1], p[2])
        else:
            pay[n] = ("lowrank",) + rnd(p[1], p[2]) + rnd(p[3], p[4])
    return Key(key.name + "_random", key.family, pay, key.nbytes, key.tier)


def recovery(acc_key: float, acc_none: float, acc_end: float) -> float:
    """Fraction of the lost accuracy recovered: (acc_key − acc_none) / (acc_end − acc_none)."""
    lost = acc_end - acc_none
    return float("nan") if lost <= 0 else (acc_key - acc_none) / lost


def replay_count(tier: str) -> int:
    return TIERS[tier] // IMAGE_BYTES


def reset_head(model: nn.Module, cond: int, seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    head = model.heads[cond]
    with torch.no_grad():
        bound = 1 / math.sqrt(head.in_features)
        head.weight.copy_((torch.rand(head.weight.shape, generator=g) * 2 - 1) * bound)
        head.bias.copy_((torch.rand(head.bias.shape, generator=g) * 2 - 1) * bound)


def snapshot(model: nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def clone_into(dst: nn.Module, state: dict) -> nn.Module:
    dst.load_state_dict(state)
    return dst

