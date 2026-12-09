"""x1 Part B: one two-task pair (CIFAR-100 superclasses) for one method and seed.

    python experiments/x1_link.py --method exc --config-index 3 --seed 0 --pair 2 --out OUT [--scratch]

Trains the first task then the second (task-incremental: one head per task),
10 epochs each on 2,000 images with batch 64, and records the first task's
accuracy before and after the second task and the second task's accuracy.
With --scratch it also trains a fresh network of the same method and
configuration on the second task alone (for forward transfer). Validation
splits only.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.baselines import EXC_KEYS, _logu  # noqa: E402
from exccl.cifar_pairs import PAIRS, augment, load_cifar100_train, make_task  # noqa: E402
from exccl.hat import HAT, HATGate  # noqa: E402
from exccl.layers import ExcController, ExcitableReLU  # noqa: E402
from exccl.metrics import accuracy  # noqa: E402
from exccl.resnet import ReducedResNet18  # noqa: E402
from exccl.third_party.upgd import UPGD  # noqa: E402

EPOCHS, BATCH, MOMENTUM = 10, 64, 0.9
METHODS_B = ("sgd", "ewc", "upgd", "hat", "exc")
ABLATIONS_B = {"exc_no_boost": {"beta": 0.0}, "exc_random_boost": {"boost_mode": "random"}}
N_CONFIGS = 40
LR_B = (1e-3, 1e-1)

SPACES_B = {
    "sgd": lambda r: {"lr": _logu(r, *LR_B)},
    "ewc": lambda r: {"lr": _logu(r, *LR_B), "lamda": _logu(r, 1.0, 1e4)},
    "upgd": lambda r: {"lr": _logu(r, *LR_B), "weight_decay": _logu(r, 1e-5, 1e-2),
                       "beta_utility": r.choice([0.9, 0.99, 0.999, 0.9999]), "sigma": _logu(r, 1e-4, 1e-1)},
    "hat": lambda r: {"lr": _logu(r, *LR_B), "c": _logu(r, 0.1, 2.5), "s_max": r.choice([100.0, 200.0, 400.0])},
    "exc": lambda r: {"lr": _logu(r, *LR_B), "kappa": _logu(r, 1e-3, 3e1), "eta_e": _logu(r, 1e-4, 1e-2),
                      "rho": r.uniform(0.05, 0.5), "beta": _logu(r, 1e-2, 1.0), "tau_link": _logu(r, 10, 3000)},
}


def config_b(method: str, index: int) -> dict:
    r = random.Random(f"x1b-{method}")
    return [SPACES_B[method](r) for _ in range(N_CONFIGS)][index]


def build_b(method: str, cfg: dict, seed: int, device: str):
    torch.manual_seed(seed)
    base = "exc" if method in ABLATIONS_B else method
    ctl = hat = None
    if base == "exc":
        kw = {k: cfg[k] for k in EXC_KEYS if k in cfg}
        kw.update(ABLATIONS_B.get(method, {}))
        counter = iter(range(10_000))
        model = ReducedResNet18(act=lambda c: ExcitableReLU(c, seed=seed * 1000 + next(counter), **kw))
        ctl = ExcController([([f.module for f in feeders], u) for u, feeders in model.units])
    elif base == "hat":
        model = ReducedResNet18(act=lambda c: HATGate(c, 2))
        hat = HAT(model, s_max=cfg["s_max"], c=cfg["c"])
    else:
        model = ReducedResNet18()
    model.to(device)
    if base == "upgd":
        # Group 0: shared weights; group 1: the current task's head (swapped in train_task). The official
        # UPGD does not skip parameters without gradients, and must not perturb an inactive head.
        opt = UPGD([{"params": model.shared_parameters()}, {"params": list(model.heads[0].parameters())}],
                   lr=cfg["lr"], weight_decay=cfg["weight_decay"], beta_utility=cfg["beta_utility"], sigma=cfg["sigma"])
    elif base == "hat":
        # Plain SGD as in the HAT paper: momentum would keep moving earlier tasks' embeddings/weights.
        opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"])
    else:
        opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=MOMENTUM)
    return model, opt, ctl, hat


def train_task(model, opt, ctl, hat, task_id, data, g, device, ewc=None):
    x, y = data.x_train.to(device), data.y_train.to(device)
    model.train()
    model.task = task_id
    if isinstance(opt, UPGD):
        opt.param_groups[1]["params"] = list(model.heads[task_id].parameters())
    nb = len(x) // BATCH
    for _ in range(EPOCHS):
        order = torch.randperm(len(x), generator=g).to(device)
        for b in range(nb):
            idx = order[b * BATCH:(b + 1) * BATCH]
            s = None
            if hat is not None:
                s = hat.anneal(b, nb)
                hat.set(task_id, s)
            opt.zero_grad()
            loss = F.cross_entropy(model(augment(x[idx], g)), y[idx])
            if hat is not None:
                loss = loss + hat.reg()
            if ewc is not None:
                loss = loss + ewc.penalty()
            loss.backward()
            if ctl is not None:
                ctl.scale_grads()
            if hat is not None:
                hat.condition(s)
                nn.utils.clip_grad_norm_(model.parameters(), 10_000)
            opt.step()
            if ctl is not None:
                ctl.update()
            if hat is not None:
                hat.clamp()
    if hat is not None:
        hat.set(task_id, hat.s_max)
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite loss")


class EWCPenalty:
    """Classic EWC after the first task: diagonal empirical Fisher on its training data, shared params only."""

    def __init__(self, model, data, lamda, device, batches=32):
        self.lamda = lamda
        self.params = model.shared_parameters()
        self.anchor = [p.detach().clone() for p in self.params]
        self.fisher = [torch.zeros_like(p) for p in self.params]
        model.eval()
        x, y = data.x_train.to(device), data.y_train.to(device)
        n = 0
        for i in range(0, min(len(x), batches * BATCH), BATCH):
            model.zero_grad()
            F.cross_entropy(model(x[i:i + BATCH]), y[i:i + BATCH]).backward()
            for f, p in zip(self.fisher, self.params):
                if p.grad is not None:
                    f += p.grad.detach() ** 2
            n += 1
        for f in self.fisher:
            f /= max(n, 1)
        model.zero_grad()
        model.train()

    def penalty(self):
        return self.lamda / 2 * sum((f * (p - a) ** 2).sum() for f, p, a in zip(self.fisher, self.params, self.anchor))


def val_acc(model, task_id, data, device, hat=None):
    if hat is not None:
        hat.set(task_id, hat.s_max)
    model.task = task_id
    return accuracy(model, data.x_val.to(device), data.y_val.to(device), batch=250)


def run_pair(method, cfg, seed, first, second, device="cpu", scratch=False) -> dict:
    t0 = time.time()
    g = torch.Generator().manual_seed(seed + 11)
    model, opt, ctl, hat = build_b(method, cfg, seed, device)
    train_task(model, opt, ctl, hat, 0, first, g, device)
    a_first_before = val_acc(model, 0, first, device, hat)
    ewc = EWCPenalty(model, first, cfg["lamda"], device) if method == "ewc" else None
    if hat is not None:
        hat.consolidate()
    train_task(model, opt, ctl, hat, 1, second, g, device, ewc)
    out = {"first_before": a_first_before, "first_after": val_acc(model, 0, first, device, hat),
           "second": val_acc(model, 1, second, device, hat)}
    out["forgetting"] = out["first_before"] - out["first_after"]
    if scratch:
        g2 = torch.Generator().manual_seed(seed + 11)
        m2, o2, c2, h2 = build_b(method, cfg, seed, device)
        train_task(m2, o2, c2, h2, 1, second, g2, device)
        out["second_scratch"] = val_acc(m2, 1, second, device, h2)
        out["fwt"] = out["second"] - out["second_scratch"]
    out["seconds"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--config-index", type=int)
    grp.add_argument("--config-json")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--pair", type=int, required=True, help=f"0..{len(PAIRS) - 1}")
    ap.add_argument("--scratch", action="store_true")
    ap.add_argument("--out", default=os.environ.get("NP_RUN_DIR", "outputs/x1b"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    base = "exc" if a.method in ABLATIONS_B else a.method
    if a.config_index is not None:
        cfg, tag = config_b(base, a.config_index), f"c{a.config_index:02d}"
    else:
        cfg, tag = json.loads(Path(a.config_json).read_text())[base], "chosen"
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{a.method}_{tag}_s{a.seed}_p{a.pair}.json"
    if path.exists():
        print(f"exists, skipping: {path}")
        return
    kind, sa, sb = PAIRS[a.pair]
    x, fine, coarse, names = load_cifar100_train()
    first, second = make_task(x, fine, coarse, names, sa), make_task(x, fine, coarse, names, sb)
    try:
        res = run_pair(a.method, cfg, a.seed, first, second, a.device, a.scratch)
    except FloatingPointError:
        res = {"diverged": True, "first_before": 20.0, "first_after": 20.0, "second": 20.0, "forgetting": 0.0}
    res.update({"method": a.method, "cfg": cfg, "seed": a.seed, "pair": a.pair, "kind": kind,
                "first": sa, "second_task": sb})
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.rename(path)
    print(f"{a.method} {tag} s{a.seed} p{a.pair} {kind}: first {res['first_before']:.1f}->{res['first_after']:.1f} "
          f"second {res['second']:.1f}" + (f" fwt {res['fwt']:.1f}" if "fwt" in res else "") + f" -> {path}")


if __name__ == "__main__":
    main()
