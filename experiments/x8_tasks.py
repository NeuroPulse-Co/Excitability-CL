"""x8 design check: is the use trace flat because of the tasks or because of the network? (x8 LOG 2026-12-31)

A 2 × 2 comparison, everything else held equal:
  - network: x7's image network (reduced ResNet-18, width 20, per-task batch norm; units are channels) or x1's
    network (784/3072-1000-1000 with ReLU, no batch norm; units are neurons);
  - tasks: x7's Split CIFAR-100 groups (natural images that share low-level features) or permuted MNIST (each task
    shuffles the pixels with its own permutation, so tasks share almost nothing, as in x1).
Each run: 16 tasks of 5 classes, 350 training and 100 validation images per class, a 5-way head per task (task
identity given), 5 epochs, batch 64, SGD with momentum 0.9, learning rate 0.01, no augmentation (the same in all four
cells; x7 used crop-and-flip, so the image network on CIFAR here differs from x7 in that one respect). No protection.
Per task and unit, the use trace (x1/x7 rule: per step, fraction of positions/batch items on × mean |dL/dh|) is
summed separately over odd and even steps, so shares can be cross-validated; the fraction on is kept too.
Control: the same measurement on the untrained network (the run's initial weights), over the same batches and the
same number of steps but with no weight updates. Unevenness it already shows is built into the network, not learned.

    python experiments/x8_tasks.py run --net cnn|mlp|mlpbn --tasks cifar|pmnist --seed 930 --out OUT
    python experiments/x8_tasks.py analyse OUT [OUT2 ...]

Permuted MNIST per task: a seeded pixel permutation and 5 seeded digit classes (relabelled 0-4); images drawn without
replacement from the MNIST training split, training and validation disjoint. For the image network the 28 × 28 image
is zero-padded to 32 × 32 and repeated over 3 colour channels. Validation data only; no test split is loaded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl import x5b as B  # noqa: E402
from exccl import x7  # noqa: E402
from exccl.layers import _unit_dims  # noqa: E402

EPOCHS, LR, BATCH, MOM = 5, 0.01, 64, 0.9
N_TASKS, PER, N_TRAIN, N_VAL = 16, 5, 350, 100
TOP = 0.06


# --- tasks -----------------------------------------------------------------------------------------------
def cifar_tasks(seed: int, data=None):
    from exccl.x6 import load_conditions
    conds = load_conditions(data)
    stream, _ = x7.make_schedule(seed)
    return [(conds[c].x_train, conds[c].y_train, conds[c].x_val, conds[c].y_val) for c in stream[:N_TASKS]]


def load_mnist_raw(root) -> tuple[torch.Tensor, torch.Tensor]:
    """MNIST *training* split from the raw idx files (root/MNIST/raw), as (N, 784) floats in [0, 1] and labels.
    Same values as exccl.streams.load_mnist_train, without needing torchvision (absent on the server's environment)."""
    raw = Path(root) / "MNIST" / "raw"
    img = (raw / "train-images-idx3-ubyte").read_bytes()
    lab = (raw / "train-labels-idx1-ubyte").read_bytes()
    assert int.from_bytes(img[:4], "big") == 2051 and int.from_bytes(lab[:4], "big") == 2049, "not MNIST idx files"
    n = int.from_bytes(img[4:8], "big")
    x = torch.frombuffer(bytearray(img[16:]), dtype=torch.uint8).view(n, 784).float().div_(255.0)
    y = torch.frombuffer(bytearray(lab[8:]), dtype=torch.uint8).long()
    assert len(y) == n == 60000
    return x, y


def pmnist_tasks(seed: int, data=None):
    try:
        from exccl.streams import load_mnist_train
        x, y = load_mnist_train(data)
    except ModuleNotFoundError:
        x, y = load_mnist_raw(data)
    out = []
    for t in range(N_TASKS):
        g = torch.Generator().manual_seed(seed * 100_003 + 7_919 * (t + 1))
        perm = torch.randperm(784, generator=g)
        digits = torch.randperm(10, generator=g)[:PER]
        xtr, ytr, xva, yva = [], [], [], []
        for k, d in enumerate(digits.tolist()):
            idx = (y == d).nonzero().flatten()
            idx = idx[torch.randperm(len(idx), generator=g)]
            tr, va = idx[:N_TRAIN], idx[N_TRAIN:N_TRAIN + N_VAL]
            xtr.append(x[tr][:, perm]); xva.append(x[va][:, perm])
            ytr.append(torch.full((len(tr),), k)); yva.append(torch.full((len(va),), k))
        out.append((torch.cat(xtr), torch.cat(ytr), torch.cat(xva), torch.cat(yva)))
    return out


def to_input(x: torch.Tensor, net: str, tasks: str) -> torch.Tensor:
    if tasks == "pmnist":
        if net == "cnn":
            return F.pad(x.view(-1, 1, 28, 28), (2, 2, 2, 2)).repeat(1, 3, 1, 1)
        return x
    return x if net == "cnn" else x.flatten(1)


# --- networks ---------------------------------------------------------------------------------------------
class MLP(nn.Module):
    """x1's network: in -> 1000 -> 1000 (ReLU), one 5-way head per task, no batch norm.
    With bn=True ('mlpbn', x8 LOG 2026-12-31 batch-norm check): per-task batch norm between each layer and its
    ReLU, exactly as in x7's image network (x5b.TaskBN2d: one row per task, each new row started from the
    previous task's). Nothing else differs."""

    def __init__(self, d_in: int, hidden: int = 1000, bn: bool = False):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d_in, hidden), nn.Linear(hidden, hidden)
        self.bns = nn.ModuleList(B.TaskBN2d(hidden, N_TASKS) for _ in range(2)) if bn else None
        self.act1, self.act2 = B.IsoUnit(hidden), B.IsoUnit(hidden)
        self.units = [(self.act1, []), (self.act2, [])]
        self.heads = nn.ModuleList(nn.Linear(hidden, PER) for _ in range(N_TASKS))
        self.task = 0

    def _norm(self, i: int, z):
        return z if self.bns is None else self.bns[i](z[:, :, None, None])[:, :, 0, 0]

    def forward(self, x):
        h = self.act1(self._norm(0, self.fc1(x)))
        return self.heads[self.task](self.act2(self._norm(1, self.fc2(h))))


def make_net(net: str, tasks: str):
    if net == "cnn":
        return x7.make_model()
    return MLP(784 if tasks == "pmnist" else 3072, bn=(net == "mlpbn"))


def set_task(model, net: str, t: int) -> None:
    if net == "cnn":
        for bn in B.task_bns(model):
            bn.init_row(t)
        x7.set_task(model, t)
    else:
        model.task = t
        for bn in B.task_bns(model):
            bn.init_row(t)
            bn.task = t


def units(model):
    return [u for u, _ in model.units]


def install(model) -> None:
    for u in units(model):
        u.halves = [torch.zeros(u.d, dtype=torch.float64), torch.zeros(u.d, dtype=torch.float64)]
        u.frac = torch.zeros(u.d, dtype=torch.float64)
        u._n = 0

        def grab(g, u=u):
            h, g = u._h, g.detach()
            dims = _unit_dims(h)
            fr = (h > 0).float().mean(dims)
            u.halves[u._n % 2] += (fr * g.abs().mean(dims)).double().cpu()
            u.frac += fr.double().cpu()
            u._n += 1
            u._h = None
        u._grab = grab


def reset(model) -> None:
    for u in units(model):
        u.halves[0].zero_(); u.halves[1].zero_(); u.frac.zero_(); u._n = 0


# --- run ---------------------------------------------------------------------------------------------------
def run(net: str, tasks: str, seed: int, out: Path, dev: str, data=None) -> None:
    name = f"tasks_{net}_{tasks}_s{seed}"
    if (out / f"{name}.json").exists():
        print(f"exists: {name}")
        return
    T = cifar_tasks(seed, data) if tasks == "cifar" else pmnist_tasks(seed, data)
    T = [tuple(a.to(dev) for a in tk) for tk in T]
    torch.manual_seed(seed)
    model = make_net(net, tasks).to(dev)
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    install(model)
    untrained = make_net(net, tasks).to(dev)
    install(untrained)
    g = torch.Generator().manual_seed(seed * 7 + 1)
    t0 = time.time()
    arr = {"A": [], "B": [], "frac": [], "steps": [], "uA": [], "uB": [], "ufrac": []}
    acc = []
    for p, (xtr, ytr, xva, yva) in enumerate(T):
        set_task(model, net, p)
        reset(model)
        for u in units(model):
            u.record = True
        opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOM)
        model.train()
        n, steps = len(xtr), 0
        orders = [torch.randperm(n, generator=g).to(dev) for _ in range(EPOCHS)]
        for order in orders:
            for i in range(n // BATCH):
                idx = order[i * BATCH:(i + 1) * BATCH]
                loss = F.cross_entropy(model(to_input(xtr[idx], net, tasks)), ytr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                steps += 1
        for u in units(model):
            u.record = False
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(to_input(xva[i:i + 500], net, tasks)).argmax(1) for i in range(0, len(xva), 500)])
        acc.append(float((pred == yva).float().mean()))
        arr["A"].append([u.halves[0].float().clone() for u in units(model)])
        arr["B"].append([u.halves[1].float().clone() for u in units(model)])
        arr["frac"].append([(u.frac / steps).float().clone() for u in units(model)])
        arr["steps"].append(steps)
        # control: the untrained network, same batches and steps, no updates (train-mode forward, as in training)
        untrained.load_state_dict(init_state)
        set_task(untrained, net, p)
        reset(untrained)
        for u in units(untrained):
            u.record = True
        untrained.train()
        for order in orders:
            for i in range(n // BATCH):
                idx = order[i * BATCH:(i + 1) * BATCH]
                untrained.zero_grad(set_to_none=True)
                F.cross_entropy(untrained(to_input(xtr[idx], net, tasks)), ytr[idx]).backward()
        for u in units(untrained):
            u.record = False
        untrained.zero_grad(set_to_none=True)
        arr["uA"].append([u.halves[0].float().clone() for u in units(untrained)])
        arr["uB"].append([u.halves[1].float().clone() for u in units(untrained)])
        arr["ufrac"].append([(u.frac / steps).float().clone() for u in units(untrained)])
        print(f"{net} {tasks} s{seed} task {p + 1}/{N_TASKS} acc {acc[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(arr, out / f"{name}.pt")
    (out / f"{name}.json").write_text(json.dumps({"net": net, "tasks": tasks, "seed": seed, "acc": acc,
                                                  "seconds": time.time() - t0, "device": dev}))
    print(f"wrote {name} ({time.time() - t0:.0f}s)")


# --- analysis ----------------------------------------------------------------------------------------------
def xshare(rank_by, mass, frac=TOP) -> float:
    k = max(1, int(round(frac * len(rank_by))))
    return float(mass[np.argsort(-rank_by)[:k]].sum() / mass.sum())


def n_half(v) -> float:
    s = np.sort(v)[::-1]
    return float((np.searchsorted(np.cumsum(s) / s.sum(), 0.5) + 1) / len(s))


def analyse(outs: list[Path]) -> None:
    res: dict = {}
    for f in sorted(f for out in outs for f in out.glob("tasks_*.pt")):
        meta = json.loads(f.with_suffix(".json").read_text())
        D = torch.load(f, weights_only=False)
        cell = (meta["net"], meta["tasks"])
        for src, (ka, kb, kf) in {"trained": ("A", "B", "frac"), "untrained": ("uA", "uB", "ufrac")}.items():
          rows = []
          for t in range(len(D[ka])):
            for l in range(len(D[ka][t])):
                a, b = D[ka][t][l].numpy().astype(float), D[kb][t][l].numpy().astype(float)
                fr = D[kf][t][l].numpy().astype(float)
                u = a + b
                k = max(1, int(round(TOP * len(u))))
                rows.append({"xtop": 0.5 * (xshare(a, b) + xshare(b, a)), "top": xshare(u, u),
                             "even": k / len(u), "half": n_half(u),
                             "extreme": float(((fr < 0.1) | (fr > 0.9)).mean()), "dead": float((fr < 0.01).mean())})
          res.setdefault((src,) + cell, []).append(({k: np.mean([r[k] for r in rows]) for k in rows[0]},
                                                    float(np.mean(meta["acc"]))))
    P = print
    P("# x8 design check: tasks against network\n")
    P("Mean ± SD over seeds; per task and layer, then mean within a seed. 'cross-validated top 6%': units ranked on "
      "odd training steps, their share measured on even steps and the reverse, averaged (noise cannot inflate it). "
      "'even spread' is the top 6%'s share if every unit were used equally.\n")
    names = {("mlp", "pmnist"): "neurons (x1's network), permuted MNIST", ("mlp", "cifar"): "neurons, Split CIFAR",
             ("cnn", "pmnist"): "channels (x7's network), permuted MNIST", ("cnn", "cifar"): "channels, Split CIFAR",
             ("mlpbn", "pmnist"): "neurons + batch norm, permuted MNIST",
             ("mlpbn", "cifar"): "neurons + batch norm, Split CIFAR"}
    keys = [("xtop", "use trace, cross-validated top 6% share"), ("top", "use trace, top 6% share (as earlier checks)"),
            ("even", "even spread (reference)"), ("half", "share of units holding half of the use"),
            ("extreme", "share of units on < 10% or > 90% of the time"), ("dead", "share of units on < 1% of the time")]
    for src in ("trained", "untrained"):
        cells = [c for c in names if (src,) + c in res]
        if not cells:
            continue
        P(f"\n## {'During training (the use trace)' if src == 'trained' else 'Untrained network, same batches, no updates (built in)'}\n")
        P("| measure | " + " | ".join(names[c] for c in cells) + " |")
        P("|---|" + "---|" * len(cells))
        P("| seeds | " + " | ".join(str(len(res[(src,) + c])) for c in cells) + " |")
        if src == "trained":
            P("| new-task accuracy (mean over tasks) | " + " | ".join(
                f"{np.mean([a for _, a in res[(src,) + c]]):.3f} ± {np.std([a for _, a in res[(src,) + c]]):.3f}"
                for c in cells) + " |")
        for k, label in keys:
            P(f"| {label} | " + " | ".join(
                f"{np.mean([m[k] for m, _ in res[(src,) + c]]):.3f} ± {np.std([m[k] for m, _ in res[(src,) + c]]):.3f}"
                for c in cells) + " |")
    have = [c for c in names if ("trained",) + c in res and ("untrained",) + c in res]
    x = {(s,) + c: np.mean([m["xtop"] for m, _ in res[(s,) + c]]) for s in ("trained", "untrained") for c in have}
    if have:
        P("\n## Effects on the cross-validated top 6% share\n")
        P("| | trained | untrained (built in) | learned (trained − untrained) |")
        P("|---|---|---|---|")
        for c in have:
            P(f"| {names[c]} | {x[('trained',) + c]:.3f} | {x[('untrained',) + c]:.3f} | "
              f"{x[('trained',) + c] - x[('untrained',) + c]:+.3f} |")
        P("")
    for tk in ("cifar", "pmnist"):
        if all((n, tk) in have for n in ("mlp", "mlpbn", "cnn")):
            for s in ("trained", "untrained"):
                gap = x[(s, "mlp", tk)] - x[(s, "cnn", tk)]
                drop = x[(s, "mlp", tk)] - x[(s, "mlpbn", tk)]
                P(f"Batch-norm effect, {tk}, {s} (neurons − neurons with batch norm): {drop:+.3f}; neurons − channels: "
                  f"{gap:+.3f}; share of that gap closed: {drop / gap if gap else float('nan'):.2f}")
    if all(c in have for c in [("mlp", "pmnist"), ("mlp", "cifar"), ("cnn", "pmnist"), ("cnn", "cifar")]):
        lt = {c: x[('trained',) + c] - x[('untrained',) + c] for c in have}
        P(f"\nTask effect in the image network, trained (permuted MNIST − Split CIFAR): "
          f"{x[('trained', 'cnn', 'pmnist')] - x[('trained', 'cnn', 'cifar')]:+.3f}; learned part: "
          f"{lt[('cnn', 'pmnist')] - lt[('cnn', 'cifar')]:+.3f}")
        P(f"Network effect on Split CIFAR, trained (neurons − channels): "
          f"{x[('trained', 'mlp', 'cifar')] - x[('trained', 'cnn', 'cifar')]:+.3f}; learned part: "
          f"{lt[('mlp', 'cifar')] - lt[('cnn', 'cifar')]:+.3f}")
        P(f"Task effect in the neuron network, trained: "
          f"{x[('trained', 'mlp', 'pmnist')] - x[('trained', 'mlp', 'cifar')]:+.3f}; learned part: "
          f"{lt[('mlp', 'pmnist')] - lt[('mlp', 'cifar')]:+.3f}")


def cli(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--net", required=True, choices=("cnn", "mlp", "mlpbn"))
    r.add_argument("--tasks", required=True, choices=("cifar", "pmnist"))
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--data", default=None)
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a_ = sub.add_parser("analyse")
    a_.add_argument("out", nargs="+")
    a = ap.parse_args(argv)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if a.cmd == "run":
        run(a.net, a.tasks, a.seed, Path(a.out), a.device, a.data)
    else:
        analyse([Path(o) for o in a.out])


if __name__ == "__main__":
    cli()
