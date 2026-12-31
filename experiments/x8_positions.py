"""x8 design check: does averaging over positions hide uneven use? (studies/x8-use-trace-depth, LOG 2026-12-31)

x7's use trace scores a whole channel: per step, (fraction of positions on) × (mean |dL/dh| over positions). A channel
that matters a lot in one spot of the image and little elsewhere would look average. Here the same plain-SGD stream
(x7's network, data, schedule, 5 epochs, learning rate 0.01, no protection) records, per task, channel and spatial
position, the use trace averaged over the batch only:  u[c, p] += mean_batch(h > 0) × mean_batch(|dL/dh|)  at p.
Training steps alternate between two halves (odd, even), summed separately, so every unevenness can be checked on
the half it was not found on (per-position numbers are noisy, and noise alone looks uneven).
Control, at the end of each task: one pass over the task's training images (no augmentation, eval-mode batch norm,
batches alternating between halves), once through the trained network and once through the untrained network (the
same initial weights, the task's batch-norm row recalibrated on the images, as x7's untrained use trace). Patterns
the untrained network already shows come from the architecture (for example image borders), not from learning.

    python experiments/x8_positions.py run --seed 930 --out OUT
    python experiments/x8_positions.py analyse OUT [--x7 X7_RUN_DIR]

Validation data only; the CIFAR-100 test split is never loaded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl import x5b as B  # noqa: E402
from exccl import x7  # noqa: E402

EPOCHS, LR = 5, 0.01
TOP = 0.06
PEAK = 0.10       # a channel's peak score: mean of its top 10% of positions (at least 2)


def install_positions(model) -> None:
    """Keep x7's per-channel sums and add per-position sums for two halves of the training steps."""
    for u in x7.units(model):
        u._n = 0
        u.pos = [None, None]

        def grab(g, u=u):
            h, g = u._h, g.detach()
            dims = B._unit_dims(h)
            u.sums["use"] += ((h > 0).float().mean(dims) * g.abs().mean(dims)).cpu()   # x7's use trace, unchanged
            up = ((h > 0).float().mean(0) * g.abs().mean(0)).flatten(1).double().cpu()  # (channels, positions)
            k = u._n % 2
            u.pos[k] = up if u.pos[k] is None else u.pos[k] + up
            u._n += 1
            u._h = None
        u._grab = grab


def reset_positions(model) -> None:
    for u in x7.units(model):
        u._n = 0
        u.pos = [None, None]


def collect(model, half: int | None = None):
    return [u.pos[0].float() if half is None else u.pos[half].float() for u in x7.units(model)]


def pos_pass(model, t: int, x, y, bs: int = x7.BATCH) -> tuple[list, list]:
    """Per-position use of one pass over (x, y): no augmentation, no weight updates, eval-mode batch norm."""
    reset_positions(model)
    x7.reset_sums(model)
    for u in x7.units(model):
        u.record = True
    model.eval()
    x7.set_task(model, t)
    for i in range(0, len(x), bs):
        model.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(x[i:i + bs]), y[i:i + bs]).backward()
    for u in x7.units(model):
        u.record = False
    model.zero_grad(set_to_none=True)
    return collect(model, 0), collect(model, 1)


def run(seed: int, out: Path, dev: str, data=None) -> None:
    from exccl.x6 import load_conditions
    name = f"pos_s{seed}"
    if (out / f"{name}.json").exists():
        print(f"exists: {name}")
        return
    conds = load_conditions(data)
    stream, _ = x7.make_schedule(seed)
    tasks = [x7.to_dev(conds[c], dev) for c in stream]
    torch.manual_seed(seed)
    model = x7.make_model().to(dev)
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    install_positions(model)
    untrained = x7.make_model().to(dev)
    install_positions(untrained)
    t0 = time.time()
    arr = {"use": [], "posA": [], "posB": [], "trA": [], "trB": [], "unA": [], "unB": []}
    just = []
    for p, task in enumerate(tasks):
        for bn in B.task_bns(model):
            bn.init_row(p)
        x7.set_task(model, p)
        x7.reset_sums(model)
        reset_positions(model)
        x7.train_task(model, task.x_train, task.y_train, EPOCHS, LR, x7.gen(seed, "train", p), snap=None, record=True)
        just.append(x7.evaluate(model, p, task.x_val, task.y_val)[0])
        arr["use"].append(x7.get_sums(model, "use"))
        arr["posA"].append(collect(model, 0))
        arr["posB"].append(collect(model, 1))
        a, b = pos_pass(model, p, task.x_train, task.y_train)
        arr["trA"].append(a); arr["trB"].append(b)
        untrained.load_state_dict(init_state)
        x7.recalibrate_bn(untrained, p, task.x_train)
        a, b = pos_pass(untrained, p, task.x_train, task.y_train)
        arr["unA"].append(a); arr["unB"].append(b)
        print(f"s{seed} task {p + 1}/16 acc {just[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(arr, out / f"{name}.pt")
    (out / f"{name}.json").write_text(json.dumps({"seed": seed, "epochs": EPOCHS, "lr": LR, "just": just,
                                                  "seconds": time.time() - t0, "device": dev}))
    print(f"wrote {name} ({time.time() - t0:.0f}s)")


# --- analysis -------------------------------------------------------------------------------------------
def xshare(rank_by: np.ndarray, mass: np.ndarray, frac: float = TOP) -> float:
    """Share of `mass` held by the top `frac` of items ranked by `rank_by` (cross-validated top share)."""
    k = max(1, int(round(frac * len(rank_by))))
    idx = np.argsort(-rank_by)[:k]
    return float(mass[idx].sum() / mass.sum())


def tv(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p / p.sum() - q / q.sum()).sum())


def peak(Un: np.ndarray) -> np.ndarray:
    k = max(2, int(round(PEAK * Un.shape[1])))
    return np.sort(Un, axis=1)[:, -k:].mean(1)


def layer_measures(A: np.ndarray, Bm: np.ndarray) -> dict:
    """A, B: (channels, positions) use for the two halves of one task's steps."""
    qa, qb = A.sum(0), Bm.sum(0)                       # the layer's shared spatial profile, per half
    An = A / (qa / qa.mean() + 1e-12)                  # use with the shared spatial profile divided out
    Bn = Bm / (qb / qb.mean() + 1e-12)
    two = lambda f: 0.5 * (f(A, Bm, An, Bn) + f(Bm, A, Bn, An))   # both directions, averaged
    return {
        # whole channels (as x7), cross-validated
        "chan": two(lambda a, b, an, bn: xshare(a.sum(1), b.sum(1))),
        # single (channel, position) cells, raw and with the shared spatial profile divided out
        "cell": two(lambda a, b, an, bn: xshare(a.ravel(), b.ravel())),
        "cell_n": two(lambda a, b, an, bn: xshare(an.ravel(), bn.ravel())),
        # the shared spatial profile itself (positions ranked on one half, measured on the other)
        "prof": two(lambda a, b, an, bn: xshare(a.sum(0), b.sum(0))),
        # channels ranked by their peak (top 10% of positions, profile divided out); measured as the other half's peak
        "peak": two(lambda a, b, an, bn: xshare(peak(an), peak(bn))),
        "peak_mean": two(lambda a, b, an, bn: xshare(an.mean(1), bn.mean(1))),
        # does a channel have its own spatial pattern beyond the layer's shared one?
        "spec": float(np.mean([tv(A[c], qb) for c in range(A.shape[0])])),
        "noise": float(np.mean([tv(A[c], Bm[c]) for c in range(A.shape[0])])),
        "positions": A.shape[1],
    }


SOURCES = {"during training (the use trace's own setting)": ("posA", "posB"),
           "end-of-task pass, trained network": ("trA", "trB"),
           "end-of-task pass, untrained network (architecture only)": ("unA", "unB")}


def analyse(out: Path, x7_dir: Path | None) -> None:
    files = sorted(out.glob("pos_s*.pt"))
    P = print
    stages = x7.unit_stages(x7.make_model())
    per = {}       # source -> seed -> list of (stage, measures)
    control = []
    for f in files:
        seed = int(f.stem.split("_s")[-1])
        D = torch.load(f, weights_only=False)
        for src, (ka, kb) in SOURCES.items():
            rows = []
            for t in range(len(D[ka])):
                for l in range(len(D[ka][t])):
                    A = D[ka][t][l].numpy().astype(float)
                    Bm = D[kb][t][l].numpy().astype(float)
                    rows.append((stages[l], layer_measures(A, Bm)))
            per.setdefault(src, {})[seed] = rows
        if x7_dir is not None:
            g = next(x7_dir.glob(f"run_sgd_none_partA_*_s{seed}.pt"), None)
            if g is not None:
                X = torch.load(g, weights_only=False)
                d = [float((D["use"][t][l] - X["need"][t][l]).abs().max() / (X["need"][t][l].abs().max() + 1e-12))
                     for t in range(len(D["use"])) for l in range(len(D["use"][t]))]
                control.append((seed, max(d)))
    P("# x8 design check: use per channel and position\n")
    P(f"Seeds: {sorted(next(iter(per.values())))}. x7's network (width 20). Per task and unit layer, then mean over tasks and layers within "
      "a seed; mean ± SD over seeds. Every 'top 6%' share is cross-validated: items are ranked on one half of the "
      "training steps and their share is measured on the other half (both ways, averaged). An even spread gives the top 6%'s share of the items: 0.05 for 20 or 40 channels (1 or 2 channels), "
      "0.0625 for 80 or 160, 0.06 for cells and positions.\n")
    if control:
        P("Control, x7 reproduction: max relative difference of the per-channel use trace from x7's saved one: "
          + ", ".join(f"seed {s}: {d:.2e}" for s, d in control) + " (limit 1e-3).\n")
    keys = [("chan", "whole channels (x7's level): top 6% share"),
            ("cell", "single channel-position cells: top 6% share"),
            ("cell_n", "cells, with the layer's shared spatial pattern divided out: top 6% share"),
            ("prof", "positions (the layer's shared spatial pattern): top 6% share"),
            ("peak", "channels ranked by their peak (top 10% of positions): top 6% share of peak"),
            ("peak_mean", "channels ranked by their mean, same normalisation: top 6% share of mean"),
            ("spec", "a channel's own spatial pattern vs the layer's (distance, half A vs half B profile)"),
            ("noise", "noise floor: the same channel's two halves (distance)")]
    sel = {"all": lambda s: True, "stage 1 (32×32)": lambda s: s == 1, "stage 2 (16×16)": lambda s: s == 2,
           "stage 3 (8×8)": lambda s: s == 3, "stage 4 (4×4)": lambda s: s == 4}
    for src, by_seed in per.items():
        P(f"\n## {src}\n")
        P("| measure | " + " | ".join(sel) + " |")
        P("|---|" + "---|" * len(sel))
        for k, label in keys + [("own", "own spatial pattern beyond noise (distance minus noise floor)")]:
            cells = []
            for name, f in sel.items():
                if k == "own":
                    v = [np.mean([m["spec"] - m["noise"] for st, m in rows if f(st)]) for rows in by_seed.values()]
                else:
                    v = [np.mean([m[k] for st, m in rows if f(st)]) for rows in by_seed.values()]
                cells.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}")
            P(f"| {label} | " + " | ".join(cells) + " |")


def cli(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--data", default=None)
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a_ = sub.add_parser("analyse")
    a_.add_argument("out")
    a_.add_argument("--x7", default=None)
    a = ap.parse_args(argv)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if a.cmd == "run":
        run(a.seed, Path(a.out), a.device, a.data)
    else:
        analyse(Path(a.out), Path(a.x7) if a.x7 else None)


if __name__ == "__main__":
    cli()
