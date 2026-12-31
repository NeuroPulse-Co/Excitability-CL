"""x8 design check: where does the use trace's flat spread come from? (studies/x8-use-trace-depth, LOG 2026-12-31)

Trains x7's plain-SGD stream (same network, data, schedule, epochs and learning rate; no protection) and records,
per task and channel, the use trace split into its two parts, plus the task's batch-norm scale:
  - frac: fraction of positions where the channel is on (h > 0), averaged over training steps;
  - grad: mean |dL/dh| over positions, averaged over training steps;
  - use:  x7's use trace, the per-step product frac × grad summed over steps (unchanged);
  - gamma, beta: the task's batch-norm scale and shift for the batch norm on the channel's main path.

    python experiments/x8_parts.py run --seed 930 --out OUT [--width 40]   # one seed (GPU if available); width 20 = x7
    python experiments/x8_parts.py analyse OUT [OUT2 ...] [--x7 X7_RUN_DIR]  # summary (markdown), one column per width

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
from exccl.x5b import TaskBN2d  # noqa: E402

EPOCHS, LR = 5, 0.01          # x7's calibrated settings
TOP = 0.06                    # x7's even budget


# --- recording ----------------------------------------------------------------------------------------
def install_parts(model) -> None:
    """Add per-channel 'frac' and 'grad' sums next to x7's 'use', computed in the same hook from the same tensors."""
    for u in x7.units(model):
        u.sums["frac"] = torch.zeros(u.d)
        u.sums["grad"] = torch.zeros(u.d)

        def grab(g, u=u):
            h, g = u._h, g.detach()
            dims = B._unit_dims(h)
            fr = (h > 0).float().mean(dims)
            gr = g.abs().mean(dims)
            u.sums["use"] += (fr * gr).cpu()
            u.sums["taylor"] += (h * g).abs().mean(dims).cpu()
            u.sums["act"] += h.mean(dims).cpu()
            u.sums["frac"] += fr.cpu()
            u.sums["grad"] += gr.cpu()
            u._h = None
        u._grab = grab


def main_bns(model) -> list[TaskBN2d]:
    """For every unit layer, the batch norm on its main path (the first one feeding it)."""
    out = []
    for _, fs in model.units:
        out.append(next(f.module for f in fs if isinstance(f.module, TaskBN2d)))
    return out


def after_add(model) -> list[bool]:
    """True for unit layers that switch on the sum of a block's output and its shortcut."""
    idx = {id(u): i for i, (u, _) in enumerate(model.units)}
    flags = [False] * len(model.units)
    for blk in model.blocks:
        flags[idx[id(blk.act2)]] = True
    return flags


def make_model(width: int):
    """x7's network (x7.make_model) at another width: nf channels in stage 1, doubling per stage."""
    if width == 20:
        return x7.make_model()
    from exccl.resnet import ReducedResNet18
    m = ReducedResNet18(act=B.IsoUnit, n_heads=x7.N_COND, n_classes=x7.PER, nf=width,
                        norm=lambda c: TaskBN2d(c, x7.N_COND))
    m.shared_bn = False
    return m


def run(seed: int, out: Path, dev: str, data=None, width: int = 20) -> None:
    from exccl.x6 import load_conditions
    name = f"parts_s{seed}" if width == 20 else f"parts_w{width}_s{seed}"
    if (out / f"{name}.json").exists():
        print(f"exists: {name}")
        return
    conds = load_conditions(data)
    stream, _ = x7.make_schedule(seed)
    tasks = [x7.to_dev(conds[c], dev) for c in stream]
    torch.manual_seed(seed)
    model = make_model(width).to(dev)
    install_parts(model)
    bns = main_bns(model)
    t0 = time.time()
    arr = {k: [] for k in ("use", "frac", "grad", "taylor", "act", "gamma", "beta", "steps")}
    just = []
    nb = max(1, len(tasks[0].x_train) // x7.BATCH)
    for p, task in enumerate(tasks):
        for bn in B.task_bns(model):
            bn.init_row(p)
        x7.set_task(model, p)
        x7.reset_sums(model)
        x7.train_task(model, task.x_train, task.y_train, EPOCHS, LR, x7.gen(seed, "train", p), snap=None, record=True)
        just.append(x7.evaluate(model, p, task.x_val, task.y_val)[0])
        for k in ("use", "frac", "grad", "taylor", "act"):
            arr[k].append(x7.get_sums(model, k))
        arr["gamma"].append([bn.weight[p].detach().cpu().clone() for bn in bns])
        arr["beta"].append([bn.bias[p].detach().cpu().clone() for bn in bns])
        arr["steps"].append(EPOCHS * nb)
        print(f"w{width} s{seed} task {p + 1}/16 acc {just[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    arr["after_add"] = after_add(model)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(arr, out / f"{name}.pt")
    (out / f"{name}.json").write_text(json.dumps({"seed": seed, "width": width, "epochs": EPOCHS, "lr": LR, "just": just,
                                                  "seconds": time.time() - t0, "device": dev}))
    print(f"wrote {name} ({time.time() - t0:.0f}s)")


# --- analysis -------------------------------------------------------------------------------------------
def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def top_share(v: np.ndarray, frac: float = TOP) -> float:
    v = np.sort(v)[::-1]
    return float(v[:max(1, int(round(frac * len(v))))].sum() / v.sum())


def cv(v: np.ndarray) -> float:
    return float(v.std() / (abs(v.mean()) + 1e-12))


def analyse(outs: list[Path], x7_dir: Path | None) -> None:
    files = sorted(f for out in outs for f in out.glob("parts_*s*.pt"))
    P = print
    rows = {}   # (width, seed) -> list of per (task, layer) dicts
    acc = {}
    control = []
    for f in files:
        seed = int(f.stem.split("_s")[-1])
        width = int(f.stem.split("_w")[1].split("_")[0]) if "_w" in f.stem else 20
        meta = json.loads(f.with_suffix(".json").read_text()) if f.with_suffix(".json").exists() else {}
        acc[(width, seed)] = float(np.mean(meta["just"])) if "just" in meta else float("nan")
        A = torch.load(f, weights_only=False)
        flags = A["after_add"]
        recs = []
        for t in range(len(A["use"])):
            steps = A["steps"][t]
            for l in range(len(A["use"][t])):
                use = A["use"][t][l].numpy().astype(float)
                fr = A["frac"][t][l].numpy().astype(float) / steps
                gr = A["grad"][t][l].numpy().astype(float) / steps
                ga = np.abs(A["gamma"][t][l].numpy().astype(float))
                be = A["beta"][t][l].numpy().astype(float)
                lf, lg = np.log(fr + 1e-12), np.log(gr + 1e-12)
                recs.append({"after_add": flags[l], "half_use": n_half(use),
                             "cv_use": cv(use), "cv_frac": cv(fr), "cv_grad": cv(gr), "cv_gamma": cv(ga),
                             "top_use": top_share(use), "top_frac": top_share(fr), "top_grad": top_share(gr),
                             "top_gamma": top_share(ga),
                             "mean_frac": fr.mean(), "sd_frac": fr.std(),
                             "extreme_frac": float(((fr < 0.1) | (fr > 0.9)).mean()),
                             "r_use_frac": spearman(use, fr), "r_use_grad": spearman(use, gr),
                             "r_use_gamma": spearman(use, ga),
                             "var_logfrac": lf.var(), "var_loggrad": lg.var(),
                             "mean_beta": be.mean(), "share_beta_neg": float((be < 0).mean())})
        rows[(width, seed)] = recs
        if x7_dir is not None and width == 20:
            g = next(x7_dir.glob(f"run_sgd_none_partA_*_s{seed}.pt"), None)
            if g is not None:
                X = torch.load(g, weights_only=False)
                d = [float((A["use"][t][l] - X["need"][t][l]).abs().max() / (X["need"][t][l].abs().max() + 1e-12))
                     for t in range(len(A["use"])) for l in range(len(A["use"][t]))]
                control.append((seed, max(d)))
    widths = sorted({w for w, _ in rows})
    P("# x8 design check: the use trace's two parts and the batch-norm scale\n")
    P("Per task and unit layer, then mean over tasks and layers within a seed; mean ± SD over seeds. 'top 6%' is "
      "the share of the layer's total held by its top 6% of channels (an even spread gives 0.06; the use trace in "
      "x7: 0.079). 'half' is the share of channels holding half of the layer's use trace (even spread: 0.50).\n")
    for w in widths:
        P(f"- width {w}: seeds {sorted(s for ww, s in rows if ww == w)}")
    P("")
    if control:
        P("Control, x7 reproduction: max relative difference between this run's use trace and x7's saved one: "
          + ", ".join(f"seed {s}: {d:.2e}" for s, d in control) + " (limit 1e-3).\n")
    keys = [("acc", "new-task accuracy right after training (mean over tasks)"),
            ("cv_use", "use trace: coefficient of variation"), ("cv_frac", "how often on: coefficient of variation"),
            ("cv_grad", "how much the result depends on it: coefficient of variation"),
            ("cv_gamma", "batch-norm scale |γ|: coefficient of variation"),
            ("top_use", "use trace: top 6% share"), ("half_use", "use trace: share of channels holding half"),
            ("top_frac", "how often on: top 6% share"),
            ("top_grad", "dependence: top 6% share"), ("top_gamma", "batch-norm scale: top 6% share"),
            ("mean_frac", "how often on: mean"), ("sd_frac", "how often on: SD across channels"),
            ("extreme_frac", "share of channels on < 10% or > 90% of the time"),
            ("r_use_frac", "Spearman, use trace vs how often on"), ("r_use_grad", "Spearman, use trace vs dependence"),
            ("r_use_gamma", "Spearman, use trace vs batch-norm scale"),
            ("var_logfrac", "variance of log(how often on)"), ("var_loggrad", "variance of log(dependence)"),
            ("mean_beta", "batch-norm shift β: mean"), ("share_beta_neg", "share of channels with β < 0")]

    def cell(w, k, sel):
        seeds = sorted(s for ww, s in rows if ww == w)
        if k == "acc":
            v = [acc[(w, s)] for s in seeds]
        else:
            v = [np.mean([r[k] for r in rows[(w, s)] if sel is None or r["after_add"] == sel]) for s in seeds]
        return f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    P("## All layers, by width\n")
    P("| measure | " + " | ".join(f"width {w}" for w in widths) + " |")
    P("|---|" + "---|" * len(widths))
    for k, label in keys:
        P(f"| {label} | " + " | ".join(cell(w, k, None) for w in widths) + " |")
    for w in widths:
        P(f"\n## Width {w}: layers directly after batch norm against layers after the shortcut add\n")
        P("| measure | all layers | directly after batch norm | after the shortcut add |")
        P("|---|---|---|---|")
        for k, label in keys[1:]:
            P(f"| {label} | " + " | ".join(cell(w, k, s) for s in (None, False, True)) + " |")


def n_half(v: np.ndarray) -> float:
    s = np.sort(v)[::-1]
    return float((np.searchsorted(np.cumsum(s) / s.sum(), 0.5) + 1) / len(s))


def cli(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--data", default=None)
    r.add_argument("--width", type=int, default=20)
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a_ = sub.add_parser("analyse")
    a_.add_argument("out", nargs="+")
    a_.add_argument("--x7", default=None)
    a = ap.parse_args(argv)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if a.cmd == "run":
        run(a.seed, Path(a.out), a.device, a.data, a.width)
    else:
        analyse([Path(o) for o in a.out], Path(a.x7) if a.x7 else None)


if __name__ == "__main__":
    cli()
