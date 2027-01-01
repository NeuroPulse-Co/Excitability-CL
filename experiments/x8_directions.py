"""x8 design check: flat across channels, but concentrated along directions? (x8 LOG 2027-01-01)

The use trace is spread almost evenly over x7's channels. Protecting *directions* (mixtures of channels, as gradient
projection methods such as GPM do) only has an advantage if a layer's activity is concentrated along a few
directions. This measures that, before any direction protection is built.

Training as in the task-type check's image network on Split CIFAR (x8_tasks: x7's network, width 20, per-task batch
norm, 16 tasks, 5 epochs, no augmentation, no protection). After each task, on a copy (train-mode batch norm, no
updates, no gradients), the task's training images (a seeded subset of 1000, split alternately into halves A and B)
are passed through the network and, per unit layer, the second-moment matrix of the layer's output over images and
positions is summed per half (R = sum h h^T, C x C), with the sum of h and the count, so a centred version can be
formed. The same is done on the untrained network (the run's initial weights) for the built-in part.

Analysis, per task and layer, then mean over layers, tasks and seeds; k = max(1, round(6% of C)):
  - top-6% share of held-out activity: channels ranked by their activity on half A, share of half B's activity they
    hold; directions = the top-k eigenvectors of half A's matrix, share of half B's activity along them; both ways.
  - share of dimensions needed to hold 90% / 97% of held-out activity (ordering fitted on one half, energy measured
    on the other), for channels and for directions.
  - uncentred (what GPM protects: all activity, including the shared mean direction) and centred (structure beyond
    the mean).
  - GPM-style memory (Saha et al. 2021), descriptive: after each task, add the fewest new directions so that the
    stored basis holds >= eps of that task's activity (eps 0.90 and 0.97); report the share of each layer's space
    filled after tasks 1, 2, 4, 8, 16. The network here is trained without projection, so this only estimates how
    fast such a memory would fill.

    python experiments/x8_directions.py run --seed 930 --data CIFAR_ROOT --out OUT
    python experiments/x8_directions.py analyse OUT
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import x8_tasks as XT  # noqa: E402

N_MEASURE, MB = 1000, 100
TOP = 0.06
EPS = (0.90, 0.97)


@torch.no_grad()
def measure(model, t: int, x: torch.Tensor, idx: torch.Tensor) -> list[dict]:
    """Per unit layer: for halves A/B, R = sum h h^T (float64), s = sum h, n = count (over images and positions)."""
    m = copy.deepcopy(model)
    XT.x7.set_task(m, t)  # select task t's head and batch-norm row; no init_row (that would overwrite the trained row)
    m.train()
    units = XT.units(m)
    for u in units:
        u.record = False
    out = [{"R": [None, None], "s": [None, None], "n": [0, 0]} for _ in units]
    cur = {}
    hooks = [u.register_forward_hook(lambda mod, inp, h, i=i: cur.__setitem__(i, h)) for i, u in enumerate(units)]
    halves = [idx[0::2], idx[1::2]]
    for hv, sel in enumerate(halves):
        for j in range(0, len(sel), MB):
            cur.clear()
            m(XT.to_input(x[sel[j:j + MB]], "cnn", "cifar"))
            for i, h in cur.items():
                c = h.shape[1]
                v = h.transpose(0, 1).reshape(c, -1).double()
                R, s = v @ v.T, v.sum(1)
                o = out[i]
                o["R"][hv] = R if o["R"][hv] is None else o["R"][hv] + R
                o["s"][hv] = s if o["s"][hv] is None else o["s"][hv] + s
                o["n"][hv] += v.shape[1]
    for hk in hooks:
        hk.remove()
    return [{"RA": o["R"][0].float().cpu(), "RB": o["R"][1].float().cpu(), "sA": o["s"][0].float().cpu(),
             "sB": o["s"][1].float().cpu(), "nA": o["n"][0], "nB": o["n"][1]} for o in out]


def run(seed: int, out: Path, dev: str, data=None) -> None:
    name = f"dirs_s{seed}"
    if (out / f"{name}.json").exists():
        print(f"exists: {name}")
        return
    T = [tuple(a.to(dev) for a in tk) for tk in XT.cifar_tasks(seed, data)]
    torch.manual_seed(seed)
    model = XT.make_net("cnn", "cifar").to(dev)
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    untrained = XT.make_net("cnn", "cifar").to(dev)
    untrained.load_state_dict(init_state)
    g = torch.Generator().manual_seed(seed * 7 + 1)
    gm = torch.Generator().manual_seed(seed * 11 + 5)
    t0 = time.time()
    rec = {"trained": [], "untrained": []}
    acc = []
    for p, (xtr, ytr, xva, yva) in enumerate(T):
        XT.set_task(model, "cnn", p)
        opt = torch.optim.SGD(model.parameters(), lr=XT.LR, momentum=XT.MOM)
        model.train()
        n = len(xtr)
        for _ in range(XT.EPOCHS):
            order = torch.randperm(n, generator=g).to(dev)
            for i in range(n // XT.BATCH):
                idx = order[i * XT.BATCH:(i + 1) * XT.BATCH]
                loss = F.cross_entropy(model(XT.to_input(xtr[idx], "cnn", "cifar")), ytr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(XT.to_input(xva[i:i + 500], "cnn", "cifar")).argmax(1)
                              for i in range(0, len(xva), 500)])
        acc.append(float((pred == yva).float().mean()))
        sel = torch.randperm(n, generator=gm)[:N_MEASURE].to(dev)
        rec["trained"].append(measure(model, p, xtr, sel))
        rec["untrained"].append(measure(untrained, p, xtr, sel))
        print(f"dirs s{seed} task {p + 1}/{XT.N_TASKS} acc {acc[-1]:.3f} ({time.time() - t0:.0f}s)", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(rec, out / f"{name}.pt")
    (out / f"{name}.json").write_text(json.dumps({"seed": seed, "acc": acc, "seconds": time.time() - t0,
                                                  "device": dev}))
    print(f"wrote {name} ({time.time() - t0:.0f}s)")


# --- analysis ----------------------------------------------------------------------------------------------
def _mats(L: dict, centred: bool):
    RA, RB = L["RA"].double().numpy(), L["RB"].double().numpy()
    if centred:
        mA, mB = L["sA"].double().numpy() / L["nA"], L["sB"].double().numpy() / L["nB"]
        RA = RA / L["nA"] - np.outer(mA, mA)
        RB = RB / L["nB"] - np.outer(mB, mB)
    return RA, RB


def _eig_desc(R):
    w, V = np.linalg.eigh(0.5 * (R + R.T))
    o = np.argsort(-w)
    return V[:, o]


def _held_out(fit, test, k: int) -> dict:
    """Channels and directions ordered on `fit`, held-out energy measured on `test`."""
    tot = np.trace(test)
    ch_order = np.argsort(-np.diag(fit))
    ch_cum = np.cumsum(np.diag(test)[ch_order]) / tot
    V = _eig_desc(fit)
    dir_cum = np.cumsum(np.einsum("ij,ik,kj->j", V, test, V)) / tot
    C = len(ch_cum)
    r = {"ch_top": ch_cum[k - 1], "dir_top": dir_cum[k - 1]}
    for e in (0.90, 0.97):
        r[f"ch_{int(e * 100)}"] = (np.searchsorted(ch_cum, e - 1e-12) + 1) / C
        r[f"dir_{int(e * 100)}"] = (np.searchsorted(dir_cum, e - 1e-12) + 1) / C
    return r


def layer_measures(L: dict, centred: bool) -> dict:
    RA, RB = _mats(L, centred)
    C = RA.shape[0]
    k = max(1, int(round(TOP * C)))
    a, b = _held_out(RA, RB, k), _held_out(RB, RA, k)
    r = {key: 0.5 * (a[key] + b[key]) for key in a}
    r["even"] = k / C
    return r


def gpm_fill(task_layers: list[list[dict]], eps: float) -> np.ndarray:
    """Share of each layer's space held by a GPM-style basis after each task; array (tasks, layers)."""
    n_layers = len(task_layers[0])
    bases = [None] * n_layers
    fill = np.zeros((len(task_layers), n_layers))
    for t, layers in enumerate(task_layers):
        for l, L in enumerate(layers):
            R = (L["RA"] + L["RB"]).double().numpy()
            C = R.shape[0]
            M = bases[l] if bases[l] is not None else np.zeros((C, 0))
            tot = np.trace(R)
            have = np.trace(M.T @ R @ M) if M.shape[1] else 0.0
            if have < eps * tot and M.shape[1] < C:
                P = np.eye(C) - M @ M.T
                Rp = P @ R @ P
                w, V = np.linalg.eigh(0.5 * (Rp + Rp.T))
                o = np.argsort(-w)
                w, V = np.clip(w[o], 0, None), V[:, o]
                need, add = eps * tot - have, 0
                acc_e = 0.0
                while acc_e < need - 1e-12 and add < C - M.shape[1]:
                    acc_e += w[add]
                    add += 1
                if add:
                    M = np.linalg.qr(np.concatenate([M, V[:, :add]], 1))[0][:, :M.shape[1] + add]
            bases[l] = M
            fill[t, l] = M.shape[1] / C
    return fill


def analyse(outs: list[Path]) -> None:
    files = sorted(f for out in outs for f in out.glob("dirs_s*.pt"))
    res: dict = {}
    fills: dict = {}
    accs = []
    for f in files:
        meta = json.loads(f.with_suffix(".json").read_text())
        accs.append(float(np.mean(meta["acc"])))
        D = torch.load(f, weights_only=False)
        for src in ("trained", "untrained"):
            for centred in (False, True):
                rows = [layer_measures(L, centred) for layers in D[src] for L in layers]
                res.setdefault((src, centred), []).append({k: float(np.mean([r[k] for r in rows])) for k in rows[0]})
            for e in EPS:
                fills.setdefault((src, e), []).append(gpm_fill(D[src], e))
    P = print
    P("# x8 design check: channels against directions\n")
    P(f"Seeds: {len(files)}; new-task accuracy {np.mean(accs):.3f} ± {np.std(accs):.3f}. Mean ± SD over seeds of the "
      "mean over tasks and layers. Held out: ordering fitted on one half of the images, activity measured on the "
      "other, both ways. 'Activity' is the layer output's second moment (uncentred) or covariance (centred).\n")
    keys = [("ch_top", "channels: top 6% share of held-out activity"),
            ("dir_top", "directions: top 6% share of held-out activity"),
            ("even", "even spread (reference)"),
            ("ch_90", "channels: share of dimensions for 90% of activity"),
            ("dir_90", "directions: share of dimensions for 90% of activity"),
            ("ch_97", "channels: share of dimensions for 97% of activity"),
            ("dir_97", "directions: share of dimensions for 97% of activity")]
    cols = [("trained", False), ("untrained", False), ("trained", True), ("untrained", True)]
    names = {("trained", False): "trained, uncentred", ("untrained", False): "untrained, uncentred",
             ("trained", True): "trained, centred", ("untrained", True): "untrained, centred"}
    P("| measure | " + " | ".join(names[c] for c in cols) + " |")
    P("|---|" + "---|" * len(cols))
    for k, label in keys:
        P(f"| {label} | " + " | ".join(
            f"{np.mean([r[k] for r in res[c]]):.3f} ± {np.std([r[k] for r in res[c]]):.3f}" for c in cols) + " |")
    P("\n## Directions − channels, top 6% share of held-out activity\n")
    for c in cols:
        d = [r["dir_top"] - r["ch_top"] for r in res[c]]
        P(f"- {names[c]}: {np.mean(d):+.3f} ± {np.std(d):.3f}")
    P("\n## GPM-style memory: share of each layer's space filled after task t (mean over layers and seeds)\n")
    n_t = len(next(iter(fills.values()))[0])
    show = [s for s in (1, 2, 4, 8, 16) if s <= n_t]
    P("| | " + " | ".join(f"after task {t}" for t in show) + " | layers ≥ 95% full by task 8 |")
    P("|---|" + "---|" * (len(show) + 1))
    for src in ("trained", "untrained"):
        for e in EPS:
            F_ = np.stack(fills[(src, e)])  # seeds, tasks, layers
            m = F_.mean(axis=(0, 2))
            full8 = float((F_[:, min(7, n_t - 1), :] >= 0.95).mean())
            P(f"| {src}, threshold {e:.2f} | " + " | ".join(f"{m[t - 1]:.2f}" for t in show) + f" | {full8:.2f} |")


def cli(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--data", default=None)
    r.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a_ = sub.add_parser("analyse")
    a_.add_argument("out", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        # as in x8_tasks: repeatable GPU arithmetic, so training matches the task-type check seed for seed
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        run(a.seed, Path(a.out), a.device, a.data)
    else:
        analyse([Path(o) for o in a.out])


if __name__ == "__main__":
    cli()
