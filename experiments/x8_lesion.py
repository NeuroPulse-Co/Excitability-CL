"""x8: does the use trace, measured along directions (use trace v2), find what a task relies on? (x8 LOG 2027-01-01)

Lesion test. Training exactly as the task-type check's image network on Split CIFAR (x8_tasks: x7's network, width
20, per-task batch norm, 16 tasks, 5 epochs, batch 64, no augmentation, no protection), with repeatable GPU arithmetic.

Each task is trained twice on identical batches from the same starting state:
  pass 1: per unit layer, over every step and every image position, the activity summary R_x = sum h h^T, the
          dependence summary R_g = sum g g^T and their cross summary S = sum (h g^T + g h^T)/2 (h the layer's output,
          g = dL/dh); and a sample of N_SEARCH (h, g) pairs per layer, spread evenly over all steps.
  between: the search. Directions with the highest exact use, mean |v'h| |v'g|, on that sample: for each next
          direction, in the space orthogonal to those found, gradient ascent from six starts (the top two
          eigenvectors of R_x, of R_g and of S by size, restricted to that space), keep the best; a full ordered
          basis of C directions. Candidates = that basis plus the C single channels. (Searching the product of the
          two halves' totals was tried first and rejected in testing: it favours mixtures of a strong-activity and
          a strong-dependence direction whose activity and dependence do not occur together.)
  pass 2: the same training again; per step, for every candidate v, mean over batch and positions of |v'h| |v'g|
          (the exact use along v), and the product of the two means, mean |v'h| x mean |v'g| (the halves averaged
          separately, as v1 does), each summed over steps, odd and even steps kept apart; the channel use trace v1
          (fraction on x mean |g|); a fresh sample of (h, g) pairs for the nudge check.
          Pass 2 must reproduce pass 1's final weights exactly (checked, reported).
After each task, per unit layer and lesion size k = max(1, round(f C)), f in 3%, 6%, 12%, six direction sets:
  v2          candidates ranked by exact use, kept in order unless they point mostly along those already kept
              (squared remainder after removing the kept span < 0.5), orthonormalised
  v2_separate the same candidates ranked by the halves averaged separately (no 'at the same time' part)
  v1          single channels ranked by the channel use trace (x1/x7 rule)
  activity    top eigenvectors of R_x (activity half alone; GPM's choice)
  dependence  top eigenvectors of R_g (dependence half alone; loss-sensitivity choice)
  random      seeded random orthonormal directions
Lesion = remove the layer's output along the set, on the task's validation images, eval mode, its own head and batch-
norm row. Mean ablation (primary): the component along the set is replaced by its mean over the task's training
images (eval mode); zero ablation (secondary): set to 0. One layer at a time, and all layers at once. Reported: drop
in accuracy and rise in loss from the unlesioned network.
Nudge check: on pass 2's fresh sample, gradient ascent on the exact use from the 3 best candidates; relative gain of
the best found over the best candidate on that sample (is the candidate list missing better directions?).

    python experiments/x8_lesion.py run --seed 930 --data CIFAR_ROOT --out OUT
    python experiments/x8_lesion.py analyse OUT [OUT2 ...]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import x8_tasks as XT  # noqa: E402

FRACS = (0.03, 0.06, 0.12)
ARMS = ("v2", "v2_separate", "v1", "activity", "dependence", "random")
ABLATIONS = ("mean", "zero")
KEEP = 0.5          # a candidate is kept only if >= half of it (squared) lies outside the span already kept
N_NUDGE = 8192      # (h, g) pairs per layer and task for the nudge check (pass 2)
N_SEARCH = 65536    # (h, g) pairs per layer and task for the search (pass 1)
SEARCH_STEPS, SEARCH_LR = 300, 0.01
NUDGE_STEPS, NUDGE_LR, NUDGE_STARTS = 300, 0.01, 3


def flat(t: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) or (B, C) -> (C, n): one column per image position."""
    return t.transpose(0, 1).reshape(t.shape[1], -1)


# --- the search -------------------------------------------------------------------------------------------
def _eigs(M: torch.Tensor, n: int, by_abs: bool = False) -> torch.Tensor:
    w, U = torch.linalg.eigh(0.5 * (M + M.T))
    o = torch.argsort(w.abs() if by_abs else w, descending=True)
    return U[:, o[:n]]


def search_basis(X: torch.Tensor, G: torch.Tensor, Rx: torch.Tensor, Rg: torch.Tensor, S: torch.Tensor
                 ) -> tuple[np.ndarray, list[float], float]:
    """Ordered orthonormal basis; each next direction maximises the exact use mean|Xv||Gv| on the sample, in the
    space orthogonal to the directions already found. X, G: (n, C) float32; Rx, Rg, S: (C, C) float64."""
    C = X.shape[1]
    dev = X.device
    V = torch.zeros(C, 0, dtype=torch.float64, device=dev)
    vals, last_change = [], []
    for _ in range(C):
        P = torch.eye(C, dtype=torch.float64, device=dev) - V @ V.T
        st = torch.cat([_eigs(P @ Rx @ P, 2), _eigs(P @ Rg @ P, 2), _eigs(P @ S @ P, 2, by_abs=True)], 1)
        st = P @ st
        keep = st.norm(dim=0) > 1e-9
        st = st[:, keep] / st[:, keep].norm(dim=0)
        if st.shape[1] == 0:
            break
        Pf = P.float()
        W = st.float().clone().requires_grad_(True)
        opt = torch.optim.Adam([W], lr=SEARCH_LR)
        hist = []
        for s in range(SEARCH_STEPS):
            U = Pf @ W
            U = U / U.norm(dim=0)
            f = ((X @ U).abs() * (G @ U).abs()).mean(0)
            opt.zero_grad()
            (-f.sum()).backward()
            opt.step()
            if s >= SEARCH_STEPS - 50:
                hist.append(float(f.detach().max()))
        with torch.no_grad():
            U = Pf @ W
            U = U / U.norm(dim=0)
            f = ((X @ U).abs() * (G @ U).abs()).mean(0)
            j = int(torch.argmax(f))
            v = U[:, j].double()
            v = v - V @ (V.T @ v)
            v = v / v.norm()
        V = torch.cat([V, v[:, None]], 1)
        vals.append(float(f[j]))
        last_change.append(abs(hist[-1] - hist[0]) / max(abs(hist[-1]), 1e-30))
    if V.shape[1] < C:  # nothing left: complete the basis
        Q, _ = torch.linalg.qr(torch.cat([V, torch.eye(C, dtype=torch.float64, device=dev)], 1))
        V = torch.cat([V, Q[:, V.shape[1]:C]], 1)
        vals += [0.0] * (C - len(vals))
    return V.cpu().numpy(), vals, float(np.max(last_change)) if last_change else 0.0


def greedy_pick(cands: np.ndarray, order, k: int) -> tuple[np.ndarray, list[int]]:
    C = cands.shape[0]
    Q = np.zeros((C, 0))
    src = []
    for i in order:
        v = cands[:, i] / np.linalg.norm(cands[:, i])
        r = v - Q @ (Q.T @ v)
        if r @ r >= KEEP:
            Q = np.concatenate([Q, (r / np.linalg.norm(r))[:, None]], 1)
            src.append(int(i))
        if Q.shape[1] == k:
            break
    return Q, src


def top_eig(R: np.ndarray, k: int) -> np.ndarray:
    w, U = np.linalg.eigh(0.5 * (R + R.T))
    return U[:, np.argsort(-w)[:k]]


def overlap(A: np.ndarray, B_: np.ndarray) -> float:
    """Mean squared cosine between two k-dim subspaces (1 = same, k/C = unrelated on average)."""
    return float(np.linalg.norm(A.T @ B_) ** 2 / A.shape[1])


# --- recording --------------------------------------------------------------------------------------------
class Rec:
    def __init__(self, model, mode: str, dev, gen, pools=None, steps: int = 1):
        self.units = XT.units(model)
        self.mode, self.dev = mode, dev
        self.st = []
        for i, u in enumerate(self.units):
            C = u.d
            s = {"n": 0, "C": C}
            if mode == "summ":
                s.update(Rx=torch.zeros(C, C, dtype=torch.float64, device=dev),
                         Rg=torch.zeros(C, C, dtype=torch.float64, device=dev),
                         S=torch.zeros(C, C, dtype=torch.float64, device=dev),
                         xs=[], gs=[], m=max(1, math.ceil(N_SEARCH / steps)))
            else:
                P = torch.tensor(pools[i], dtype=torch.float64, device=dev)  # C x m
                s.update(P=P, use=[torch.zeros(P.shape[1], dtype=torch.float64, device=dev) for _ in range(2)],
                         sep=[torch.zeros(P.shape[1], dtype=torch.float64, device=dev) for _ in range(2)],
                         v1=[torch.zeros(C, dtype=torch.float64, device=dev) for _ in range(2)],
                         xs=[], gs=[], m=max(1, math.ceil(N_NUDGE / steps)))
            self.st.append(s)
            u._grab = (lambda g, u=u, s=s: self._grab(u, s, g))
            u.record = True
        self.gen = gen

    def _grab(self, u, s, g):
        X, G = flat(u._h).double(), flat(g.detach()).double()
        u._h = None
        if self.mode == "summ":
            s["Rx"] += X @ X.T
            s["Rg"] += G @ G.T
            XG = X @ G.T
            s["S"] += 0.5 * (XG + XG.T)
        else:
            h = s["n"] % 2
            A, Bm = s["P"].T @ X, s["P"].T @ G
            s["use"][h] += (A.abs() * Bm.abs()).mean(1)
            s["sep"][h] += A.abs().mean(1) * Bm.abs().mean(1)
            s["v1"][h] += (X > 0).double().mean(1) * G.abs().mean(1)
        idx = torch.randint(0, X.shape[1], (s["m"],), generator=self.gen).to(X.device)
        s["xs"].append(X[:, idx].T.float())
        s["gs"].append(G[:, idx].T.float())
        s["n"] += 1

    def close(self):
        for u in self.units:
            u.record = False
            u._h = None


# --- training ----------------------------------------------------------------------------------------------
def train_pass(model, xtr, ytr, orders, dev) -> None:
    opt = torch.optim.SGD(model.parameters(), lr=XT.LR, momentum=XT.MOM)
    model.train()
    n = len(xtr)
    for order in orders:
        for i in range(n // XT.BATCH):
            idx = order[i * XT.BATCH:(i + 1) * XT.BATCH]
            loss = F.cross_entropy(model(XT.to_input(xtr[idx], "cnn", "cifar")), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


# --- lesions -----------------------------------------------------------------------------------------------
def _lesion_hook(V: torch.Tensor, mu: torch.Tensor | None):
    def hook(mod, inp, h):
        c = h - mu.view(1, -1, *([1] * (h.dim() - 2))) if mu is not None else h
        comp = torch.einsum("bc...,ck->bk...", c, V)
        return h - torch.einsum("bk...,ck->bc...", comp, V)
    return hook


@torch.no_grad()
def evaluate(model, x, y, lesions=()) -> tuple[float, float]:
    """lesions: list of (unit, V (C x k), mu or None)."""
    hs = [u.register_forward_hook(_lesion_hook(V, mu)) for u, V, mu in lesions]
    try:
        out = torch.cat([model(XT.to_input(x[i:i + 500], "cnn", "cifar")) for i in range(0, len(x), 500)])
    finally:
        for h in hs:
            h.remove()
    return float((out.argmax(1) == y).float().mean()), float(F.cross_entropy(out, y))


@torch.no_grad()
def unit_means(model, x) -> list[torch.Tensor]:
    units = XT.units(model)
    sums = [None] * len(units)
    cnt = [0] * len(units)

    def mk(i):
        def hook(mod, inp, h):
            v = flat(h).double()
            sums[i] = v.sum(1) if sums[i] is None else sums[i] + v.sum(1)
            cnt[i] += v.shape[1]
        return hook
    hs = [u.register_forward_hook(mk(i)) for i, u in enumerate(units)]
    for i in range(0, len(x), 500):
        model(XT.to_input(x[i:i + 500], "cnn", "cifar"))
    for h in hs:
        h.remove()
    return [(s / c).float() for s, c in zip(sums, cnt)]


def nudge(xs: torch.Tensor, gs: torch.Tensor, pool: torch.Tensor, order) -> dict:
    """Best exact use on the sample: among the candidates, and after gradient ascent from the 3 best candidates."""
    f_all = ((xs @ pool).abs() * (gs @ pool).abs()).mean(0)
    best_pool = float(f_all.max())
    best = best_pool
    for i in list(order)[:NUDGE_STARTS]:
        v = pool[:, i].clone().requires_grad_(True)
        opt = torch.optim.Adam([v], lr=NUDGE_LR)
        for _ in range(NUDGE_STEPS):
            u = v / v.norm()
            f = ((xs @ u).abs() * (gs @ u).abs()).mean()
            opt.zero_grad()
            (-f).backward()
            opt.step()
        with torch.no_grad():
            u = v / v.norm()
            best = max(best, float(((xs @ u).abs() * (gs @ u).abs()).mean()))
    return {"best_pool": best_pool, "best_nudged": best, "gain": (best - best_pool) / best_pool if best_pool > 0 else 0.0}


# --- run ---------------------------------------------------------------------------------------------------
def run(seed: int, out: Path, dev: str, data=None, n_tasks: int | None = None) -> None:
    name = f"lesion_s{seed}"
    if (out / f"{name}.json").exists():
        print(f"exists: {name}")
        return
    T = [tuple(a.to(dev) for a in tk) for tk in XT.cifar_tasks(seed, data)]
    T = T[:n_tasks] if n_tasks else T
    torch.manual_seed(seed)
    model = XT.make_net("cnn", "cifar").to(dev)
    g = torch.Generator().manual_seed(seed * 7 + 1)
    t0 = time.time()
    res = {"seed": seed, "acc": [], "replay_max_diff": [], "tasks": []}
    for p, (xtr, ytr, xva, yva) in enumerate(T):
        n = len(xtr)
        orders = [torch.randperm(n, generator=g).to(dev) for _ in range(XT.EPOCHS)]
        XT.set_task(model, "cnn", p)
        state0 = copy.deepcopy(model.state_dict())
        # pass 1: the two halves as matrices
        steps = XT.EPOCHS * (n // XT.BATCH)
        rec = Rec(model, "summ", dev, torch.Generator().manual_seed(seed * 1_000 + p), steps=steps)
        train_pass(model, xtr, ytr, orders, dev)
        rec.close()
        state1 = copy.deepcopy(model.state_dict())
        Rx = [s["Rx"].cpu().numpy() for s in rec.st]
        Rg = [s["Rg"].cpu().numpy() for s in rec.st]
        t_s = time.time()
        search = [search_basis(torch.cat(s["xs"]), torch.cat(s["gs"]), s["Rx"], s["Rg"], s["S"]) for s in rec.st]
        t_search = time.time() - t_s
        del rec
        pools = [np.concatenate([V, np.eye(V.shape[0])], 1) for V, _, _ in search]
        # pass 2: identical training, exact use for every candidate
        model.load_state_dict(state0)
        gn = torch.Generator().manual_seed(seed * 1_000 + p + 500)
        rec2 = Rec(model, "score", dev, gn, pools=pools, steps=steps)
        train_pass(model, xtr, ytr, orders, dev)
        rec2.close()
        diff = max(float((model.state_dict()[k].double() - state1[k].double()).abs().max())
                   for k in state1 if state1[k].is_floating_point())
        res["replay_max_diff"].append(diff)
        model.eval()
        base_acc, base_loss = evaluate(model, xva, yva)
        res["acc"].append(base_acc)
        mus = unit_means(model, xtr)
        units = XT.units(model)
        task = {"base_acc": base_acc, "base_loss": base_loss, "search_seconds": t_search, "layers": []}
        sets = []  # per layer: {arm: {frac: V}}
        for li, (s, (Vb, svals, change)) in enumerate(zip(rec2.st, search)):
            C = s["C"]
            use = (s["use"][0] + s["use"][1]).cpu().numpy()
            use_h = [s["use"][0].cpu().numpy(), s["use"][1].cpu().numpy()]
            v1 = (s["v1"][0] + s["v1"][1]).cpu().numpy()
            sep = (s["sep"][0] + s["sep"][1]).cpu().numpy()
            order = np.argsort(-use)
            rg = torch.Generator().manual_seed(seed * 100_000 + p * 100 + li)
            L = {"C": C, "search_last_change": change, "v2_source_channel": {}, "overlap": {},
                 "v2_split_agreement": {}}
            arm_sets = {}
            for f in FRACS:
                k = max(1, int(round(f * C)))
                Q, src = greedy_pick(pools[li], order, k)
                # split-half agreement of v2: picks from odd-step use against even-step use
                Qa, _ = greedy_pick(pools[li], np.argsort(-use_h[0]), k)
                Qb, _ = greedy_pick(pools[li], np.argsort(-use_h[1]), k)
                R = torch.randn(C, k, generator=rg, dtype=torch.float64).numpy()
                Qs, _ = greedy_pick(pools[li], np.argsort(-sep), k)
                sets_f = {"v2": Q, "v2_separate": Qs, "v1": np.eye(C)[:, np.argsort(-v1)[:k]],
                          "activity": top_eig(Rx[li], k), "dependence": top_eig(Rg[li], k),
                          "random": np.linalg.qr(R)[0]}
                arm_sets[f] = sets_f
                L["v2_source_channel"][str(f)] = float(np.mean([i >= C for i in src]))
                L["v2_split_agreement"][str(f)] = overlap(Qa, Qb)
                L["overlap"][str(f)] = {a: overlap(Q, sets_f[a]) for a in ARMS if a != "v2"}
            sp = torch.tensor(pools[li], dtype=torch.float32, device=dev)
            L["nudge"] = nudge(torch.cat(s["xs"]), torch.cat(s["gs"]), sp, order)
            sets.append(arm_sets)
            task["layers"].append(L)
        # lesions: one layer at a time, and all layers at once
        les = {}
        for abl in ABLATIONS:
            for a in ARMS:
                for f in FRACS:
                    single = []
                    for li, u in enumerate(units):
                        V = torch.tensor(sets[li][f][a], dtype=torch.float32, device=dev)
                        mu = mus[li].to(dev) if abl == "mean" else None
                        single.append(evaluate(model, xva, yva, [(u, V, mu)]))
                    allv = evaluate(model, xva, yva, [
                        (u, torch.tensor(sets[li][f][a], dtype=torch.float32, device=dev),
                         mus[li].to(dev) if abl == "mean" else None) for li, u in enumerate(units)])
                    les[f"{abl}|{a}|{f}"] = {"single": single, "all": allv}
        task["lesions"] = les
        res["tasks"].append(task)
        print(f"lesion s{seed} task {p + 1}/{len(T)} acc {base_acc:.3f} replay diff {diff:.1e} "
              f"search {t_search:.0f}s ({time.time() - t0:.0f}s)", flush=True)
    res["seconds"] = time.time() - t0
    res["device"] = dev
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res))
    print(f"wrote {name} ({time.time() - t0:.0f}s)")


# --- analysis ----------------------------------------------------------------------------------------------
NAMES = {"v2": "use trace v2 (directions, exact use)", "v2_separate": "same candidates, halves averaged separately",
         "v1": "use trace v1 (channels)", "activity": "activity half only (GPM's choice)",
         "dependence": "dependence half only (loss sensitivity)", "random": "random directions"}


def analyse(outs: list[Path]) -> None:
    files = sorted(f for o in outs for f in o.glob("lesion_s*.json"))
    R = [json.loads(f.read_text()) for f in files]
    P = print
    P("# x8 lesion test: does use trace v2 find what a task relies on?\n")
    P(f"Seeds: {[r['seed'] for r in R]}. Per seed: mean over tasks and layers (single-layer lesions) or over tasks "
      "(all layers at once); then mean ± SD over seeds. Drop = unlesioned minus lesioned accuracy on the task's "
      "validation images; loss rise = lesioned minus unlesioned loss.\n")
    P("## Controls\n")
    for r in R:
        P(f"- seed {r['seed']}: mean new-task accuracy {np.mean(r['acc']):.4f}; largest replay difference "
          f"{max(r['replay_max_diff']):.1e}; {r['seconds'] / 60:.1f} min")

    def per_seed(r, abl, arm, f, scope, what):
        vals = []
        for t in r["tasks"]:
            L = t["lesions"][f"{abl}|{arm}|{f}"]
            base = t["base_acc"] if what == 0 else t["base_loss"]
            if scope == "single":
                xs = [(base - v[0]) if what == 0 else (v[1] - base) for v in L["single"]]
                vals.append(np.mean(xs))
            else:
                v = L["all"]
                vals.append((base - v[0]) if what == 0 else (v[1] - base))
        return float(np.mean(vals))

    for abl in ABLATIONS:
        for scope in ("single", "all"):
            for what, wname in ((0, "accuracy drop"), (1, "loss rise")):
                P(f"\n## {wname}, {abl} ablation, {'one layer at a time' if scope == 'single' else 'all layers at once'}\n")
                P("| direction set | " + " | ".join(f"{int(f * 100)}%" for f in FRACS) + " |")
                P("|---|" + "---|" * len(FRACS))
                for a in ARMS:
                    cells = []
                    for f in FRACS:
                        v = [per_seed(r, abl, a, f, scope, what) for r in R]
                        cells.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}")
                    P(f"| {NAMES[a]} | " + " | ".join(cells) + " |")
                if what == 0:
                    P("\nPaired: v2 minus each (mean over seeds; seeds with v2 ahead / all)\n")
                    P("| v2 minus | " + " | ".join(f"{int(f * 100)}%" for f in FRACS) + " |")
                    P("|---|" + "---|" * len(FRACS))
                    for a in ARMS[1:]:
                        cells = []
                        for f in FRACS:
                            d = [per_seed(r, abl, "v2", f, scope, 0) - per_seed(r, abl, a, f, scope, 0) for r in R]
                            cells.append(f"{np.mean(d):+.3f} ({sum(x > 0 for x in d)}/{len(d)})")
                        P(f"| {NAMES[a]} | " + " | ".join(cells) + " |")
    P("\n## What v2 picks (mean over seeds, tasks, layers)\n")
    P("| | " + " | ".join(f"{int(f * 100)}%" for f in FRACS) + " |")
    P("|---|" + "---|" * len(FRACS))

    def layer_mean(fn):
        return [float(np.mean([np.mean([fn(L) for t in r["tasks"] for L in t["layers"]]) for r in R]))]

    P("| share of v2 picks that are single channels | " + " | ".join(
        f"{layer_mean(lambda L, f=f: L['v2_source_channel'][str(f)])[0]:.2f}" for f in FRACS) + " |")
    P("| v2 picks, odd-step against even-step use (overlap, 1 = same) | " + " | ".join(
        f"{layer_mean(lambda L, f=f: L['v2_split_agreement'][str(f)])[0]:.2f}" for f in FRACS) + " |")
    for a in ARMS[1:]:
        P(f"| overlap of v2 with {NAMES[a]} | " + " | ".join(
            f"{layer_mean(lambda L, f=f, a=a: L['overlap'][str(f)][a])[0]:.2f}" for f in FRACS) + " |")
    gains = [L["nudge"]["gain"] for r in R for t in r["tasks"] for L in t["layers"]]
    chg = [L["search_last_change"] for r in R for t in r["tasks"] for L in t["layers"]]
    P(f"\nNudge check: gain of gradient ascent over the best candidate, median {np.median(gains):.3f}, "
      f"90th percentile {np.percentile(gains, 90):.3f}, max {np.max(gains):.3f}.")
    P(f"Search: largest relative change of the best value over the last 50 ascent steps, median "
      f"{np.median(chg):.1e}, max {np.max(chg):.1e} (small = settled).")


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
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        run(a.seed, Path(a.out), a.device, a.data)
    else:
        analyse([Path(o) for o in a.out])


if __name__ == "__main__":
    cli()
