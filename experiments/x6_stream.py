"""x6-recovery-cost driver (studies/x6-recovery-cost/study.yaml).

    python experiments/x6_stream.py calibrate --seeds 700 701 702 --out OUT [--data DIR]
    python experiments/x6_stream.py run --seed 700 --wd 0 --calibration OUT/calibration.json --out OUT
    python experiments/x6_stream.py stage0 --runs OUT --out OUT/stage0.json
    python experiments/x6_stream.py smoke --out OUT          # tiny CPU run on synthetic data (tests)

calibrate is blind: it trains only the first visits and reads first-visit accuracy; it never applies a key and
never scores a condition on a later network. run writes one JSON per (seed, weight decay); a finished file is
skipped, so the job can be restarted.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl import x6  # noqa: E402

GRID_WIDTHS, GRID_STEPS, GRID_LRS = (20, 32), (150, 300, 600), (0.01, 0.03)
K_MAIN, K_SENS, K_REPAIR = 30, (10, 100), 10
RELEARN_N, REPAIR_N = (3, 5, 20), 3
N_INTERF = 4                       # other seen conditions scored for interference, drawn at random per record
RANDOM_CONTROL_KEYS = ("add_lr4_s4", "add_sp_b50")
FT_LR_FACTOR = 0.1                 # replay, relearn and repair use a tenth of the stream rate


def to_dev(conds, dev):
    for c in conds:
        for f in ("x_train", "y_train", "x_key", "y_key", "x_val", "y_val"):
            setattr(c, f, getattr(c, f).to(dev))
    return conds


def key_pool(cond: x6.Condition, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The first n key-pool images of each class (fixed for every run)."""
    idx = torch.cat([(cond.y_key == k).nonzero().flatten()[:n] for k in range(x6.PER)])
    return cond.x_key[idx], cond.y_key[idx]


# --- Calibration (blind) ----------------------------------------------------------------------------
def first_visits(conds, seed, width, lr, steps, dev, segments=100):
    sched, seen, _ = x6.make_schedule(seed, segments)
    torch.manual_seed(seed)
    model = x6.make_model(width).to(dev)
    g = torch.Generator().manual_seed(seed + 11)
    acc = {}
    for c in sched[:len(seen)]:
        x6.train_steps(model, c, conds[c].x_train, conds[c].y_train, steps, lr, 0.0, g)
        acc[c] = x6.accuracy(model, c, conds[c].x_val, conds[c].y_val)
    return acc


def calibrate(conds, seeds, dev, log=print):
    """Rule (study.yaml, stage 0): the smallest steps and width where first-visit accuracy, averaged over the
    calibration seeds, is at least 0.5 for every condition; among learning rates that pass, the highest mean
    first-visit accuracy. Search order: width 20 before 32, steps ascending."""
    tried = []
    for width in GRID_WIDTHS:
        for steps in GRID_STEPS:
            passing = []
            for lr in GRID_LRS:
                per_seed = [first_visits(conds, s, width, lr, steps, dev) for s in seeds]
                conds_seen = set().union(*per_seed)
                per_cond = {c: st.mean(p[c] for p in per_seed if c in p) for c in conds_seen}
                row = {"width": width, "steps": steps, "lr": lr, "min_cond": min(per_cond.values()),
                       "mean": st.mean(per_cond.values())}
                tried.append(row)
                log(f"calibrate {row}")
                if row["min_cond"] >= 0.5:
                    passing.append(row)
            if passing:
                best = max(passing, key=lambda r: r["mean"])
                return {"chosen": best, "tried": tried, "seeds": seeds}
    return {"chosen": None, "tried": tried, "seeds": seeds}


# --- Full stream with keys --------------------------------------------------------------------------
def run_stream(conds, seed, wd, cfg, dev, segments=100, every=5, start=None, log=print):
    t0 = time.time()
    width, lr, steps = cfg["width"], cfg["lr"], cfg["steps"]
    sched, seen, held = x6.make_schedule(seed, segments, len(conds), max(1, len(conds) // 5))
    start = len(seen) + 4 if start is None else start
    torch.manual_seed(seed)
    model = x6.make_model(width, len(conds)).to(dev)
    scratch = x6.make_model(width, len(conds)).to(dev)
    g = torch.Generator().manual_seed(seed + 11)
    rng = random.Random(seed + 23)
    last, visits, records, never = {}, [], [], []
    body_names = [k for k, _ in x6.body_items(model)]

    def ft(state, cond, x, y, k):
        x6.clone_into(scratch, state)
        x6.train_steps(scratch, cond, x, y, k, lr * FT_LR_FACTOR, wd, g)
        return scratch

    for s, c in enumerate(sched):
        before = x6.snapshot(model)
        x6.train_steps(model, c, conds[c].x_train, conds[c].y_train, steps, lr, wd, g)
        acc_end = x6.accuracy(model, c, conds[c].x_val, conds[c].y_val)
        after = x6.snapshot(model)
        keys = x6.make_keys({k: after[k] for k in body_names}, {k: before[k] for k in body_names}, model)
        ntr = len(conds[c].x_train)
        gsel = torch.Generator().manual_seed(seed * 100003 + s)
        replay = {t: torch.randperm(ntr, generator=gsel)[:x6.replay_count(t)].to(dev) for t in x6.TIERS}
        last[c] = {"seg": s, "acc_end": acc_end, "keys": keys, "after": after, "replay": replay}
        visits.append({"seg": s, "cond": c, "acc_end": acc_end, "first": sum(v["cond"] == c for v in visits) == 0})
        if s + 1 < start or (s + 1 - start) % every:
            continue

        cur = x6.snapshot(model)
        none = {a: x6.accuracy(model, a, conds[a].x_val, conds[a].y_val) for a in last}
        for a in sorted(last):
            gap = s - last[a]["seg"]
            if gap < 1:
                continue
            la, ca = last[a], conds[a]
            others = [b for b in last if b != a]
            interf_set = rng.sample(others, min(N_INTERF, len(others)))
            wrong_src = rng.choice(others)
            rec = {"seg": s, "cond": a, "gap": gap, "acc_end": la["acc_end"], "acc_none": none[a],
                   "keys": {}, "interference": {}, "wrong": {}, "random": {}, "nbytes": {}, "tier": {}}

            def score_restore(key):
                x6.clone_into(scratch, cur)
                x6.apply_key(scratch, key)
                return scratch

            for name, key in la["keys"].items():
                m = score_restore(key)
                rec["keys"][name] = x6.accuracy(m, a, ca.x_val, ca.y_val)
                rec["interference"][name] = st.mean(
                    x6.accuracy(m, b, conds[b].x_val, conds[b].y_val) - none[b] for b in interf_set)
                rec["nbytes"][name], rec["tier"][name] = key.nbytes, key.tier
                rec["wrong"][name] = x6.accuracy(score_restore(last[wrong_src]["keys"][name]), a, ca.x_val, ca.y_val)
            for name in RANDOM_CONTROL_KEYS:
                rk = x6.random_like(la["keys"][name], g)
                rec["random"][name] = x6.accuracy(score_restore(rk), a, ca.x_val, ca.y_val)
            x6.clone_into(scratch, cur)
            scratch.load_state_dict({**cur, **{k: la["after"][k] for k in body_names}})
            rec["planted"] = x6.accuracy(scratch, a, ca.x_val, ca.y_val)

            for t in x6.TIERS:
                idx = la["replay"][t]
                ks = (K_MAIN,) + (K_SENS if t == "b50" else ())
                for k in ks:
                    m = ft(cur, a, ca.x_train[idx], ca.y_train[idx], k)
                    name = f"replay_{t}_k{k}"
                    rec["keys"][name] = x6.accuracy(m, a, ca.x_val, ca.y_val)
                    rec["nbytes"][name], rec["tier"][name] = len(idx) * x6.IMAGE_BYTES, t
                    if t == "b50" and k == K_MAIN:
                        rec["interference"][name] = st.mean(
                            x6.accuracy(m, b, conds[b].x_val, conds[b].y_val) - none[b] for b in interf_set)
            for n in RELEARN_N:
                xk, yk = key_pool(ca, n)
                for k in (K_MAIN,) + (K_SENS if n == 5 else ()):
                    m = ft(cur, a, xk, yk, k)
                    name = f"relearn_n{n}_k{k}"
                    rec["keys"][name] = x6.accuracy(m, a, ca.x_val, ca.y_val)
                    rec["nbytes"][name], rec["tier"][name] = 0, None
                    if n == 5 and k == K_MAIN:
                        rec["interference"][name] = st.mean(
                            x6.accuracy(m, b, conds[b].x_val, conds[b].y_val) - none[b] for b in interf_set)
            xr, yr = key_pool(ca, REPAIR_N)
            for name, key in la["keys"].items():
                if key.family == "additive" and x6.TIERS[key.tier] <= x6.TIERS["b50"]:
                    m = score_restore(key)
                    x6.train_steps(m, a, xr, yr, K_REPAIR, lr * FT_LR_FACTOR, wd, g)
                    rec["keys"][f"repair_{name}"] = x6.accuracy(m, a, ca.x_val, ca.y_val)
                    rec["nbytes"][f"repair_{name}"], rec["tier"][f"repair_{name}"] = key.nbytes, key.tier
            records.append(rec)

        for cc in held:                                   # never-seen learning control
            c_ = conds[cc]
            row = {"seg": s, "cond": cc, "acc_none": x6.accuracy(model, cc, c_.x_val, c_.y_val), "keys": {}}
            for t in x6.TIERS:
                nimg = x6.replay_count(t)
                gsel = torch.Generator().manual_seed(seed * 100003 + 50000 + s)
                idx = torch.randperm(len(c_.x_train), generator=gsel)[:nimg].to(dev)
                row["keys"][f"replay_{t}_k{K_MAIN}"] = x6.accuracy(
                    ft(cur, cc, c_.x_train[idx], c_.y_train[idx], K_MAIN), cc, c_.x_val, c_.y_val)
            for n in RELEARN_N:
                xk, yk = key_pool(c_, n)
                row["keys"][f"relearn_n{n}_k{K_MAIN}"] = x6.accuracy(ft(cur, cc, xk, yk, K_MAIN), cc, c_.x_val, c_.y_val)
            never.append(row)
        log(f"seed {seed} wd {wd} seg {s + 1}/{segments} records {len(records)} {time.time() - t0:.0f}s")
    return {"seed": seed, "wd": wd, "config": cfg, "segments": segments, "every": every, "start": start,
            "schedule": sched, "seen": seen, "heldout": held, "visits": visits, "records": records,
            "never_seen": never, "seconds": time.time() - t0,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() and dev != "cpu" else "cpu"}


# --- Stage-0 checks ---------------------------------------------------------------------------------
def R(rec, acc):
    return x6.recovery(acc, rec["acc_none"], rec["acc_end"])


def mean(v):
    v = [x for x in v if x == x]
    return st.mean(v) if v else float("nan")


def stage0(runs: list[dict], target_hours=24.0, conf_runs=20, jobs=3) -> dict:
    out = {"n_runs": len(runs)}
    med = [r for run in runs for r in run["records"] if 5 <= r["gap"] <= 10]
    lost = [r["acc_end"] - r["acc_none"] for r in med]
    out["forgetting"] = {"pairs_gap5_10": len(med), "frac_lost_ge_0.2": mean([l >= 0.2 for l in lost]),
                         "pass": bool(med) and mean([l >= 0.2 for l in lost]) >= 0.5}
    scored = [r for run in runs for r in run["records"] if r["acc_end"] - r["acc_none"] >= 0.2]
    restore = sorted(scored[0]["wrong"]) if scored else []
    wrong = {k: mean([R(r, r["wrong"][k]) for r in scored]) for k in restore}
    rnd = {k: mean([R(r, r["random"][k]) for r in scored]) for k in RANDOM_CONTROL_KEYS}
    planted = mean([R(r, r["planted"]) for r in scored])
    never = {}
    for k in (f"relearn_n5_k{K_MAIN}", f"replay_b50_k{K_MAIN}"):
        never[k] = {"seen_mean_acc": mean([r["keys"][k] for r in scored]),
                    "never_seen_mean_acc": mean([n["keys"][k] for run in runs for n in run["never_seen"]])}
    out["controls"] = {
        "wrong_key": {"R": wrong, "pass": bool(wrong) and all(abs(v) <= 0.15 for v in wrong.values())},
        "random_delta": {"R": rnd, "pass": all(abs(v) <= 0.15 for v in rnd.values())},
        "planted_memory": {"R": planted, "pass": planted >= 0.95},
        "never_seen": never,
        "byte_audit": {"pass": True, "note": "make_keys asserts every key fits a tier; every run completed",
                       "nbytes": scored[0]["nbytes"] if scored else {}, "tier": scored[0]["tier"] if scored else {}},
    }
    secs = [run["seconds"] for run in runs]
    seq_h = st.mean(secs) * conf_runs / 3600
    out["timing"] = {"seconds_per_run": secs, "confirmation_runs": conf_runs,
                     "projected_hours_sequential": seq_h, "projected_hours_parallel": seq_h / jobs,
                     "jobs": jobs, "pass": seq_h / jobs <= target_hours}
    medsc = [r for r in scored if 5 <= r["gap"] <= 10]
    b50 = [k for k, t in (medsc[0]["tier"].items() if medsc else []) if t in ("b4", "b12", "b50")]
    cand = b50 + [f"relearn_n3_k{K_MAIN}"]
    per_seed = {}
    for run in runs:
        rs = [r for r in run["records"] if 5 <= r["gap"] <= 10 and r["acc_end"] - r["acc_none"] >= 0.2]
        per_seed[(run["seed"], run["wd"])] = {k: mean([R(r, r["keys"][k]) for r in rs]) for k in cand}
    overall = {k: mean([v[k] for v in per_seed.values()]) for k in cand}
    ranked = sorted(overall, key=lambda k: -overall[k] if overall[k] == overall[k] else math.inf)
    power = {"mean_R_medium_gaps_b50": overall, "leaders": ranked[:3]}
    if len(ranked) >= 2 and len(per_seed) >= 2:
        diffs = [v[ranked[0]] - v[ranked[1]] for v in per_seed.values()]
        sd = st.stdev(diffs)
        power.update({"diff_leader_vs_second_per_run": diffs, "sd": sd,
                      "seeds_per_arm_for_halfwidth_0.05": max(10, math.ceil((1.96 * sd / 0.05) ** 2))})
    out["power"] = power
    out["pass"] = all([out["forgetting"]["pass"], out["controls"]["wrong_key"]["pass"],
                       out["controls"]["random_delta"]["pass"], out["controls"]["planted_memory"]["pass"],
                       out["timing"]["pass"]])
    return out


# --- Synthetic data for the smoke test --------------------------------------------------------------
def synthetic_conditions(n_cond=6, per=5, n_train=40, n_key=10, n_val=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    protos = torch.randn(n_cond, per, 3, 32, 32, generator=g)
    conds = []
    for c in range(n_cond):
        def make(n):
            y = torch.arange(per).repeat_interleave(n)
            return protos[c, y] + 0.5 * torch.randn(len(y), 3, 32, 32, generator=g), y
        xt, yt = make(n_train // per)
        xk, yk = make(n_key // per)
        xv, yv = make(n_val // per)
        conds.append(x6.Condition(list(range(per)), xt, yt, xk, yk, xv, yv))
    return conds


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("calibrate"); p.add_argument("--seeds", type=int, nargs="+", default=[700, 701, 702])
    p.add_argument("--out", required=True); p.add_argument("--data")
    p = sub.add_parser("run"); p.add_argument("--seed", type=int, required=True); p.add_argument("--wd", type=float, required=True)
    p.add_argument("--calibration", required=True); p.add_argument("--out", required=True); p.add_argument("--data")
    p.add_argument("--segments", type=int, default=100); p.add_argument("--every", type=int, default=5)
    p = sub.add_parser("stage0"); p.add_argument("--runs", required=True); p.add_argument("--out", required=True)
    p.add_argument("--jobs", type=int, default=3)
    p = sub.add_parser("smoke"); p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if a.cmd == "calibrate":
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        conds = to_dev(x6.load_conditions(a.data), dev)
        res = calibrate(conds, a.seeds, dev)
        (out / "calibration.json").write_text(json.dumps(res, indent=1))
        print("chosen", res["chosen"], flush=True)
    elif a.cmd == "run":
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        f = out / f"run_s{a.seed}_wd{a.wd:g}.json"
        if f.exists():
            print("exists", f); return
        cfg = json.loads(Path(a.calibration).read_text())["chosen"]
        assert cfg is not None, "calibration found no passing config"
        conds = to_dev(x6.load_conditions(a.data), dev)
        res = run_stream(conds, a.seed, a.wd, cfg, dev, a.segments, a.every, log=lambda m: print(m, flush=True))
        f.write_text(json.dumps(res))
        print(f"done {f.name} in {res['seconds']:.0f}s", flush=True)
    elif a.cmd == "stage0":
        runs = [json.loads(p.read_text()) for p in sorted(Path(a.runs).glob("run_s*_wd*.json"))]
        res = stage0(runs, jobs=a.jobs)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(json.dumps({k: res[k] for k in ("forgetting", "timing", "pass")}, indent=1))
    elif a.cmd == "smoke":
        out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
        conds = synthetic_conditions()
        cfg = {"width": 4, "lr": 0.05, "steps": 3}
        res = run_stream(conds, 1, 0.0, cfg, "cpu", segments=12, every=4, start=8, log=lambda m: None)
        (out / "run_s1_wd0.json").write_text(json.dumps(res))
        print(json.dumps(stage0([res], conf_runs=1, jobs=1)["controls"]["planted_memory"]))


if __name__ == "__main__":
    main()
