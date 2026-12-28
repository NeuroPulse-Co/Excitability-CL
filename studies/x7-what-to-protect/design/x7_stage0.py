"""Stage 0 summaries for x7-what-to-protect (study.yaml, design.stage0).

    python studies/x7-what-to-protect/design/x7_stage0.py calib  DIR   # blind calibration rule -> epochs, lr
    python studies/x7-what-to-protect/design/x7_stage0.py pilot  DIR   # sgd vs random (even budget)

calib reads only scratch accuracies (calib_s*.json); no arm is measured. pilot reads run_sgd_none_* and
run_random_even_* for the calibration seeds and prints old-task R1 at the end of the stream.
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

ROOM = (0.55, 0.85)
TARGET = 0.55


def calib(d: Path) -> None:
    runs = [json.loads(f.read_text()) for f in sorted(d.glob("calib_s*.json"))]
    seeds = [r["seed"] for r in runs]
    table = {}
    for r in runs:
        for g in r["grid"]:
            table.setdefault((g["epochs"], g["lr"]), []).append(g["mean"])
    print(f"seeds {seeds}")
    for (e, lr), v in sorted(table.items()):
        print(f"  E{e:<3} lr {lr:<5g} mean scratch acc {st.mean(v):.3f}  per seed {[round(x, 3) for x in v]}")
    for e in sorted({k[0] for k in table}):
        cand = {lr: st.mean(v) for (ee, lr), v in table.items() if ee == e and len(v) == len(runs)}
        if cand and max(cand.values()) >= TARGET:
            lr = max(cand, key=cand.get)
            m = cand[lr]
            ok = ROOM[0] <= m <= ROOM[1]
            print(f"RULE -> epochs {e}, lr {lr:g} (mean {m:.3f}); room {ROOM}: {'PASS' if ok else 'FAIL'}")
            (d / "calib_choice.json").write_text(json.dumps({"epochs": e, "lr": lr, "mean": m, "room": ok,
                                                             "seeds": seeds}))
            return
    print("RULE -> no configuration reaches the target; stage 0 fails on calibration")


def old_r1(r: dict) -> float:
    final = r["acc"][-1]
    return st.mean(final[:-1])


def drop(r: dict) -> float:
    final = r["acc"][-1]
    return st.mean(r["just"][s] - final[s] for s in range(len(final) - 1))


def pilot(d: Path) -> None:
    sgd = {json.loads(f.read_text())["seed"]: json.loads(f.read_text()) for f in d.glob("run_sgd_none_e*.json")}
    rnd = {json.loads(f.read_text())["seed"]: json.loads(f.read_text()) for f in d.glob("run_random_even_e*.json")}
    seeds = sorted(set(sgd) & set(rnd))
    if not seeds:
        print("no paired runs")
        return
    diffs = []
    for s in seeds:
        a, b = old_r1(sgd[s]), old_r1(rnd[s])
        diffs.append(b - a)
        print(f"seed {s}: sgd old-task R1 {a:.3f} (drop {drop(sgd[s]):.3f}), random-even {b:.3f}, diff {b - a:+.3f}"
              f"  [{sgd[s]['seconds']:.0f}s / {rnd[s]['seconds']:.0f}s]")
    sd = st.stdev([old_r1(sgd[s]) for s in seeds]) if len(seeds) > 1 else float("nan")
    md = st.mean(diffs)
    print(f"mean diff {md:+.3f}; sgd seed-to-seed SD {sd:.3f}; sgd mean drop {st.mean(drop(sgd[s]) for s in seeds):.3f}")
    print(f"check 'something to protect' (drop >= 0.10): {'PASS' if st.mean(drop(sgd[s]) for s in seeds) >= 0.10 else 'FAIL'}")
    print(f"check 'protection moves the metric' (|diff| > SD): {'PASS' if abs(md) > sd else 'FAIL'}")


def _load(dirs, pattern):
    out = {}
    for d in dirs:
        for f in d.glob(pattern):
            r = json.loads(f.read_text())
            out[r["seed"]] = r
    return out


def controls(dirs: list[Path]) -> None:
    """Stage 0 part 2: the GPU controls, A2 measurability, timing and precision, over all given run folders."""
    import torch

    sgd = _load(dirs, "run_sgd_none_e*_s9*.json")
    sgd = {s: r for s, r in sgd.items() if not r.get("part_a") and not r.get("shared_bn")}
    pa = {s: r for s, r in _load(dirs, "run_sgd_none_partA_e*.json").items()}
    tw = _load(dirs, "run_sgd_none_sharedbn_e*.json")
    sc = _load(dirs, "scratch_e*.json")
    need = _load(dirs, "run_need_tight_e*.json")
    iso = _load(dirs, "run_iso_need_tight_e*.json")
    rnd = _load(dirs, "run_random_even_e*.json")
    res = {}

    def check(name, ok, detail):
        res[name] = ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    seeds = sorted(pa)
    check("scratch identity", all(sc[s]["sha_task1"] == pa[s]["sha_task1"] and sc[s]["acc"][0] == pa[s]["just"][0]
                                  for s in seeds if s in sc), f"seeds {[s for s in seeds if s in sc]}")
    both = [s for s in seeds if s in sgd]
    check("measurements leave training untouched",
          bool(both) and all(sgd[s]["weights_sha"] == pa[s]["weights_sha"] for s in both),
          f"sgd with Part A against plain sgd, seeds {both}")
    err = max(pa[s]["checks"].get("leak_split_error", 0.0) for s in seeds)
    check("leak split adds up", err <= 1e-4, f"worst relative error {err:.2e}")
    drift = max(r["checks"]["max_logit_drift"] for r in iso.values()) if iso else float("nan")
    check("full isolation does not forget", drift <= 1e-4, f"max logit drift {drift:.2e}")
    counts = [r["counts"] for r in need.values()]
    check("equal budget (same counts on every seed)", len(counts) > 0 and all(c == counts[0] for c in counts),
          f"final owned per group {counts[0][-1] if counts else None}")
    check("frozen stays frozen", bool(need) and bool(iso),
          "asserted inside every run (Protector.check / check_frozen); runs finished")
    # A2 measurability
    print("A2 (damage of leaving one channel free), task 1 after the next task, per stage:")
    ok_a2 = True
    for stage in (1, 2, 3, 4):
        seed_means, chan_sd = [], []
        for s in seeds:
            arr = torch.load(next(d for d in dirs if (d / f"run_sgd_none_partA_e{pa[s]['epochs']}_lr{pa[s]['lr']:g}_s{s}.pt").exists())
                             / f"run_sgd_none_partA_e{pa[s]['epochs']}_lr{pa[s]['lr']:g}_s{s}.pt", weights_only=False)
            st_of = [1] + [k // 2 + 1 for k in range(8) for _ in (0, 1)]
            picks, vals = arr["a2"][0]["picks"], arr["a2"][0]["after"][1]
            v = [x for (i, _), x in zip(picks, vals) if st_of[i] == stage]
            seed_means.append(st.mean(v))
            chan_sd.append(st.stdev(v))
        sd_seed, sd_chan = st.stdev(seed_means), st.mean(chan_sd)
        ok_a2 = ok_a2 and sd_seed < sd_chan
        print(f"  stage {stage}: mean {st.mean(seed_means):+.4f} nats; seed-to-seed SD {sd_seed:.4f}; "
              f"SD across channels {sd_chan:.4f}")
    check("A2 measurable", ok_a2, "seed-to-seed SD below the spread across channels in every stage")
    # timing
    secs = {"scratch": [r["seconds_total"] for r in sc.values()], "sgd_partA": [r["seconds"] for r in pa.values()],
            "twin": [r["seconds"] for r in tw.values()], "arm": [r["seconds"] for r in need.values()],
            "iso": [r["seconds"] for r in iso.values()]}
    m = {k: st.mean(v) for k, v in secs.items() if v}
    per_seed = m["scratch"] + m["sgd_partA"] + m["twin"] + 17 * m["arm"] + 6 * m["iso"]
    hours = per_seed * 15 / 3 / 3600
    print("seconds per run (3 in parallel): " + ", ".join(f"{k} {v:.0f}" for k, v in m.items()))
    check("timing", hours <= 30, f"projected {hours:.1f} h for 15 seeds (5 exploration + 10 confirmation), "
          f"3 runs in parallel; per seed {per_seed / 3600:.2f} run-hours")
    # precision, from the pilot's paired differences
    ps = sorted(set(sgd) & set(rnd))
    if len(ps) > 1:
        d = [old_r1(rnd[s]) - old_r1(sgd[s]) for s in ps]
        sd = st.stdev(d)
        n = math.ceil((1.96 * sd / 0.01) ** 2)
        print(f"precision: paired SD of (random - sgd) old-task R1 = {sd:.4f}; seeds for a CI half-width of 1 point: "
              f"{n} -> confirmation seeds {min(20, max(10, n))}")
    print("ALL PASS" if all(res.values()) else "SOME CHECKS FAIL")


if __name__ == "__main__":
    if sys.argv[1] == "controls":
        controls([Path(p) for p in sys.argv[2:]])
    else:
        {"calib": calib, "pilot": pilot}[sys.argv[1]](Path(sys.argv[2]))
