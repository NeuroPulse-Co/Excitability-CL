"""Stage 0 summaries for x7-what-to-protect (study.yaml, design.stage0).

    python studies/x7-what-to-protect/design/x7_stage0.py calib  DIR   # blind calibration rule -> epochs, lr
    python studies/x7-what-to-protect/design/x7_stage0.py pilot  DIR   # sgd vs random (even budget)

calib reads only scratch accuracies (calib_s*.json); no arm is measured. pilot reads run_sgd_none_* and
run_random_even_* for the calibration seeds and prints old-task R1 at the end of the stream.
"""
from __future__ import annotations

import json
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


if __name__ == "__main__":
    {"calib": calib, "pilot": pilot}[sys.argv[1]](Path(sys.argv[2]))
