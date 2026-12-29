"""x7: every result as tables (post-hoc, descriptive; not part of the pre-registered analysis).

Reads the raw run files of one x7 run folder (named runs, after unsealing) and computes, per run and then per arm
with a 95% percentile bootstrap CI over seeds (the same `boot` as x7_analyse):

* the standard continual-learning metrics: ACC (Lopez-Paz and Ranzato, 2017), BWT, forgetting F (Chaudhry et al.,
  2018) and learning accuracy LA (Riemer et al., 2019), all from the accuracy matrix after each task's whole step
  (training, then protection and recovery); forward transfer FWT is new-task accuracy right after training minus a
  network trained on the task alone (as in Continual World, Wolczyk et al., 2021); the protection step's own cost is
  accuracy right after training minus accuracy after protection and recovery;
* old-task accuracy over the stream, forward transfer by stream position, the recovery readouts (R1, R2, R3) and
  savings, the closing cost of partial protection, channels owned and run time;
* paired differences against sgd, against random selection at the same budget and family, and isolation against
  partial protection with the same selection rule.

Writes metrics_per_run.csv, metrics_summary.json, results_tables.md and the chart files (chart_*.csv) into the
run folder.

    python experiments/x7_metrics.py studies/x7-what-to-protect/runs/<run-id>
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from x7_analyse import boot  # noqa: E402

SELECTION = ("need", "need_path", "need_frag", "frag", "activation", "magnitude", "untrained_need", "random")
ISO = ("iso_need", "iso_activation", "iso_random")
NAMES = {"need": "use trace", "need_path": "connected paths of use trace", "need_frag": "use trace × fragility",
         "frag": "fragility", "activation": "activation (NISPA's ranking)", "magnitude": "weight magnitude",
         "untrained_need": "use trace in an untrained network", "random": "random",
         "iso_need": "isolation, by use trace", "iso_activation": "isolation, by activation",
         "iso_random": "isolation, random", "sgd": "plain SGD (no protection)",
         "sgd_sharedBN": "plain SGD, shared batch norm"}
GROUP_SIZES = None  # filled from the model on first use


def group_sizes() -> list[int]:
    global GROUP_SIZES
    if GROUP_SIZES is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from exccl import x5b as B
        from exccl.x7 import make_model
        m = make_model()
        GROUP_SIZES = [m.units[g[0]][0].d if isinstance(m.units[g[0]], tuple) else m.units[g[0]].d
                       for g in B.residual_groups(m)]
    return GROUP_SIZES


def label(r: dict) -> str:
    if r.get("shared_bn"):
        return "sgd_sharedBN"
    if r["arm"] == "sgd":
        return "sgd"
    return f"{r['arm']}/{r['budget']}"


def per_run(r: dict, scratch: list[float]) -> dict:
    A, J = r["acc"], r["just"]
    T = len(A) - 1
    old = range(T)
    ft = [J[i] - scratch[i] for i in range(1, T + 1)]
    # A[i][i]: task i after its whole step (training, then protection and recovery); J[i]: right after training,
    # before protection. The standard metrics use A[i][i]; the protection step's cost is J - A[i][i].
    m = {"ACC": np.mean(A[T]), "ACC_old": np.mean([A[T][i] for i in old]),
         "LA": np.mean([A[i][i] for i in range(T + 1)]), "LA_before_protection": np.mean(J),
         "protection_step_cost": np.mean([J[i] - A[i][i] for i in range(T + 1)]),
         "BWT": np.mean([A[T][i] - A[i][i] for i in old]),
         "F": np.mean([max(A[l][i] for l in range(i, T)) - A[T][i] for i in old]),
         "FWT": np.mean(ft), "FWT_share_positive": np.mean([x > 0 for x in ft]),
         "FWT_tasks2_6": np.mean(ft[0:5]), "FWT_tasks7_11": np.mean(ft[5:10]), "FWT_tasks12_16": np.mean(ft[10:15])}
    for p in (3, 7, 11, 15):
        m[f"oldR1_after{p + 1}"] = np.mean([A[p][i] for i in range(p)])
    for ro in r.get("readouts") or []:
        p = ro["pos"]
        for k in ("R1", "R2", "R3"):
            if ro.get(k):
                m[f"old{k}_after{p + 1}"] = np.mean(ro[k][:p])
        if ro.get("R2g_seen") and ro.get("R2g_never"):
            m[f"savingsR2_after{p + 1}"] = np.mean(ro["R2g_seen"][:p]) - np.mean(ro["R2g_never"])
            m[f"savingsR3_after{p + 1}"] = np.mean(ro["R3g_seen"][:p]) - np.mean(ro["R3g_never"])
    if r.get("after_close"):
        m["closing_cost_new"] = np.mean([J[p] - r["after_close"][p][p] for p in range(len(r["after_close"]))])
    if r.get("counts"):
        m["owned_share_end"] = sum(r["counts"][-1]) / sum(group_sizes())
    m["minutes"] = (r.get("seconds_total") or r.get("seconds") or 0) / 60
    return {k: float(v) for k, v in m.items()}


def load(run_dir: Path):
    scratch = {json.loads(Path(f).read_text())["seed"]: json.loads(Path(f).read_text())["acc"]
               for f in glob.glob(str(run_dir / "scratch_*.json"))}
    runs: dict[str, dict[int, dict]] = {}
    for f in sorted(glob.glob(str(run_dir / "run_*.json"))):
        r = json.loads(Path(f).read_text())
        runs.setdefault(label(r), {})[r["seed"]] = per_run(r, scratch[r["seed"]])
    return scratch, runs


def summarise(runs):
    out = {}
    for arm, by_seed in runs.items():
        keys = sorted({k for m in by_seed.values() for k in m})
        out[arm] = {k: boot([m.get(k) for m in by_seed.values()]) for k in keys}
    return out


def paired(runs, a: str, b: str, keys) -> dict:
    seeds = sorted(set(runs[a]) & set(runs[b]))
    return {k: boot([runs[a][s][k] - runs[b][s][k] for s in seeds if k in runs[a][s] and k in runs[b][s]])
            for k in keys}


def f3(d, signed=False) -> str:
    if not d or d["mean"] is None:
        return "—"
    fmt = "{:+.3f}" if signed else "{:.3f}"
    return f"{fmt.format(d['mean'])} [{fmt.format(d['ci95'][0])}, {fmt.format(d['ci95'][1])}]"


# Head-to-head: the use trace against every competitor. For F (forgetting) lower is better; for the rest higher.
H2H_METRICS = [("ACC", "ACC", 1), ("F", "forgetting", -1), ("LA", "LA", 1), ("FWT", "FWT", 1),
               ("oldR2_after16", "R2 (head refit)", 1), ("oldR3_after16", "R3 (relearn)", 1)]
CONDITIONS = [("partial", "tight"), ("partial", "even"), ("iso", "tight"), ("iso", "even")]
COND_NAMES = {("partial", "tight"): "freezing, tight (3%)", ("partial", "even"): "freezing, even (6%)",
              ("iso", "tight"): "isolation, tight (3%)", ("iso", "even"): "isolation, even (6%)"}


def verdict(d, better: int) -> str:
    """'win' / 'loss' if the CI of (use trace - competitor) excludes 0, else 'tie'; ``better`` = +1 or -1."""
    if not d or d["mean"] is None:
        return "—"
    lo, hi = d["ci95"]
    if lo * better > 0 and hi * better > 0:
        return "win"
    if lo * better < 0 and hi * better < 0:
        return "loss"
    return "tie"


def competitors(fam: str, budget: str, runs) -> list[tuple[str, str]]:
    """(label in runs, display name) of every competitor of the use trace in one condition, plain SGD included."""
    if fam == "partial":
        rivals = [(f"{a}/{budget}", NAMES[a]) for a in SELECTION if a != "need"]
        rivals += [(f"iso_need/{budget}", "isolation by use trace (same budget)")]
    else:
        rivals = [(f"{a}/{budget}", NAMES[a]) for a in ISO if a != "iso_need"]
        rivals += [(f"need/{budget}", "freezing by use trace (same budget)")]
    rivals.append(("sgd", NAMES["sgd"]))
    return [(r, n) for r, n in rivals if r in runs]


def head_to_head(runs) -> list[str]:
    L = []
    keys = [k for k, _, _ in H2H_METRICS]
    L.append("### Table 1. Scoreboard: the use trace against each competitor\n")
    L.append("Each cell compares the use trace with the competitor in that condition, on final accuracy over all tasks "
             "(ACC). **win**: the use trace is higher and the 95% CI of the paired difference excludes 0; **loss**: "
             "lower and excludes 0; **tie**: the CI includes 0. The number is the difference (use trace − "
             "competitor).\n")
    rows: dict[str, dict] = {}
    for fam, b in CONDITIONS:
        me = f"{'iso_need' if fam == 'iso' else 'need'}/{b}"
        for r, nm in competitors(fam, b, runs):
            base = nm.replace(" (same budget)", "")
            d = paired(runs, me, r, ["ACC"])["ACC"]
            rows.setdefault(base, {})[(fam, b)] = f"{verdict(d, 1)} ({d['mean']:+.3f})"
    L.append("| Competitor | " + " | ".join(COND_NAMES[c] for c in CONDITIONS) + " |")
    L.append("|---|" + "---|" * len(CONDITIONS))
    for nm, cells in rows.items():
        L.append(f"| {nm} | " + " | ".join(cells.get(c, "—") for c in CONDITIONS) + " |")
    L.append("\n### Table 2. The use trace against each competitor, on every metric\n")
    L.append("Paired difference, use trace − competitor, mean [95% CI over seeds], with the verdict as in Table 1. "
             "For forgetting, lower is better, so a negative difference is a win.\n")
    for fam, b in CONDITIONS:
        me = f"{'iso_need' if fam == 'iso' else 'need'}/{b}"
        L.append(f"**Use trace with {COND_NAMES[(fam, b)]}**\n")
        L.append("| Competitor | " + " | ".join(lbl for _, lbl, _ in H2H_METRICS) + " |")
        L.append("|---|" + "---|" * len(H2H_METRICS))
        for r, nm in competitors(fam, b, runs):
            d = paired(runs, me, r, keys)
            cells = []
            for k, _, better in H2H_METRICS:
                v = verdict(d.get(k), better)
                cells.append("—" if v == "—" else f"{f3(d[k], 1)} {v}")
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
        L.append("")
    return L


def tables(scratch, runs, S) -> str:
    L = []
    budgets = ("tight", "even")
    arms = ["sgd", "sgd_sharedBN"] + [f"{a}/{b}" for b in budgets for a in SELECTION + ISO]
    arms = [a for a in arms if a in runs]
    n = len(next(iter(runs.values())))
    sc = boot([float(np.mean(v)) for v in scratch.values()])

    def name(a):
        base, _, bud = a.partition("/")
        return NAMES[base] + (f", {bud}" if bud else "")

    L.append(f"Seeds: {n}. Validation split, 5-way accuracy within a task (chance 0.2). Mean [95% bootstrap CI over "
             f"seeds]. Reference: a network trained on each task alone scores {f3(sc)}.\n")
    L += head_to_head(runs)
    L.append("### Table 3. Standard continual-learning metrics\n")
    L.append("ACC: mean final accuracy over all 16 tasks. LA: accuracy on each task when its step ends (after any "
             "protection). BWT: final minus that. F: best minus final. FWT: new-task accuracy right after training "
             "minus a network trained on it alone. Protection step: accuracy lost by closing inputs or isolating, "
             "after the 2 recovery epochs.\n")
    L.append("| Arm | ACC | ACC, old tasks | LA | BWT | F | FWT | protection step |\n"
             "|---|---|---|---|---|---|---|---|")
    for a in arms:
        s = S[a]
        L.append(f"| {name(a)} | {f3(s['ACC'])} | {f3(s['ACC_old'])} | {f3(s['LA'])} | {f3(s['BWT'], 1)} | "
                 f"{f3(s['F'])} | {f3(s['FWT'], 1)} | {f3(s.get('protection_step_cost'))} |")
    L.append("\n### Table 4. Old-task accuracy over the stream (own head, R1)\n")
    L.append("| Arm | after task 4 | after task 8 | after task 12 | after task 16 |\n|---|---|---|---|---|")
    for a in arms:
        s = S[a]
        L.append(f"| {name(a)} | " + " | ".join(f3(s.get(f'oldR1_after{p}')) for p in (4, 8, 12, 16)) + " |")
    L.append("\n### Table 5. Forward transfer by position in the stream (new-task accuracy minus a network trained on "
             "that task alone)\n")
    L.append("| Arm | tasks 2–6 | tasks 7–11 | tasks 12–16 | share of tasks helped |\n|---|---|---|---|---|")
    for a in arms:
        s = S[a]
        L.append(f"| {name(a)} | {f3(s['FWT_tasks2_6'], 1)} | {f3(s['FWT_tasks7_11'], 1)} | "
                 f"{f3(s['FWT_tasks12_16'], 1)} | {f3(s['FWT_share_positive'])} |")
    L.append("\n### Table 6. Recovery readouts at the end of the stream (old tasks)\n")
    L.append("R1: own head as is. R2: head refitted in closed form on 10 images per class. R3: a copy relearned for 30 "
             "steps on 5 images per class. Savings: seen minus never-seen tasks under one generic protocol (not run "
             "for isolation).\n")
    L.append("| Arm | R1 | R2 | R3 | savings, R2 | savings, R3 |\n|---|---|---|---|---|---|")
    for a in arms:
        s = S[a]
        L.append(f"| {name(a)} | {f3(s.get('oldR1_after16'))} | {f3(s.get('oldR2_after16'))} | "
                 f"{f3(s.get('oldR3_after16'))} | {f3(s.get('savingsR2_after16'), 1)} | "
                 f"{f3(s.get('savingsR3_after16'), 1)} |")
    L.append("\n### Table 7. Cost of the protection step, channels owned and run time\n")
    L.append("Closing cost (partial protection only): new-task accuracy lost the moment inputs from free channels into "
             "its protected channels are set to 0, before recovery. Protection step: what is still lost after the 2 "
             "recovery epochs (partial: closing; isolation: reading only its own and earlier tasks' channels).\n")
    L.append("| Arm | closing cost, before recovery | protection step, after recovery | share of channels owned at "
             "the end | minutes per run |\n|---|---|---|---|---|")
    for a in arms:
        s = S[a]
        L.append(f"| {name(a)} | {f3(s.get('closing_cost_new'))} | {f3(s.get('protection_step_cost'))} | "
                 f"{f3(s.get('owned_share_end'))} | {S[a]['minutes']['mean']:.1f} |")
    keys = ["ACC", "ACC_old", "LA", "BWT", "F", "FWT"]
    L.append("\n### Table 8. Paired differences against plain SGD\n")
    L.append("| Arm − SGD | ACC | LA | BWT | F | FWT |\n|---|---|---|---|---|---|")
    for a in arms[1:]:
        d = paired(runs, a, "sgd", keys)
        L.append(f"| {name(a)} | {f3(d['ACC'], 1)} | {f3(d['LA'], 1)} | {f3(d['BWT'], 1)} | {f3(d['F'], 1)} | "
                 f"{f3(d['FWT'], 1)} |")
    L.append("\n### Table 9. Paired differences against random selection (same budget and family)\n")
    L.append("| Arm − random | ACC | LA | F | FWT |\n|---|---|---|---|---|")
    for b in budgets:
        for a in SELECTION[:-1] + ISO[:-1]:
            ref = f"{'iso_random' if a.startswith('iso') else 'random'}/{b}"
            if f"{a}/{b}" in runs and ref in runs:
                d = paired(runs, f"{a}/{b}", ref, keys)
                L.append(f"| {name(a + '/' + b)} | {f3(d['ACC'], 1)} | {f3(d['LA'], 1)} | {f3(d['F'], 1)} | "
                         f"{f3(d['FWT'], 1)} |")
    L.append("\n### Table 10. Isolation against partial protection, same selection rule and budget\n")
    L.append("| Rule, budget | ACC | LA | F | FWT |\n|---|---|---|---|---|")
    for b in budgets:
        for a in ("need", "activation", "random"):
            d = paired(runs, f"iso_{a}/{b}", f"{a}/{b}", keys)
            L.append(f"| {NAMES[a]}, {b} | {f3(d['ACC'], 1)} | {f3(d['LA'], 1)} | {f3(d['F'], 1)} | "
                     f"{f3(d['FWT'], 1)} |")
    return "\n".join(L) + "\n"


# Chart data for the study page (the website draws one dot per row). Display names are written into the files.
RULE_NAMES = {"need": "use trace", "need_path": "connected paths", "need_frag": "use trace × fragility",
              "frag": "fragility", "activation": "activation", "magnitude": "weight magnitude",
              "untrained_need": "untrained use trace", "random": "random"}
FOCUS = [("sgd", "plain SGD"), ("need/even", "freezing by use trace, 6%"), ("iso_need/even", "isolation by use trace, 6%")]


def write_chart_csvs(run_dir: Path, runs) -> None:
    rows = []
    for b in ("tight", "even"):
        for rule in SELECTION:
            for fam, arm in (("freezing", rule), ("isolation", f"iso_{rule}")):
                for s, m in sorted(runs.get(f"{arm}/{b}", {}).items()):
                    rows.append({"rule": RULE_NAMES[rule], "protection": fam, "budget": b, "seed": s,
                                 "ACC": round(m["ACC"], 4), "F": round(m["F"], 4), "LA": round(m["LA"], 4),
                                 "FWT": round(m["FWT"], 4), "FWT_late": round(m["FWT_tasks12_16"], 4)})
    _csv(run_dir / "chart_rules.csv", rows)
    stream, ftpos, readouts = [], [], []
    for arm, nm in FOCUS:
        for s, m in sorted(runs[arm].items()):
            for p in (4, 8, 12, 16):
                stream.append({"arm": nm, "seed": s, "after": f"after task {p}", "old_acc": round(m[f"oldR1_after{p}"], 4)})
            for k, lbl in (("FWT_tasks2_6", "tasks 2–6"), ("FWT_tasks7_11", "tasks 7–11"), ("FWT_tasks12_16", "tasks 12–16")):
                ftpos.append({"arm": nm, "seed": s, "position": lbl, "FWT": round(m[k], 4)})
            for k, lbl in (("oldR1_after16", "R1: own head"), ("oldR2_after16", "R2: head refit"),
                           ("oldR3_after16", "R3: 30-step relearn")):
                readouts.append({"arm": nm, "seed": s, "readout": lbl, "old_acc": round(m[k], 4)})
    _csv(run_dir / "chart_stream.csv", stream)
    _csv(run_dir / "chart_ft_position.csv", ftpos)
    _csv(run_dir / "chart_readouts.csv", readouts)


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    run_dir = Path((argv or sys.argv[1:])[0])
    scratch, runs = load(run_dir)
    S = summarise(runs)
    rows = [{"arm": a, "seed": s, **m} for a, by in sorted(runs.items()) for s, m in sorted(by.items())]
    cols = sorted({k for r in rows for k in r} - {"arm", "seed"})
    with (run_dir / "metrics_per_run.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["arm", "seed"] + cols)
        w.writeheader()
        w.writerows(rows)
    (run_dir / "metrics_summary.json").write_text(json.dumps(S, indent=1))
    (run_dir / "results_tables.md").write_text(tables(scratch, runs, S))
    write_chart_csvs(run_dir, runs)
    print(f"wrote metrics_per_run.csv, metrics_summary.json, results_tables.md in {run_dir}")


if __name__ == "__main__":
    main()
