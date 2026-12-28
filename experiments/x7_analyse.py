"""x7-what-to-protect analysis: seal, analyse blind, unseal (study.yaml, "Turning patterns into findings").

    # 1. seal: copy the runs into a blind folder with every arm except sgd replaced by a letter; the key goes to a
    #    separate file kept away from the analysis; its SHA-256 is printed for LOG.md
    python experiments/x7_analyse.py seal --runs RUNDIR [RUNDIR ...] --blind BLIND --key KEYFILE
    # 2. analyse: reads only BLIND (and the Part A arrays); never the key
    python experiments/x7_analyse.py analyse --blind BLIND [--arrays PTDIR] --out summary.json
    # 3. unseal, only after the predictions are logged with a commit hash
    python experiments/x7_analyse.py unseal --key KEYFILE --summary summary.json

Letters: partial-protection arms A-H, full-isolation arms P-R (the family is visible: full isolation cannot forget).
Removed from blind runs: arm names and run times (probes make some arms slower). Budgets stay visible.
Every summary is the mean over seeds with a 95% percentile bootstrap CI over seeds (10,000 resamples).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import secrets
import statistics as st
import sys
from pathlib import Path

import numpy as np

PARTIAL = ("need", "need_frag", "frag", "need_path", "activation", "magnitude", "random", "untrained_need")
ISO = ("iso_need", "iso_activation", "iso_random")
LETTERS_PARTIAL, LETTERS_ISO = "ABCDEFGH", "PQR"
HIDE = ("arm", "seconds", "seconds_total", "probe_steps")
N_BOOT = 10_000
KEY_NAME_HINT = "key"          # the analysis refuses any path containing a key file


# --- seal / unseal --------------------------------------------------------------------------------
def seal(run_dirs: list[Path], blind: Path, key: Path, reuse_key: bool = False) -> str:
    """Seal runs. With reuse_key, the letters already in `key` are reused (confirmation seeds keep the
    exploration letters, so letter-coded predictions are scored on the same arms); the key is not rewritten."""
    if blind.resolve() in key.resolve().parents:
        raise SystemExit("the key must not be inside the blind folder")
    blind.mkdir(parents=True, exist_ok=True)
    if reuse_key:
        mapping = json.loads(key.read_text())["mapping"]
    else:
        rng = random.Random(secrets.randbits(64))
        lp, li = list(LETTERS_PARTIAL), list(LETTERS_ISO)
        rng.shuffle(lp)
        rng.shuffle(li)
        mapping = {**dict(zip(PARTIAL, lp)), **dict(zip(ISO, li))}
    n = 0
    for d in run_dirs:
        for f in sorted(d.glob("*.json")):
            r = json.loads(f.read_text())
            if f.name.startswith("scratch_"):
                (blind / f.name).write_text(json.dumps(r))
            elif r.get("arm") == "sgd":
                kind = "partA" if r.get("part_a") else ("twin" if r.get("shared_bn") else "plain")
                (blind / f"sgd_{kind}_s{r['seed']}.json").write_text(json.dumps(r))
            elif r.get("arm") in mapping:
                fam = "iso" if r["arm"] in ISO else "partial"
                letter = mapping[r["arm"]]
                b = {k: v for k, v in r.items() if k not in HIDE}
                b.update({"letter": letter, "family": fam})
                (blind / f"blind_{fam}_{letter}_{r['budget']}_s{r['seed']}.json").write_text(json.dumps(b))
            else:
                continue
            n += 1
    text = json.dumps({"mapping": mapping}, sort_keys=True)
    if not reuse_key:
        key.write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    print(f"sealed {n} files into {blind}; key written to {key}; key sha256 {sha}")
    return sha


def unseal(key: Path, summary: Path) -> None:
    mapping = json.loads(key.read_text())["mapping"]
    print(f"key sha256 {hashlib.sha256(key.read_text().encode()).hexdigest()}")
    inv = {v: k for k, v in mapping.items()}
    s = json.loads(summary.read_text())
    for fam_budget, rows in s.get("partB", {}).items():
        print(f"== {fam_budget}")
        for letter, row in rows.items():
            print(f"  {letter} = {inv.get(letter, letter):16s} {row}")


# --- statistics -------------------------------------------------------------------------------------
def boot(values: list[float], seed: int = 0) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(1)
    return {"mean": round(float(v.mean()), 4), "ci95": [round(float(np.percentile(means, 2.5)), 4),
                                                        round(float(np.percentile(means, 97.5)), 4)], "n": len(v)}


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    return float(spearmanr(a[ok], b[ok]).statistic)


def partial_spearman(x, y, z) -> float:
    """Spearman of x and y controlling for z (Pearson of ranks after regressing out z's ranks)."""
    from scipy.stats import rankdata
    x, y, z = (rankdata(np.asarray(v, float)) for v in (x, y, z))
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


# --- per-run metrics ----------------------------------------------------------------------------------
def run_metrics(r: dict, scratch: list[float] | None) -> dict:
    final, n = r["acc"][-1], len(r["acc"][-1])
    old = list(range(n - 1))
    last = r["readouts"][-1] if r.get("readouts") else {}
    m = {"old_R1": st.mean(final[s] for s in old),
         "old_drop": st.mean(r["just"][s] - final[s] for s in old),
         "new_acc": st.mean(r["just"])}
    for k in ("R2", "R3"):
        if last.get(k):
            m[f"old_{k}"] = st.mean(last[k][s] for s in old)
    if last.get("R3g_seen") and last.get("R3g_never"):
        m["savings_R2g"] = st.mean(last["R2g_seen"][:n - 1]) - st.mean(last["R2g_never"])
        m["savings_R3g"] = st.mean(last["R3g_seen"][:n - 1]) - st.mean(last["R3g_never"])
    if r.get("after_close"):
        m["closing_cost"] = st.mean(r["just"][p] - r["after_close"][p][p] for p in range(len(r["after_close"])))
    if scratch:
        m["forward_transfer"] = st.mean(r["just"][p] - scratch[p] for p in range(1, n))
    m["old_R1_by_checkpoint"] = [st.mean(r["acc"][p][s] for s in range(p)) for p in (3, 7, 11, 15) if p < len(r["acc"])]
    return m


METRICS = ("old_R1", "old_R2", "old_R3", "old_drop", "new_acc", "forward_transfer", "closing_cost",
           "savings_R2g", "savings_R3g")


# --- analysis -------------------------------------------------------------------------------------------
def analyse(blind: Path, arrays: Path | None = None) -> dict:
    if any(KEY_NAME_HINT in p.name.lower() for p in blind.iterdir()):
        raise SystemExit("a key file is inside the blind folder; refusing to analyse")
    scratch = {json.loads(f.read_text())["seed"]: json.loads(f.read_text())["acc"] for f in blind.glob("scratch_*.json")}
    sgd = {}
    for f in blind.glob("sgd_*_s*.json"):
        r = json.loads(f.read_text())
        kind = f.name.split("_")[1]
        sgd.setdefault(kind, {})[r["seed"]] = r
    ref = sgd.get("partA") or sgd.get("plain") or {}
    out: dict = {"seeds": sorted(ref), "sgd": {}, "twin": {}, "partB": {}, "pairs": {}, "partA": {}}
    sgd_m = {s: run_metrics(r, scratch.get(s)) for s, r in ref.items()}
    for k in METRICS:
        out["sgd"][k] = boot([m.get(k) for m in sgd_m.values()])
    if "twin" in sgd:
        tw = sgd["twin"]
        out["twin"]["old_R1"] = boot([run_metrics(r, None)["old_R1"] for r in tw.values()])
        out["twin"]["minus_per_task_bn"] = boot([run_metrics(tw[s], None)["old_R1"] - sgd_m[s]["old_R1"]
                                                 for s in tw if s in sgd_m])
    # Part B, blind
    runs: dict = {}
    for f in blind.glob("blind_*.json"):
        r = json.loads(f.read_text())
        runs.setdefault((r["family"], r["budget"]), {}).setdefault(r["letter"], {})[r["seed"]] = r
    for (fam, budget), letters in sorted(runs.items()):
        key = f"{fam}/{budget}"
        out["partB"][key] = {}
        mets = {L: {s: run_metrics(r, scratch.get(s)) for s, r in by_seed.items()} for L, by_seed in letters.items()}
        for L in sorted(mets):
            row = {}
            for k in METRICS:
                row[k] = boot([m.get(k) for m in mets[L].values()])
                row[f"{k}_minus_sgd"] = boot([mets[L][s].get(k) - sgd_m[s][k] for s in mets[L]
                                              if s in sgd_m and mets[L][s].get(k) is not None and k in sgd_m[s]])
            out["partB"][key][L] = row
        out["pairs"][key] = {}
        Ls = sorted(mets)
        for i, a in enumerate(Ls):
            for b in Ls[i + 1:]:
                common = sorted(set(mets[a]) & set(mets[b]))
                out["pairs"][key][f"{a}-{b}"] = {k: boot([mets[a][s][k] - mets[b][s][k] for s in common
                                                          if mets[a][s].get(k) is not None and mets[b][s].get(k) is not None])
                                                 for k in ("old_R1", "old_R2", "old_R3", "forward_transfer")}
    if arrays is not None and "partA" in sgd:
        out["partA"] = part_a(sgd["partA"], arrays, scratch)
    return out


def _flat(per_unit):
    return np.concatenate([np.asarray(t, float) for t in per_unit])


def _norm_layers(per_unit):
    return [np.asarray(t, float) / (np.asarray(t, float).mean() + 1e-12) for t in per_unit]


def part_a(runs: dict, arrays: Path, scratch: dict) -> dict:
    import torch
    stages = [1] + [k // 2 + 1 for k in range(8) for _ in (0, 1)]
    per: dict = {}
    for s, r in sorted(runs.items()):
        f = arrays / f"run_sgd_none_partA_e{r['epochs']}_lr{r['lr']:g}_s{s}.pt"
        if not f.exists():
            continue
        A = torch.load(f, weights_only=False)
        d: dict = {}
        need = [[t.numpy() for t in task] for task in A["need"]]
        nneed = [_norm_layers(t) for t in need]
        # A2: damage after the next task against need, fragility, need x fragility, untrained need
        a2 = {"need": [], "frag": [], "need_frag": [], "untrained_need": [], "frag_given_need": []}
        for q, rec in A["a2"].items():
            dmg = np.asarray(rec["after"][q + 1])
            picks = rec["picks"]
            nv = np.array([nneed[q][i][j] for i, j in picks])
            fr = A["frag"][q]
            fv = np.array([float(fr[i][j]) for i, j in picks]) if fr is not None else None
            un = _norm_layers([t.numpy() for t in A["a5"][q]["untrained_need"]])
            uv = np.array([un[i][j] for i, j in picks])
            a2["need"].append(spearman(nv, dmg))
            a2["untrained_need"].append(spearman(uv, dmg))
            if fv is not None:
                a2["frag"].append(spearman(fv, dmg))
                a2["need_frag"].append(spearman(nv * fv, dmg))
                a2["frag_given_need"].append(partial_spearman(fv, dmg, nv))
        d["a2"] = {k: float(np.nanmean(v)) if v else None for k, v in a2.items()}
        # A3: probe fragility against the drift actually seen after the next task
        a3 = [spearman(_flat([t.numpy() for t in A["frag"][p]]), _flat([t.numpy() for t in A["drift_next"][p]]))
              for p in range(len(A["drift_next"])) if A["frag"][p] is not None]
        d["a3_probe_vs_actual_drift"] = float(np.nanmean(a3))
        # A4: share of the change that comes through inputs, per stage, after the next task
        share = {st_: [] for st_ in (1, 2, 3, 4)}
        for q, by_p in A["a4"].items():
            for rec in by_p.get(q + 1, []):
                own, inp = np.asarray(rec["own"]), np.asarray(rec["input"])
                tot = own + inp
                if rec["stage"] and tot.sum() > 0:
                    share[rec["stage"]].append(float(np.mean(inp[tot > 0] / tot[tot > 0])))
        d["a4_input_share"] = {k: float(np.mean(v)) if v else None for k, v in share.items()}
        # A5: connectedness (observed minus random), trained and untrained, per stage
        a5 = {}
        for kind in ("trained", "untrained"):
            by = {st_: [] for st_ in (1, 2, 3, 4)}
            for q, rec in A["a5"].items():
                for row in rec[kind]:
                    by[row["stage"]].append(row["obs"] - row["random"])
            a5[kind] = {k: float(np.mean(v)) if v else None for k, v in by.items()}
        d["a5_conn_minus_random"] = a5
        # A6: reuse of earlier tasks' top-10% needed channels by each later task, against its forward transfer
        n_t = len(need)
        flat_need = [_flat(t) for t in nneed]
        tops = [set(np.argsort(-v)[:max(1, int(0.1 * len(v)))].tolist()) for v in flat_need]
        reuse, overlap, ft = [], [], []
        for t2 in range(1, n_t):
            v = flat_need[t2]
            reuse.append(np.mean([v[list(tops[t1])].sum() / v.sum() for t1 in range(t2)]))
            overlap.append(np.mean([len(tops[t1] & tops[t2]) / len(tops[t1] | tops[t2]) for t1 in range(t2)]))
            ft.append(r["just"][t2] - scratch[s][t2] if s in scratch else np.nan)
        d["a6_reuse_vs_ft"] = spearman(reuse, ft)
        d["a6_overlap_vs_ft"] = spearman(overlap, ft)
        d["a6_mean_overlap"] = float(np.mean(overlap))
        # A7: need ranking early in training against the final ranking
        a7 = {f: [] for f in (0.1, 0.25, 0.5)}
        for p, snaps in enumerate(A["a7"]):
            for f, sn in zip((0.1, 0.25, 0.5), snaps):
                if sn is not None:
                    a7[f].append(spearman(_flat([t.numpy() for t in sn]), _flat(need[p])))
        d["a7_rank_vs_final"] = {str(k): float(np.mean(v)) for k, v in a7.items() if v}
        per[s] = d
    # across seeds
    def gather(path):
        vals = []
        for d in per.values():
            x = d
            for k in path:
                x = x.get(k) if isinstance(x, dict) else None
            vals.append(x)
        return boot(vals)
    res = {"seeds": sorted(per)}
    for k in ("need", "frag", "need_frag", "untrained_need", "frag_given_need"):
        res[f"a2_spearman_{k}"] = gather(("a2", k))
    res["a3_probe_vs_actual_drift"] = gather(("a3_probe_vs_actual_drift",))
    for stg in (1, 2, 3, 4):
        res[f"a4_input_share_stage{stg}"] = gather(("a4_input_share", stg))
        for kind in ("trained", "untrained"):
            res[f"a5_{kind}_stage{stg}"] = gather(("a5_conn_minus_random", kind, stg))
    for k in ("a6_reuse_vs_ft", "a6_overlap_vs_ft", "a6_mean_overlap"):
        res[k] = gather((k,))
    for f in ("0.1", "0.25", "0.5"):
        res[f"a7_rank_at_{f}"] = gather(("a7_rank_vs_final", f))
    return res


def print_summary(s: dict) -> None:
    fmt = lambda b: "n/a" if b["mean"] is None else f"{b['mean']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]"
    print(f"seeds {s['seeds']}")
    print("sgd: " + "; ".join(f"{k} {fmt(v)}" for k, v in s["sgd"].items() if v["n"]))
    for k, v in s.get("twin", {}).items():
        print(f"shared-BN twin {k}: {fmt(v)}")
    for key, rows in s["partB"].items():
        print(f"== {key}")
        for L, row in rows.items():
            print(f"  {L}: old_R1 {fmt(row['old_R1'])}  vs sgd {fmt(row['old_R1_minus_sgd'])}  "
                  f"R3 {fmt(row['old_R3'])}  FT {fmt(row['forward_transfer'])}  close {fmt(row['closing_cost'])}")
    for key, pairs in s["pairs"].items():
        print(f"== pairs {key} (old_R1 difference)")
        for p, v in pairs.items():
            print(f"  {p}: {fmt(v['old_R1'])}")
    if s.get("partA"):
        print("== Part A (sgd, not blinded)")
        for k, v in s["partA"].items():
            if isinstance(v, dict):
                print(f"  {k}: {fmt(v)}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("seal")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--blind", required=True)
    a.add_argument("--key", required=True)
    a.add_argument("--reuse-key", action="store_true", help="keep the letters already in --key")
    b = sub.add_parser("analyse")
    b.add_argument("--blind", required=True)
    b.add_argument("--arrays")
    b.add_argument("--out")
    c = sub.add_parser("unseal")
    c.add_argument("--key", required=True)
    c.add_argument("--summary", required=True)
    x = ap.parse_args(argv)
    if x.cmd == "seal":
        seal([Path(p) for p in x.runs], Path(x.blind), Path(x.key), reuse_key=x.reuse_key)
    elif x.cmd == "analyse":
        s = analyse(Path(x.blind), Path(x.arrays) if x.arrays else None)
        print_summary(s)
        if x.out:
            Path(x.out).write_text(json.dumps(s, indent=1))
    else:
        unseal(Path(x.key), Path(x.summary))


if __name__ == "__main__":
    main()
