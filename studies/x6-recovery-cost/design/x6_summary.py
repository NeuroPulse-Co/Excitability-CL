import json, statistics as st, sys
D = sys.argv[1]
r = json.load(open(f"{D}/stage0.json"))
print("forgetting", r["forgetting"]); print("pass", r["pass"]); print("hours", r["timing"]["projected_hours_parallel"])
print({k: v["pass"] for k, v in r["controls"].items() if isinstance(v, dict) and "pass" in v})
print("wrong_key R", {k: round(v, 2) for k, v in r["controls"]["wrong_key"]["R"].items()})
print("power", {k: v for k, v in r["power"].items() if k != "mean_R_medium_gaps_b50"})
R = lambda a, q: (a - q["acc_none"]) / (q["acc_end"] - q["acc_none"])
bins = [(1, 3), (4, 9), (10, 19), (20, 99)]
for wd in ("0", "0.0005"):
    runs = [json.load(open(f"{D}/run_s{s}_wd{wd}.json")) for s in (700, 701, 702)]
    recs = [q for x in runs for q in x["records"]]
    ok = [q for q in recs if q["acc_end"] - q["acc_none"] >= 0.2]
    print(f"== wd {wd}: scored {len(ok)}/{len(recs)}, acc_end {st.mean(q['acc_end'] for q in recs):.3f}, "
          f"lost {st.mean(q['acc_end'] - q['acc_none'] for q in recs):.3f}, n/bin",
          [sum(lo <= q["gap"] <= hi for q in ok) for lo, hi in bins])
    for k in ["rep_body", "rep_stage4", "rep_bn_all", "add_lr8_s4", "add_sp_b50", "replay_b50_k30",
              "relearn_n3_k30", "relearn_n5_k30", "relearn_n20_k30", "repair_add_lr4_body"]:
        row = []
        for lo, hi in bins:
            qs = [q for q in ok if lo <= q["gap"] <= hi]
            row.append(f"{st.mean(R(q['keys'][k], q) for q in qs):+.2f}" if qs else "  nan")
        print(f"  {k:20s}", "  ".join(row))
    ns = [n for x in runs for n in x["never_seen"]]
    print("  sample never_seen row keys:", sorted(ns[0].keys())[:12])
    for k in ("relearn_n5_k30", "replay_b50_k30"):
        if k in ns[0]['keys']:
            print(f"  {k}: never-seen acc {st.mean(n['keys'][k] for n in ns):.3f}  seen acc {st.mean(q['keys'][k] for q in ok):.3f}")
