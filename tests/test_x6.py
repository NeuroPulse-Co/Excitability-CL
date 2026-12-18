"""Tests for exccl/x6.py and experiments/x6_stream.py (CPU, synthetic data)."""
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from exccl import x6  # noqa: E402
import x6_stream as xs  # noqa: E402


def test_split_sizes_disjoint_and_fixed():
    torch.manual_seed(0)
    x = torch.rand(100 * 500, 3, 32, 32)
    fine = torch.arange(100).repeat_interleave(500)
    a = x6.split_conditions(x, fine)
    b = x6.split_conditions(x, fine)
    assert len(a) == 20
    c = a[0]
    assert len(c.x_train) == 5 * 350 and len(c.x_key) == 5 * 50 and len(c.x_val) == 5 * 100
    assert torch.equal(c.x_val, b[0].x_val) and torch.equal(c.x_key, b[0].x_key)
    # no image appears in two parts: compare raw rows
    rows = lambda t: {tuple(r.flatten()[:8].tolist()) for r in t}
    assert not (rows(c.x_train) & rows(c.x_val)) and not (rows(c.x_key) & rows(c.x_val))


def test_schedule_heldout_never_appears_and_no_repeats():
    sched, seen, held = x6.make_schedule(700)
    assert len(sched) == 100 and len(seen) == 16 and len(held) == 4
    assert not set(held) & set(sched)
    assert sorted(sched[:16]) == seen
    assert all(a != b for a, b in zip(sched, sched[1:]))
    assert x6.make_schedule(700) == (sched, seen, held)
    assert x6.make_schedule(701)[2] != held or x6.make_schedule(702)[2] != held   # held-out set rotates


def test_tiers_and_replay_counts():
    assert x6.tier_of(3200) == "b4" and x6.tier_of(6000) == "b12" and x6.tier_of(51200) == "b50"
    assert x6.tier_of(51201) == "b180" and x6.tier_of(2_000_000) is None
    assert x6.replay_count("b50") == 16 and x6.replay_count("b4") == 1


def test_q8_roundtrip_error_bounded():
    t = torch.randn(1000)
    v, s = x6.q8(t)
    assert v.dtype == torch.int8 and (x6.dq8(v, s) - t).abs().max() <= s.item() / 2 + 1e-6


def test_width20_key_sizes_match_the_bound():
    m = x6.make_model(20)
    st = {k: v.clone() for k, v in m.state_dict().items()}
    before = {k: v for k, v in x6.body_items(m)}
    after = {k: v + 0.01 * torch.randn_like(v.float()).to(v.dtype) if v.is_floating_point() else v
             for k, v in before.items()}
    keys = x6.make_keys(after, before, m)
    assert keys["rep_bn4"].tier == "b4" and keys["rep_bn_all"].tier == "b12"
    assert keys["add_lr4_s4"].tier == "b50" and keys["add_lr4_body"].tier == "b50"
    assert keys["add_lr8_s4"].tier == "b50" and keys["add_lr8_body"].tier == "b180"
    assert keys["add_sp_b50"].tier == "b50" and keys["add_sp_b180"].tier == "b180"
    assert keys["rep_body"].tier == "b1100" and keys["rep_stage4"].tier == "b1100"
    # values (int8) of the low-rank stage-4 key = 23,680 as in design/BOUND.md, plus 4-byte scales
    lr = keys["add_lr4_s4"]
    n_vals = sum(t.numel() for p in lr.payload.values() for t in p[1:] if t.dtype == torch.int8)
    assert n_vals == 23_680
    assert m.state_dict().keys() == st.keys()


def test_lowrank_key_exact_for_low_rank_delta():
    m = x6.make_model(8)
    before = {k: v.clone() for k, v in x6.body_items(m)}
    after = dict(before)
    names = x6.select(m, "conv4")
    for n in names:
        w = before[n]
        u, v = torch.randn(w.shape[0], 2), torch.randn(2, w[0].numel())
        after[n] = w + 0.05 * (u @ v).view_as(w)
    key = x6.lowrank_key("k", after, before, names, rank=4)
    tgt = x6.make_model(8)
    tgt.load_state_dict(m.state_dict())
    x6.apply_key(tgt, key)
    for n in names:
        err = (tgt.state_dict()[n] - after[n]).abs().max().item()
        assert err < 0.02 * (after[n] - before[n]).abs().max().item() + 1e-3


def test_sparse_key_bytes_and_topk():
    m = x6.make_model(8)
    before = {k: v.clone() for k, v in x6.body_items(m)}
    names = x6.select(m, "conv_all")
    after = {k: v.clone() for k, v in before.items()}
    after[names[0]].view(-1)[3] += 5.0
    key = x6.sparse_key("s", after, before, names, budget=1004)
    assert key.nbytes == 200 * 5 + 4
    tgt = x6.make_model(8); tgt.load_state_dict(m.state_dict())
    x6.apply_key(tgt, key)
    assert abs(tgt.state_dict()[names[0]].view(-1)[3].item() - after[names[0]].view(-1)[3].item()) < 0.05


def test_replace_body_restores_and_random_like_matches_norm():
    m = x6.make_model(8)
    before = {k: v.clone() for k, v in x6.body_items(m)}
    after = {k: (v + 0.1) if v.is_floating_point() else v for k, v in before.items()}
    keys = x6.make_keys(after, before, m)
    tgt = x6.make_model(8); tgt.load_state_dict(m.state_dict())
    x6.apply_key(tgt, keys["rep_body"])
    n = x6.select(m, "conv_all")[0]
    assert torch.allclose(tgt.state_dict()[n], after[n], atol=0.02)
    rk = x6.random_like(keys["add_lr4_s4"], torch.Generator().manual_seed(0))
    for name, p in keys["add_lr4_s4"].payload.items():
        a = x6.dq8(p[1], p[2]).norm().item()
        b = x6.dq8(rk.payload[name][1], rk.payload[name][2]).norm().item()
        assert math.isclose(a, b, rel_tol=0.05)


def test_recovery_arithmetic():
    assert x6.recovery(0.6, 0.4, 0.8) == pytest.approx(0.5)
    assert math.isnan(x6.recovery(0.6, 0.8, 0.8))


def test_smoke_run_and_stage0(tmp_path):
    xs.main(["smoke", "--out", str(tmp_path)])
    run = json.loads((tmp_path / "run_s1_wd0.json").read_text())
    assert run["records"], "no measurement records"
    r = run["records"][0]
    for k in ("rep_body", "add_lr4_s4", "replay_b50_k30", "relearn_n5_k30", "relearn_n5_k100"):
        assert k in r["keys"]
    assert r["planted"] == pytest.approx(r["acc_end"], abs=1e-9)     # restoring the stored body is exact
    assert set(r["wrong"]) == {k for k in r["keys"] if k.startswith(("rep_", "add_"))}
    assert run["never_seen"] and not set(run["heldout"]) & set(run["schedule"])
    s0 = xs.stage0([run], conf_runs=1, jobs=1)
    assert {"forgetting", "controls", "timing", "power", "pass"} <= set(s0)
