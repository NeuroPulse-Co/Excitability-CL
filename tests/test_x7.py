"""Tests for exccl/x7.py and experiments/x7_stream.py (CPU, synthetic data). One test per control in
studies/x7-what-to-protect/study.yaml, plus unit checks."""
import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from exccl import x5b as B  # noqa: E402
from exccl import x7  # noqa: E402
from exccl.x6 import Condition  # noqa: E402
import x7_stream  # noqa: E402

E, LR = 1, 0.05


def fake_conds(n_train=64, n_key=20, n_val=5, seed=0):
    out = []
    for c in range(x7.N_COND):
        g = torch.Generator().manual_seed(seed + c)
        mk = lambda per: (torch.randn(per * 5, 3, 32, 32, generator=g) + 0.3 * c,
                          torch.arange(5).repeat_interleave(per))
        xt, yt = torch.randn(n_train, 3, 32, 32, generator=g), torch.randint(0, 5, (n_train,), generator=g)
        xk, yk = mk(n_key)
        xv, yv = mk(n_val)
        out.append(Condition(list(range(5)), xt, yt, xk, yk, xv, yv))
    return out


@pytest.fixture(scope="module", autouse=True)
def small(request):
    saved = {k: getattr(x7, k) for k in ("RELEARN_STEPS", "CHECKPOINTS", "A2_PER_STAGE", "N_RANDOM_SETS")}
    x7.RELEARN_STEPS, x7.CHECKPOINTS, x7.A2_PER_STAGE, x7.N_RANDOM_SETS = 2, (3, 15), 8, 5
    yield
    for k, v in saved.items():
        setattr(x7, k, v)


@pytest.fixture(scope="module")
def conds():
    return fake_conds()


@pytest.fixture(scope="module")
def sgd_runs(conds):
    plain = x7.run_stream("sgd", "none", 900, conds, E, LR, log=lambda *_: None)
    part_a = x7.run_stream("sgd", "none", 900, conds, E, LR, part_a=True, log=lambda *_: None)
    return plain, part_a


# --- unit checks -----------------------------------------------------------------------------------
def test_schedule_disjoint_and_fixed():
    s, n = x7.make_schedule(910)
    assert len(s) == 16 and len(n) == 4 and not set(s) & set(n) and set(s) | set(n) == set(range(20))
    assert x7.make_schedule(910) == (s, n) and x7.make_schedule(911) != (s, n)


@pytest.mark.parametrize("size,free,b,k", [(20, 20, 0.03, 1), (160, 160, 0.03, 5), (160, 160, 0.06, 10),
                                           (40, 0, 0.06, 0), (80, 3, 0.06, 3), (20, 20, 0.0, 0)])
def test_group_k(size, free, b, k):
    assert x7.group_k(size, free, b) == k


def test_map_drift():
    a = torch.randn(4, 3, 5, 5).relu()
    a[:, 2] = 0
    d = x7.map_drift(a, a.clone())
    assert torch.allclose(d, torch.zeros(3), atol=1e-6)
    b = a.clone()
    b[:, 0] = torch.randn(4, 5, 5)
    assert x7.map_drift(a, b)[0] > 0.1


def test_ridge_separable():
    f = torch.eye(5).repeat(4, 1) * 5
    y = torch.arange(5).repeat(4)
    assert x7.ridge_acc(f, y, f, y) == 1.0


# --- controls ----------------------------------------------------------------------------------------
def test_scratch_identity(conds, sgd_runs):
    (s, _), _ = sgd_runs
    acc, sha0 = x7.run_scratch(900, conds, E, LR, n_tasks=1)
    assert s["sha_task1"] == sha0 and s["just"][0] == acc[0]


def test_measurements_leave_training_untouched(sgd_runs):
    """Part A (probe, untrained copies, restorations, leak split, readouts) changes nothing in training."""
    (plain, _), (pa, arrays) = sgd_runs
    assert plain["weights_sha"] == pa["weights_sha"] and plain["acc"] == pa["acc"]
    assert len(arrays["frag"]) == 16 and arrays["frag"][-1] is None and arrays["frag"][0] is not None
    assert len(arrays["drift_next"]) == 15
    assert set(arrays["a2"]) == set(x7.PART_A_TASKS)
    assert set(arrays["a2"][0]["after"]) == {1, 4, 15} and set(arrays["a2"][7]["after"]) == {8, 11, 15}


def test_leak_split_adds_up(sgd_runs):
    _, (pa, arrays) = sgd_runs
    assert pa["checks"]["leak_split_error"] <= 1e-4
    rec = arrays["a4"][0][1]
    assert len(rec) == 17 and all(len(r["own"]) == len(r["input"]) for r in rec)
    assert sum(rec[0]["input"]) == 0.0          # the stem's input is the image: no input part


def test_protection_off_reproduces_sgd(conds, sgd_runs):
    (plain, _), _ = sgd_runs
    for arm in ("need_frag", "untrained_need"):
        s, _ = x7.run_stream(arm, "none", 900, conds, E, LR, log=lambda *_: None)
        assert s["weights_sha"] == plain["weights_sha"] and s["acc"] == plain["acc"]


def test_equal_budget_and_frozen(conds):
    """Every selection arm owns the same channels per group after every task; Protector.check (owned weights
    bit-identical) runs inside every task."""
    counts = {}
    for arm in ("need", "random", "need_frag", "need_path", "magnitude"):
        s, _ = x7.run_stream(arm, "tight", 901, conds, E, LR, log=lambda *_: None)
        counts[arm] = s["counts"]
        assert len(s["after_close"]) == 16
    first = counts["need"]
    assert all(c == first for c in counts.values())
    assert first[-1][0] == 16                       # stem group: one channel per task


def test_owned_channels_never_change_for_old_task(conds):
    """Partial protection: channels owned by task 0 compute exactly the same maps on its images later."""
    torch.manual_seed(0)
    m = x7.make_model()
    prot = x7.Protector(m, 0.06)
    c0, c1 = conds[0], conds[1]
    x7.set_task(m, 0)
    prot.snap.set(prot.pairs(m, 0))
    x7.train_task(m, c0.x_train, c0.y_train, 1, LR, x7.gen(0, "train", 0), snap=prot.snap, record=True)
    closed = prot.select(m, 0, x7.get_sums(m, "use"))
    prot.snap.set(prot.pairs(m, 0, extra=closed))
    x7.train_task(m, c0.x_train, c0.y_train, 1, LR, x7.gen(0, "retrain", 0), snap=prot.snap)
    prot.check(m, 0)
    before = x7.channel_maps(m, 0, c0.x_val)
    for bn in B.task_bns(m):
        bn.init_row(1)
    x7.set_task(m, 1)
    prot.snap.set(prot.pairs(m, 1))
    x7.train_task(m, c1.x_train, c1.y_train, 2, 0.5, x7.gen(0, "train", 1), snap=prot.snap)
    prot.check(m, 1)
    after = x7.channel_maps(m, 0, c0.x_val)
    moved_free = False
    for o, a, b in zip(prot.owner, before, after):
        own = o == 0
        assert torch.equal(a[:, own], b[:, own])
        moved_free = moved_free or not torch.equal(a[:, ~own], b[:, ~own])
    assert moved_free                                 # free channels did drift (the test is not vacuous)


def test_full_isolation_no_forgetting(conds):
    s, _ = x7.run_iso("iso_need", "even", 902, conds, E, LR, log=lambda *_: None)
    assert s["checks"]["max_logit_drift"] <= 1e-4
    for row_prev, row in zip(s["acc"], s["acc"][1:]):
        assert row[:len(row_prev)] == row_prev        # old tasks' accuracy never changes


def test_readouts_shapes(sgd_runs):
    (s, _), _ = sgd_runs
    r = s["readouts"][-1]
    assert r["pos"] == 15 and len(r["R1"]) == 16 and len(r["R3"]) == 16
    assert len(r["R2g_seen"]) == 16 and len(r["R2g_never"]) == 4
    assert all(0.0 <= v <= 1.0 for k in ("R1", "R2", "R3", "R2g_never", "R3g_never") for v in r[k])


def test_shared_bn_twin(conds):
    s, arrays = x7.run_stream("sgd", "none", 903, conds, E, LR, shared_bn=True, log=lambda *_: None)
    assert len(arrays["bn_restored"]) == 16 and len(arrays["bn_restored"][-1]) == 16
    assert s["readouts"][-1]["R2g_seen"] == []


def test_untrained_null_and_connectedness(sgd_runs):
    _, (_, arrays) = sgd_runs
    a5 = arrays["a5"][0]
    assert len(a5["trained"]) == len(a5["untrained"]) > 0
    assert all(0.0 <= r["obs"] <= 1.0 and 0.0 <= r["random"] <= 1.0 for r in a5["trained"])


def test_probe_never_reads_validation_data(conds):
    """The probe reads only the next task's training data and the old task's key pool; never validation data."""
    torch.manual_seed(0)
    m = x7.make_model()
    prot = x7.Protector(m, 0.03)
    bad = Condition(conds[1].classes, conds[1].x_train, conds[1].y_train, conds[1].x_key, conds[1].y_key,
                    torch.full_like(conds[1].x_val, float("nan")), conds[1].y_val)
    old = Condition(conds[0].classes, conds[0].x_train, conds[0].y_train, conds[0].x_key, conds[0].y_key,
                    torch.full_like(conds[0].x_val, float("nan")), conds[0].y_val)
    fr = x7.probe_fragility(m, prot, 0, old, bad, 2, LR, x7.gen(0, "probe", 0))
    assert all(torch.isfinite(f).all() for f in fr)


def test_driver_writes_and_skips(tmp_path, conds):
    x7_stream.main(["--mode", "run", "--arm", "iso_random", "--budget", "tight", "--seed", "904", "--epochs", "1",
                    "--lr", "0.05", "--out", str(tmp_path), "--device", "cpu"], conds=conds)
    f = tmp_path / "run_iso_random_tight_e1_lr0.05_s904.json"
    r = json.loads(f.read_text())
    assert r["arm"] == "iso_random" and len(r["acc"]) == 16
    x7_stream.main(["--mode", "run", "--arm", "iso_random", "--budget", "tight", "--seed", "904", "--epochs", "1",
                    "--lr", "0.05", "--out", str(tmp_path), "--device", "cpu"], conds=conds)  # skipped
    with pytest.raises(SystemExit):
        x7_stream.main(["--mode", "run", "--arm", "need", "--budget", "none", "--seed", "1", "--epochs", "1",
                        "--lr", "0.1", "--out", str(tmp_path)], conds=conds)
