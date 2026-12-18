"""Tests for x5 stage B: leak-free isolation (channels and PackNet), per-task BN, runner."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exccl import x5b as B  # noqa: E402
from exccl.x5 import SplitTask  # noqa: E402


def fake_tasks(n=3, seed=0, n_train=48, n_val=24):
    out = []
    for t in range(n):
        g = torch.Generator().manual_seed(seed + t)
        out.append(SplitTask(list(range(5)), torch.randn(n_train, 3, 32, 32, generator=g),
                             torch.randint(0, 5, (n_train,), generator=g),
                             torch.randn(n_val, 3, 32, 32, generator=g), torch.randint(0, 5, (n_val,), generator=g)))
    return out


def test_residual_groups_follow_identity_shortcuts():
    m = B.make_model(2, 5)
    groups = B.residual_groups(m)
    idx = {id(u): i for i, (u, _) in enumerate(m.units)}
    stem = idx[id(m.units[0][0])]
    g_stem = next(g for g in groups if stem in g)
    assert set(g_stem) == {stem, idx[id(m.blocks[0].act2)], idx[id(m.blocks[1].act2)]}
    for k in (2, 4, 6):  # downsampling block starts a new residual stream, joined by the next block
        g = next(g for g in groups if idx[id(m.blocks[k].act2)] in g)
        assert set(g) == {idx[id(m.blocks[k].act2)], idx[id(m.blocks[k + 1].act2)]}
    for b in m.blocks:
        assert [idx[id(b.act1)]] in groups
    assert len(groups) == 12
    for g in groups:
        assert len({m.units[i][0].d for i in g}) == 1


@pytest.mark.parametrize("n,T", [(20, 20), (40, 20), (160, 20), (20, 10), (7, 3)])
def test_share_uses_all_and_is_even(n, T):
    free, taken = n, []
    for t in range(T):
        k = B.share(free, t, T)
        taken.append(k)
        free -= k
    assert free == 0 and sum(taken) == n
    assert max(taken) - min(taken) <= 1 + (n % T > 0)


def test_task_bn_rows():
    bn = B.TaskBN2d(4, 3)
    bn.task = 0
    bn.train()
    bn(torch.randn(8, 4, 3, 3) * 3 + 2)
    assert not torch.equal(bn.rm[0], torch.zeros(4)) and torch.equal(bn.rm[1], torch.zeros(4))
    bn.init_row(1)
    assert torch.equal(bn.rm[1], bn.rm[0])


@pytest.mark.parametrize("method", ["iso_use", "iso_fisher", "iso_magnitude", "iso_random", "packnet"])
def test_isolation_stream_has_exactly_zero_forgetting(monkeypatch, method):
    import x5_stageB as S
    monkeypatch.setattr(S, "EPOCHS", 1)
    monkeypatch.setattr(S, "RETRAIN_EPOCHS", 1)
    monkeypatch.setattr(S, "BATCH", 16)
    tasks = fake_tasks(3)
    r = S.run_iso(method, {"lr": 0.05}, 0, tasks, total_tasks=3, dev="cpu", log=lambda *a: None)
    assert r["tasks_done"] == 3
    for j in range(2):  # accuracy of task j is identical after every later task
        assert len({r["acc"][k][j] for k in range(j, 3)}) == 1
    assert r["F"] == 0.0
    assert r["max_logit_drift"] <= 1e-4
    assert abs(r["owned"][-1] - 1.0) < 1e-9  # the last task takes everything left


def test_leak_check_catches_a_moved_owned_weight(monkeypatch):
    import x5_stageB as S
    monkeypatch.setattr(S, "EPOCHS", 1)
    monkeypatch.setattr(S, "RETRAIN_EPOCHS", 1)
    monkeypatch.setattr(S, "BATCH", 16)
    tasks = fake_tasks(2)
    torch.manual_seed(0)
    model = B.make_model(2, 5)
    iso = B.ChannelIso(model, 2)
    g = torch.Generator().manual_seed(1)
    iso.freeze_for(0); iso.train_mode(0)
    S._train(model, iso, tasks[0], 0, g, "cpu", 0.05, 1)
    iso.select(0, [torch.rand(u.d) for u, _ in model.units])
    iso.record_reference(0, tasks[0].x_val)
    iso.check_references()
    with torch.no_grad():  # move a weight between two task-0 channels: must be detected
        o = iso.owner[0]
        c = int((o == 0).nonzero()[0])
        model.conv1.weight[c].add_(1.0)
    with pytest.raises(AssertionError):
        iso.check_references()


def test_frozen_check_catches_movement():
    torch.manual_seed(0)
    model = B.make_model(2, 5)
    iso = B.ChannelIso(model, 2)
    iso.select(0, [torch.rand(u.d) for u, _ in model.units])
    iso.freeze_for(1)
    with torch.no_grad():
        model.heads[0].weight.add_(1.0)
    with pytest.raises(AssertionError):
        iso.check_frozen()


def test_configs():
    import x5_stageB as S
    bns = [S.config("ewc", i)["bn"] for i in range(S.N_CONFIGS)]
    assert bns.count("shared") == bns.count("pertask") == S.N_CONFIGS // 2
    lrs = [S.config("iso_use", i)["lr"] for i in range(S.N_CONFIGS)]
    assert all(1e-3 <= v <= 1e-1 for v in lrs) and len(set(lrs)) == S.N_CONFIGS
    assert S.config("iso_use", 3) == S.config("iso_use", 3)
    with pytest.raises(ValueError):
        S.config("iso_use", S.N_CONFIGS)


@pytest.mark.parametrize("bn", ["shared", "pertask"])
def test_soft_arm_runs_with_either_bn(monkeypatch, bn):
    import x5_run
    import x5_stageB as S
    monkeypatch.setattr(x5_run, "BATCH", 16)
    cfg = {"lr": 0.05, "bn": bn}
    r = S.run_one("sgd", cfg, 0, fake_tasks(2), 2, "cpu")
    assert r["tasks_done"] == 2 and r["ACC"] >= 0


def test_isolation_still_learns_later_tasks(monkeypatch):
    """Zero forgetting must not come from freezing everything: task-1 channels change during task 1."""
    import x5_stageB as S
    monkeypatch.setattr(S, "BATCH", 16)
    tasks = fake_tasks(2)
    torch.manual_seed(0)
    model = B.make_model(2, 5)
    iso = B.ChannelIso(model, 2)
    g = torch.Generator().manual_seed(1)
    iso.freeze_for(0); iso.train_mode(0)
    S._train(model, iso, tasks[0], 0, g, "cpu", 0.05, 1)
    iso.select(0, [torch.rand(u.d) for u, _ in model.units])
    w_before = model.conv1.weight.detach().clone()
    for bn in B.task_bns(model):
        bn.init_row(1)
    iso.freeze_for(1); iso.train_mode(1)
    S._train(model, iso, tasks[1], 1, g, "cpu", 0.05, 1)
    owned0 = iso.owner[0] == 0
    free = iso.owner[0] == -1
    assert torch.equal(model.conv1.weight[owned0], w_before[owned0])      # task-0 rows (image input) frozen
    assert not torch.equal(model.conv1.weight[free], w_before[free])      # free rows trained
    assert not torch.equal(model.heads[1].weight, B.make_model(2, 5).heads[1].weight)


def test_driver_stopping_rule_and_arms():
    import x5_stageB_driver as Dr
    with pytest.raises(SystemExit):
        Dr.arms({"A2": {"pass": False, "carry_to_stage_B": []}})
    a = Dr.arms({"A2": {"pass": True, "carry_to_stage_B": ["taylor", "act"]}})
    assert {"iso_taylor", "iso_act", "iso_random", "iso_use", "packnet", "sgd", "ewc", "si", "npc", "ut_x1"} == set(a)
    a = Dr.arms({"A2": {"pass": True, "carry_to_stage_B": ["use", "act"]}})
    assert a.count("iso_use") == 1


def test_driver_analyse(tmp_path, monkeypatch):
    import json
    import x5_stageB_driver as Dr
    checks = {"A2": {"pass": True, "carry_to_stage_B": ["taylor", "act"]}}
    (tmp_path / "a.json").write_text(json.dumps(checks))
    d = tmp_path / "confirm"
    d.mkdir()
    base = {"iso_taylor": 60, "iso_act": 58, "iso_random": 55, "iso_use": 57, "ewc": 50, "si": 49, "npc": 51,
            "packnet": 59, "sgd": 40, "ut_x1": 45}
    for bench, seeds in Dr.CONFIRM.items():
        for m, v in base.items():
            for k, s in enumerate(seeds):
                (d / f"{bench}_{m}_chosen_s{s}.json").write_text(json.dumps({"seed": s, "ACC": v + 0.3 * k}))
    monkeypatch.setattr(sys, "argv", ["x", "--stage-a", str(tmp_path / "a.json"), "--phase", "analyse",
                                      "--out", str(tmp_path), "--device", "cpu"])
    Dr.main()
    r = json.loads((tmp_path / "stageB_checks.json").read_text())
    assert r["B1_pass"] and r["B2"]["best_isolation"] == "iso_taylor" and r["B2"]["best_competitor"] == "packnet"
    assert abs(r["B2"]["mean"] - 1.0) < 1e-9 and r["B2"]["pass"]
