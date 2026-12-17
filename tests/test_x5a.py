"""Tests for x5 stage A building blocks: leak control, ablation, measures."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl import x5a as A  # noqa: E402
from exccl.x5 import set_task  # noqa: E402

torch.manual_seed(0)


def data(n=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 32, 32, generator=g), torch.randint(0, 5, (n,), generator=g)


def steps(model, head, k=3, freezer=None, lr=0.1, wd=0.0, seed=1):
    x, y = data(seed=seed)
    set_task(model, head)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    for _ in range(k):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y).backward()
        if freezer is not None:
            freezer.mask_grads()
        opt.step()
        if freezer is not None:
            freezer.restore()


def test_freezable_bn_matches_batchnorm_when_nothing_frozen():
    ref, bn = nn.BatchNorm2d(6), A.FreezableBN2d(6)
    bn.load_state_dict(ref.state_dict(), strict=False)
    for _ in range(3):
        x = torch.randn(8, 6, 5, 5)
        assert torch.allclose(ref(x), bn(x), atol=1e-6)
    assert torch.allclose(ref.running_mean, bn.running_mean, atol=1e-6)
    assert torch.allclose(ref.running_var, bn.running_var, atol=1e-6)
    ref.eval(); bn.eval()
    x = torch.randn(8, 6, 5, 5)
    assert torch.allclose(ref(x), bn(x), atol=1e-6)


def test_freezable_bn_frozen_channels_use_and_keep_stored_stats():
    bn = A.FreezableBN2d(4)
    bn.running_mean.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    bn.running_var.copy_(torch.tensor([2.0, 2.0, 2.0, 2.0]))
    bn.frozen[1] = True
    rm, rv = bn.running_mean.clone(), bn.running_var.clone()
    x = torch.randn(16, 4, 3, 3) * 5 + 7
    out = bn(x)
    assert bn.running_mean[1] == rm[1] and bn.running_var[1] == rv[1]
    assert bn.running_mean[0] != rm[0]
    expect = (x[:, 1] - rm[1]) / torch.sqrt(rv[1] + bn.eps)
    assert torch.allclose(out[:, 1], expect, atol=1e-5)


def test_outgoing_follows_the_wiring():
    m = A.make_model()
    stem = m.units[0][0]
    out = A.outgoing(m, stem)
    assert out == [m.blocks[0].conv1]  # first block has an identity shortcut
    act2_b2 = m.blocks[1].act2
    assert set(map(id, A.outgoing(m, act2_b2))) == {id(m.blocks[2].conv1), id(m.blocks[2].shortcut[0])}


@pytest.mark.parametrize("wd", [0.0, 5e-4])
def test_freezer_keeps_frozen_entries_bit_identical(wd):
    m = A.make_model()
    steps(m, 0, k=2)
    g = torch.Generator().manual_seed(3)
    sel = A.random_set([u.d for u in A.units(m)], 0.3, g)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    fr = A.Freezer(m, sel, frozen_modules=[m.heads[0]])
    steps(m, 1, k=4, freezer=fr, wd=wd)
    fr.check()
    # head 0 untouched, some other shared weight changed
    assert torch.equal(m.heads[0].weight, before["heads.0.weight"])
    assert not torch.equal(m.blocks[3].conv1.weight, before["blocks.3.conv1.weight"])
    # spot-check one frozen channel's incoming and outgoing weights
    u0, fs0 = m.units[0]
    c = int(sel[0].nonzero()[0])
    assert torch.equal(m.conv1.weight[c], before["conv1.weight"][c])
    assert torch.equal(m.blocks[0].conv1.weight[:, c], before["blocks.0.conv1.weight"][:, c])


def test_all_frozen_means_zero_forgetting():
    m = A.make_model()
    steps(m, 0, k=3)
    x, _ = data(seed=5)
    set_task(m, 0); m.eval()
    with torch.no_grad():
        ref = m(x).clone()
    fr = A.Freezer(m, [torch.ones(u.d) for u in A.units(m)], frozen_modules=[m.heads[0]])
    steps(m, 1, k=5, freezer=fr)
    fr.check()
    set_task(m, 0); m.eval()
    with torch.no_grad():
        assert torch.equal(m(x), ref)


def test_partial_freeze_without_freezer_would_leak():
    """Sanity: the check detects movement (no freezer -> frozen-to-be weights move)."""
    m = A.make_model()
    steps(m, 0, k=2)
    sel = [torch.ones(u.d) for u in A.units(m)]
    fr = A.Freezer(m, sel)
    steps(m, 1, k=2)  # no masking or restore
    with pytest.raises(AssertionError):
        fr.check()


def test_ablation_mean_zero_and_clear():
    m = A.make_model()
    steps(m, 0, k=1)
    x, _ = data()
    m.eval()
    with torch.no_grad():
        ref = m(x).clone()
    dims = [u.d for u in A.units(m)]
    sel = [torch.zeros(d) for d in dims]
    sel[0][2] = 1.0
    fill = [torch.full((d,), 0.7) for d in dims]
    A.set_ablation(m, sel, fill)
    seen = {}
    h = m.units[0][0].register_forward_hook(lambda mod, i, o: seen.setdefault("o", o.detach()))
    with torch.no_grad():
        out = m(x)
    h.remove()
    assert torch.allclose(seen["o"][:, 2], torch.full_like(seen["o"][:, 2], 0.7))
    assert not torch.equal(out, ref)
    A.clear_ablation(m)
    with torch.no_grad():
        assert torch.equal(m(x), ref)


def test_oracle_matches_manual_single_channel_lesion():
    m = A.make_model()
    steps(m, 0, k=2)
    set_task(m, 0)
    x, y = data(n=24, seed=4)
    means = A.channel_means(m, x)
    orc = A.oracle(m, x, y, means)
    assert [len(o) for o in orc] == [u.d for u in A.units(m)]
    base = A.loss_acc(m, x, y)[0]
    sel = [torch.zeros(u.d) for u in A.units(m)]
    sel[5][3] = 1.0
    A.set_ablation(m, sel, means)
    manual = A.loss_acc(m, x, y)[0] - base
    A.clear_ablation(m)
    assert abs(orc[5][3].item() - manual) < 1e-6


def test_probe_sums_only_when_recording():
    m = A.make_model()
    steps(m, 0, k=1)
    assert all(float(u.sums["use"].sum()) == 0 for u in A.units(m))
    for u in A.units(m):
        u.record = True
    steps(m, 0, k=1)
    assert all(float(u.sums["use"].sum()) > 0 for u in A.units(m))
    assert all((u.sums["act"] >= 0).all() for u in A.units(m))


def test_sets_have_the_right_sizes():
    dims = [20, 40, 160]
    scores = [torch.arange(d, dtype=torch.float) for d in dims]
    for b in A.BUDGETS:
        t = A.top_set(scores, b)
        r = A.random_set(dims, b, torch.Generator().manual_seed(1))
        for d, ts, rs in zip(dims, t, r):
            k = max(1, round(b * d))
            assert int(ts.sum()) == k and int(rs.sum()) == k
            assert ts[-k:].sum() == k  # top-k of an increasing score are the last k


def test_fisher_and_magnitude_shapes():
    m = A.make_model()
    acc = [torch.zeros(u.d) for u in A.units(m)]
    x, y = data()
    set_task(m, 0); m.train()
    F.cross_entropy(m(x), y).backward()
    A.add_fisher(m, acc)
    assert all((a > 0).any() for a in acc)
    mag = A.magnitude(m)
    assert [len(v) for v in mag] == [u.d for u in A.units(m)]


def test_stage_a_runner_end_to_end_on_fake_tasks(monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import x5_stageA as S
    from exccl.x5 import SplitTask
    monkeypatch.setattr(S, "EPOCHS", 1)
    monkeypatch.setattr(S, "BATCH", 16)
    monkeypatch.setattr(S, "N_RANDOM", 2)

    def task(seed):
        x, y = data(n=48, seed=seed)
        xv, yv = data(n=20, seed=seed + 100)
        return SplitTask(list(range(5)), x, y, xv, yv)
    tasks = [task(i) for i in range(4)]
    r = S.run_pair_seed(tasks, 0, 42, "cpu")
    assert abs(r["all"]["forgetting"]) < 0.1
    assert len(r["sets"]) == len(A.BUDGETS) * (len(A.MEASURES) + 2)
    for row in r["sets"]:
        assert abs(row["protection"] - (r["none"]["forgetting"] - row["forgetting"])) < 1e-9
    kinds = {row["kind"] for row in r["sets"]}
    assert kinds == set(A.MEASURES) | {"random"}
    # deterministic: same inputs give the same numbers
    r2 = S.run_pair_seed(tasks, 0, 42, "cpu")
    assert [x["forgetting"] for x in r["sets"]] == [x["forgetting"] for x in r2["sets"]]


def _fake_runs(tmp_path, link, boost, seeds=(42, 43, 44, 45, 46)):
    import json as _j
    import numpy as _np
    rng = _np.random.default_rng(0)
    for p in (0, 1):
        for s in seeds:
            rows = []
            for b in A.BUDGETS:
                for m in list(A.MEASURES) + ["random"] * 20:
                    les = rng.normal(10 if m != "random" else 5, 3)
                    noise = rng.normal(0, 3)
                    pro = link * les + (1 - link) * rng.normal(7, 3) + noise * 0.1 + (boost if m == "use" else 0)
                    rows.append({"kind": m, "budget": b, "lesion": les, "protection": pro})
            (tmp_path / f"stageA_p{p}_s{s}.json").write_text(_j.dumps(
                {"seed": s, "pair": p, "all": {"forgetting": 0.0}, "sets": rows}))
    return sorted(tmp_path.glob("stageA_p*_s*.json"))


def test_analyser_strong_link(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import x5_stageA_analyse as Z
    r = Z.score(_fake_runs(tmp_path, link=1.0, boost=0.0))
    assert r["A1"]["result"] == "STRONG"
    assert r["A2"]["pass"]


def test_analyser_no_link(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import x5_stageA_analyse as Z
    r = Z.score(_fake_runs(tmp_path, link=0.0, boost=0.0))
    assert r["A1"]["result"] == "ABSENT"
    assert not r["A2"]["pass"]


def test_holm():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import x5_stageA_analyse as Z
    out = Z.holm({"a": 0.001, "b": 0.02, "c": 0.04})
    assert out == {"a": True, "b": True, "c": True}   # 0.001<=.0167, .02<=.025, .04<=.05
    out = Z.holm({"a": 0.001, "b": 0.03, "c": 0.04})
    assert out == {"a": True, "b": False, "c": False}
