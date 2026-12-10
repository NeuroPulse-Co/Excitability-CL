"""Tests for study x2-unit-cascade: chain dynamics, trace modes, NPC, weight cascade, arms, verdict."""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from exccl.layers import CascadeSGD, ExcitableReLU, NPCReLU, cascade_step  # noqa: E402
from exccl.x2_methods import METHODS_X2, build_x2, config_x2  # noqa: E402
from x2_analyse import verdict  # noqa: E402


def _mass(levels):
    cap = torch.tensor([2.0 ** k for k in range(levels.shape[0])]).view(-1, *([1] * (levels.dim() - 1)))
    return (cap * levels).sum(0)


def test_cascade_mass_balance():
    torch.manual_seed(0)
    lv = torch.rand(6, 5)
    g = 0.1
    before, last = _mass(lv).clone(), lv[-1].clone()
    inflow = torch.rand(5)
    cascade_step(lv, inflow, g)
    leak = g * 2.0 ** -5 * last
    assert torch.allclose(_mass(lv), before + inflow - leak, atol=1e-6)


def test_cascade_nonnegative_and_slower_levels_peak_later():
    lv = torch.zeros(6, 1)
    peaks, best = [0] * 6, [0.0] * 6
    for t in range(20000):
        cascade_step(lv, torch.tensor([1.0]) if t == 0 else 0, 0.1)
        assert (lv >= -1e-9).all()
        for k in range(1, 4):
            if lv[k, 0] > best[k]:
                best[k], peaks[k] = float(lv[k, 0]), t
    assert peaks[1] < peaks[2] < peaks[3]


def test_cascade_works_on_matrix_shapes():
    lv = torch.ones(4, 3, 2)
    cascade_step(lv, 0, 0.2)
    assert lv.shape == (4, 3, 2) and torch.isfinite(lv).all()


def _drive(exc, steps=50, val=1.0):
    for _ in range(steps):
        exc._rate, exc._g = torch.full((exc.d,), val), torch.ones(exc.d)
        exc.update()


def test_trace_modes():
    nod = ExcitableReLU(3, trace="nodecay", eta_e=0.0)
    exp = ExcitableReLU(3, trace="exp", tau=10.0, eta_e=0.0)
    cas = ExcitableReLU(3, trace="cascade", tau1=10.0, eta_e=0.0)
    for m in (nod, exp, cas):
        _drive(m)
    assert torch.allclose(nod.u, torch.full((3,), 50.0))
    assert float(exp.u[0]) < 10.0 + 1e-6           # bounded by I * tau
    assert 0 < float(cas.u[0]) < 50.0 and float(cas.deep[0, 0]) > 0
    u_exp, u_cas = float(exp.u[0]), float(cas.u[0])
    for m in (exp, cas):  # no more input: both traces fall, the cascade more slowly at long times
        _drive(m, steps=2000, val=0.0)
    assert float(exp.u[0]) < u_exp * 1e-3
    assert float(cas.u[0]) > float(exp.u[0])


def test_trace_mode_validation():
    with pytest.raises(ValueError):
        ExcitableReLU(3, trace="bogus")
    with pytest.raises(ValueError):
        ExcitableReLU(3, trace="cascade", tau1=1.0)


def test_npc_rule_and_update():
    npc = NPCReLU(4, eta_max=0.1, alpha=0.1, beta=0.7, delta=0.5)
    assert torch.allclose(npc.plasticity(), torch.ones(4))      # C = 0 -> eta_max
    npc.u.copy_(torch.tensor([0.1, 0.35, 0.7, 2.0]))
    eta = torch.clamp(0.1 * torch.sqrt(torch.clamp(0.7 / npc.u - 1, min=0)), max=0.1)
    assert torch.allclose(npc.plasticity(), eta / 0.1)
    assert npc.plasticity()[3] == 0 and npc.plasticity()[2] == 0
    npc.u.zero_()
    npc._c = torch.tensor([1.0, 1.0, 2.0, 0.0])                 # layer mean 1 -> c_bar = c
    npc.update()
    assert torch.allclose(npc.u, 0.5 * torch.tensor([1.0, 1.0, 2.0, 0.0]))


def test_npc_hook_measures_activation_times_gradient():
    npc = NPCReLU(2, eta_max=0.1, alpha=0.1, beta=0.7, delta=1.0)
    z = torch.tensor([[1.0, -1.0], [2.0, 3.0]], requires_grad=True)
    h = npc(z)
    (h * torch.tensor([[1.0, 1.0], [-1.0, 2.0]])).sum().backward()
    # |h * dL/dh| per sample: [[1, 0], [2, 6]] -> batch mean [1.5, 3]
    assert torch.allclose(npc._c, torch.tensor([1.5, 3.0]))


def test_cascade_sgd_relaxes_towards_history():
    w = torch.nn.Parameter(torch.zeros(3))
    opt = CascadeSGD([w], lr=1.0, tau1=4.0)
    w.grad = torch.full((3,), -1.0)
    opt.step()                       # first step: chain initialised at the new weight
    w.grad = torch.full((3,), -1.0)
    opt.step()                       # weight jumps ahead of its hidden levels, then is pulled back
    assert (w.detach() < 2.0).all() and (w.detach() > 1.0).all()
    w.grad = torch.zeros(3)
    for _ in range(50):
        opt.step()
    assert (w.detach() < 2.0).all()


def test_configs_are_seeded_and_in_range():
    for m in METHODS_X2:
        assert config_x2(m, 3) == config_x2(m, 3)
    assert 10 <= config_x2("exc_cascade", 0)["tau1"] <= 3000
    with pytest.raises(ValueError):
        config_x2("npc", 40)


@pytest.mark.parametrize("method", METHODS_X2)
def test_every_arm_trains_a_few_steps(method):
    b = build_x2(method, config_x2(method, 0), seed=0, sizes=(20, 16, 16, 5))
    x, y = torch.randn(32, 20), torch.randint(0, 5, (32,))
    for _ in range(3):
        b.opt.zero_grad()
        loss = F.cross_entropy(b.model(x), y)
        loss.backward()
        if b.ctl is not None:
            b.ctl.scale_grads()
        b.opt.step()
        if b.ctl is not None:
            b.ctl.update()
    assert math.isfinite(loss.item())
    if b.ctl is not None:
        assert all(torch.isfinite(u.u).all() for u in b.ctl.units)


def test_verdict_rules_cover_every_outcome():
    import itertools
    for c1, c2, c3, c4 in itertools.product([False, True], repeat=4):
        v = verdict(c1, c2, c3, c4)
        assert v["verdict"] in ("GO", "NARROW", "NO-GO")
        assert v["mechanism_claim_allowed"] == c4
    assert verdict(True, True, True, True)["verdict"] == "GO"
    assert verdict(True, True, False, True)["verdict"] == "NARROW"
    assert verdict(True, False, True, True)["verdict"] == "NO-GO"


@pytest.mark.parametrize("method", METHODS_X2)
def test_every_arm_runs_a_short_stream_with_lesion(method):
    from exccl.streams import PermutedStream
    from x1_stream import run
    torch.manual_seed(0)
    x, y = torch.rand(600, 784), torch.randint(0, 10, (600,))
    stream = PermutedStream(x, y, 1, n_val=100, per_task=200)
    res = run(method, config_x2(method, 0), 0, stream, tasks=3, batch=32, log=lambda *_: None,
              builder=build_x2, lesion_task=1)
    assert res["tasks_done"] == 3
    assert (res["lesion"] is not None) == (method.startswith("exc") or method == "npc")
