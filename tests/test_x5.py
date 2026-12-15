"""Tests for study x5 (exccl/x5.py, experiments/x5_run.py). CPU only, no downloads."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from exccl.layers import ExcitableReLU  # noqa: E402
from exccl.x5 import (METHODS_X5, SI, GatedReLU, SplitTask, TaskBatchNorm2d, augment_fast,  # noqa: E402
                      build_cnn, build_mlp, config_x5, gate_spec, set_task)


def _step(unit, z):
    z = z.clone().requires_grad_(True)
    h = unit(z)
    (h * torch.linspace(-1, 1, h.numel()).view_as(h)).sum().backward()
    unit.update()


def test_use_gate_equals_x1_trace():
    torch.manual_seed(0)
    z = torch.randn(16, 8, 4, 4)
    x1 = ExcitableReLU(8, eta_e=0.0, beta=0.0)
    g = GatedReLU(8, signal="use", memory="sum", norm="raw")
    x1.train(); g.train()
    _step(x1, z); _step(g, z)
    assert torch.allclose(x1.u, g.u, atol=1e-7)
    assert torch.allclose(x1.plasticity(), g.plasticity())


@pytest.mark.parametrize("signal", ["use", "act", "taylor"])
def test_layer_norm_inflow_has_mean_one(signal):
    torch.manual_seed(1)
    g = GatedReLU(6, signal=signal, norm="layer")
    g.train()
    _step(g, torch.randn(32, 6) + 0.5)
    assert g.u.mean().item() == pytest.approx(1.0, rel=1e-5)


def test_leak_decays():
    g = GatedReLU(3, signal="act", memory="leak", tau=10.0)
    g.u.fill_(1.0)
    g._c = torch.zeros(3)
    g.update()
    assert torch.allclose(g.u, torch.full((3,), 0.9))


def test_shuffle_permutes_same_values():
    g = GatedReLU(10, shuffle=True, kappa=1.0)
    g.u.copy_(torch.arange(10.0))
    p = g.plasticity()
    assert torch.allclose(p.sort().values, torch.exp(-torch.arange(10.0)).sort().values)
    assert not torch.allclose(p, torch.exp(-torch.arange(10.0)))


def test_task_bn_keeps_statistics_per_task():
    bn = TaskBatchNorm2d(3, n_tasks=2)
    bn.train()
    bn.task = 0
    bn(torch.randn(8, 3, 4, 4) + 5.0)
    bn.task = 1
    bn(torch.randn(8, 3, 4, 4) - 5.0)
    assert (bn.rm_all[0] > 0).all() and (bn.rm_all[1] < 0).all()
    bn.eval()
    bn.task = 0
    out = bn(torch.full((2, 3, 4, 4), 5.0))
    assert out.abs().mean() < 5.0


def test_augment_fast_returns_crops():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(5, 3, 32, 32)
    out = augment_fast(x, g)
    assert out.shape == x.shape
    padded = F.pad(x, (4, 4, 4, 4))
    for n in range(5):
        found = any(torch.equal(out[n], c) or torch.equal(out[n], c.flip(-1))
                    for dy in range(9) for dx in range(9) for c in [padded[n, :, dy:dy + 32, dx:dx + 32]])
        assert found


def test_si_anchor_and_penalty():
    w = torch.nn.Parameter(torch.zeros(3))
    opt = SI([w], lr=0.1, c=1.0)
    for _ in range(5):
        opt.zero_grad()
        ((w - 1.0) ** 2).sum().backward()
        opt.step()
    assert opt.state[w]["Omega"].abs().sum() == 0  # no boundary yet
    opt.task_end()
    st = opt.state[w]
    assert (st["Omega"] > 0).all() and torch.allclose(st["anchor"], w.detach())


def test_configs_deterministic():
    for m in METHODS_X5:
        for net in ("mlp", "cnn"):
            assert config_x5(m, net, 3) == config_x5(m, net, 3)


def test_gate_spec_shuffle_names():
    assert gate_spec("ut_x1_shuf")["shuffle"] is True
    assert gate_spec("g_taylor_leak")["norm"] == "layer"
    assert gate_spec("sgd") is None


def _tiny_tasks(n_tasks=10, n=32, classes=2):
    g = torch.Generator().manual_seed(0)
    return [SplitTask(list(range(classes)), torch.randn(n, 3, 32, 32, generator=g),
                      torch.randint(0, classes, (n,), generator=g), torch.randn(16, 3, 32, 32, generator=g),
                      torch.randint(0, classes, (16,), generator=g)) for _ in range(n_tasks)]


@pytest.mark.parametrize("method", list(METHODS_X5) + ["ut_x1_shuf", "g_act_sum_shuf"])
def test_cnn_run_all_arms(method):
    import x5_run
    x5_run.BATCH = 16
    cfg = config_x5(method.replace("_shuf", ""), "cnn", 0)
    res = x5_run.run_cnn(method, cfg, 0, _tiny_tasks(), epochs=1, log=lambda *_: None)
    assert res["tasks_done"] == 10 and len(res["acc"][-1]) == 10
    if gate_spec(method) is not None or method == "npc":
        assert res["lesion"] is not None and "drop_top" in res["lesion"]


@pytest.mark.parametrize("method", list(METHODS_X5))
def test_mlp_builder_one_step(method):
    b = build_mlp(method, config_x5(method, "mlp", 0), 0, sizes=(20, 16, 16, 4))
    x, y = torch.randn(8, 20), torch.randint(0, 4, (8,))
    b.opt.zero_grad()
    F.cross_entropy(b.model(x), y).backward()
    if b.ctl is not None:
        b.ctl.scale_grads()
    b.opt.step()
    if b.ctl is not None:
        b.ctl.update()
        assert all(float(u.u.sum()) > 0 for u in b.ctl.units) or method == "npc"


def test_cnn_gate_scales_conv_grads():
    b = build_cnn("ut_x1", {"lr": 0.01, "kappa": 1e-9}, 0, n_tasks=1, n_classes=2)
    unit = b.ctl.units[0]
    unit.u.fill_(1.0)  # p = exp(-1e9) = 0: first conv frozen
    set_task(b.model, 0)
    b.model.train()
    F.cross_entropy(b.model(torch.randn(4, 3, 32, 32)), torch.tensor([0, 1, 0, 1])).backward()
    b.ctl.scale_grads()
    assert b.model.conv1.weight.grad.abs().sum() == 0
