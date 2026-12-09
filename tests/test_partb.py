import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import x1_link  # noqa: E402
from exccl.cifar_pairs import PAIRS, Task, augment, make_task  # noqa: E402
from exccl.hat import HAT, HATGate  # noqa: E402
from exccl.layers import ExcitableReLU  # noqa: E402
from exccl.resnet import ReducedResNet18  # noqa: E402


def _task(n=64, seed=0, name="t"):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 5, (n,), generator=g)
    x = torch.randn(n, 3, 32, 32, generator=g) * 0.1
    x[torch.arange(n), 0, y, y] += 3.0
    return Task(name, x, y, x[:32].clone(), y[:32].clone())


def test_resnet_units_and_feeders():
    m = ReducedResNet18()
    assert len(m.units) == 1 + 8 * 2
    assert m(torch.randn(2, 3, 32, 32)).shape == (2, 5)
    # a downsampling block's output unit owns conv2, bn2 and the shortcut conv/bn
    owners = [len(f) for _, f in m.units]
    assert 4 in owners and owners.count(4) == 3
    for unit, feeders in m.units:
        c = feeders[0].module.out_channels
        for f in feeders:
            if f.in_unit is not None:
                assert f.module.in_channels == feeders[0].module.in_channels or f.module.kernel_size == (1, 1)


def test_exc_resnet_zero_state_matches_plain():
    torch.manual_seed(0)
    plain = ReducedResNet18()
    torch.manual_seed(0)
    exc = ReducedResNet18(act=lambda c: ExcitableReLU(c))
    exc.load_state_dict(plain.state_dict(), strict=False)
    x = torch.randn(3, 3, 32, 32)
    plain.eval(), exc.eval()
    assert torch.allclose(plain(x), exc(x), atol=1e-6)


def test_hat_conditioning_blocks_fully_used_units():
    m = ReducedResNet18(act=lambda c: HATGate(c, 2))
    hat = HAT(m)
    for g, _ in hat.gates:
        g.prev.fill_(1.0)
    hat.set(1, 1.0)
    m(torch.randn(2, 3, 32, 32)).sum().backward()
    hat.condition(1.0)
    for g, feeders in hat.gates:
        for f in feeders:
            assert f.module.weight.grad is None or torch.count_nonzero(f.module.weight.grad) == 0


def test_hat_reg_zero_when_nothing_free_and_anneal_endpoints():
    m = ReducedResNet18(act=lambda c: HATGate(c, 2))
    hat = HAT(m, s_max=400)
    assert hat.anneal(0, 10) == pytest.approx(1 / 400)
    assert hat.anneal(9, 10) == pytest.approx(400)
    for g, _ in hat.gates:
        g.prev.zero_()
    assert 0 < float(hat.reg()) <= hat.c


def test_augment_shape_and_determinism():
    x = torch.randn(5, 3, 32, 32)
    a = augment(x, torch.Generator().manual_seed(1))
    b = augment(x, torch.Generator().manual_seed(1))
    assert a.shape == x.shape and torch.equal(a, b)


def test_pairs_fixed_as_registered():
    assert len(PAIRS) == 8 and sum(k == "related" for k, _, _ in PAIRS) == 4
    assert PAIRS[0] == ("related", "vehicles_1", "vehicles_2")


def test_make_task_split_sizes():
    names = [f"s{i}" for i in range(20)]
    coarse = torch.arange(20).repeat_interleave(2500)
    fine = torch.arange(100).repeat_interleave(500)
    x = torch.rand(len(coarse), 3, 32, 32)
    t = make_task(x, fine, coarse, names, "s3")
    assert len(t.x_train) == 2000 and len(t.x_val) == 250 and set(t.y_train.tolist()) == set(range(5))


@pytest.mark.parametrize("method", list(x1_link.METHODS_B) + list(x1_link.ABLATIONS_B))
def test_every_method_runs_a_tiny_pair(method, monkeypatch):
    monkeypatch.setattr(x1_link, "EPOCHS", 1)
    monkeypatch.setattr(x1_link, "BATCH", 16)
    base = "exc" if method in x1_link.ABLATIONS_B else method
    cfg = x1_link.config_b(base, 0)
    res = x1_link.run_pair(method, cfg, 0, _task(seed=1), _task(seed=2), scratch=True)
    assert {"first_before", "first_after", "second", "forgetting", "fwt"} <= set(res)


def test_hat_protects_first_task_with_frozen_bn_stats(monkeypatch):
    """With BN statistics frozen, HAT at full gate use should keep the first task's outputs."""
    monkeypatch.setattr(x1_link, "EPOCHS", 2)
    monkeypatch.setattr(x1_link, "BATCH", 16)
    cfg = {"lr": 0.05, "c": 0.75, "s_max": 400.0}
    model, opt, ctl, hat = x1_link.build_b("hat", cfg, 0, "cpu")
    g = torch.Generator().manual_seed(0)
    first, second = _task(seed=1), _task(seed=2)
    x1_link.train_task(model, opt, ctl, hat, 0, first, g, "cpu")
    hat.consolidate()
    for g_, _ in hat.gates:
        g_.prev.fill_(1.0)  # everything reserved by task 0
    for mod in model.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.momentum = 0.0  # isolate HAT's weight protection from BN running-stat drift
    hat.set(0, hat.s_max)
    model.task = 0
    model.eval()
    before = model(first.x_val).detach()
    x1_link.train_task(model, opt, ctl, hat, 1, second, g, "cpu")
    hat.set(0, hat.s_max)
    model.task = 0
    model.eval()
    assert torch.allclose(model(first.x_val), before, atol=1e-4)
