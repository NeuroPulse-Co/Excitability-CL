import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.layers import ExcController, ExcitableReLU, LoadBalancer  # noqa: E402
from exccl.metrics import lesion_check, paired_ci, set_mask  # noqa: E402


@pytest.mark.parametrize("shape", [(8, 5), (4, 5, 3, 3)])
def test_zero_state_equals_relu(shape):
    exc = ExcitableReLU(5)
    z = torch.randn(*shape)
    assert torch.equal(exc(z), F.relu(z))


def _step(fc, exc, x, y, lr=0.1):
    ctl = ExcController([([fc], exc)])
    out = exc(fc(x)).sum(1)
    loss = F.mse_loss(out, y)
    fc.zero_grad()
    loss.backward()
    ctl.scale_grads()
    with torch.no_grad():
        for p in fc.parameters():
            p -= lr * p.grad
    ctl.update()


def test_protected_unit_weights_do_not_move():
    torch.manual_seed(0)
    fc, exc = nn.Linear(6, 4), ExcitableReLU(4, kappa=1e-3)
    with torch.no_grad():
        fc.bias.fill_(1.0)  # all units active
    exc.u[0] = 1.0  # p_0 = exp(-1000) == 0
    w0 = fc.weight.detach().clone()
    b0 = fc.bias.detach().clone()
    _step(fc, exc, torch.randn(16, 6), torch.randn(16))
    assert torch.equal(fc.weight[0], w0[0]) and fc.bias[0] == b0[0]
    assert not torch.equal(fc.weight[1:], w0[1:])


def test_use_trace_grows_with_rate_times_grad():
    torch.manual_seed(0)
    fc, exc = nn.Linear(6, 4), ExcitableReLU(4)
    _step(fc, exc, torch.randn(32, 6), torch.randn(32))
    assert (exc.u >= 0).all() and exc.u.sum() > 0


def test_homeostasis_revives_silent_plastic_unit_but_not_protected_one():
    fc, exc = nn.Linear(3, 2), ExcitableReLU(2, eta_e=0.05, rho=0.5, kappa=1e-3)
    with torch.no_grad():
        fc.weight.zero_()
        fc.bias.fill_(-1.0)  # both units silent
    exc.u[1] = 1.0  # unit 1 protected (p ~ 0)
    for _ in range(300):
        _step(fc, exc, torch.randn(16, 3), torch.randn(16), lr=0.0)
    out = exc(fc(torch.randn(16, 3)))
    assert (out[:, 0] > 0).all(), "plastic silent unit should be revived"
    assert exc.e[1] == 0 and (out[:, 1] == 0).all(), "protected unit keeps its threshold"


def test_boost_decays_at_stated_rate_and_lingers():
    exc = ExcitableReLU(3, beta=0.5, tau_link=10.0)
    exc._rate, exc._g = torch.ones(3), torch.tensor([0.0, 1.0, 2.0])
    exc.update()
    assert torch.allclose(exc.a, torch.tensor([0.0, 0.25, 0.5]))
    exc._rate, exc._g = torch.ones(3), torch.zeros(3)
    exc.update()
    assert torch.allclose(exc.a, torch.tensor([0.0, 0.25, 0.5]) * math.exp(-0.1))


def test_random_boost_same_values_other_units():
    exc = ExcitableReLU(5, beta=1.0, boost_mode="random", seed=3)
    g = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0])
    exc._rate, exc._g = torch.ones(5), g
    exc.update()
    assert torch.allclose(exc.a.sort().values, g.sort().values)
    assert torch.equal(exc.a, g[exc.perm])


def test_mask_silences_exactly_chosen_units():
    units = [ExcitableReLU(3), ExcitableReLU(4)]
    set_mask(units, torch.tensor([1, 4]))
    assert units[0].mask.tolist() == [1, 0, 1] and units[1].mask.tolist() == [1, 0, 1, 1]
    z = torch.ones(2, 4)
    assert (units[1](z)[:, 1] == 0).all() and (units[1](z)[:, 0] == 1).all()
    set_mask(units, None)
    assert all(bool((u.mask == 1).all()) for u in units)


def test_lesion_check_restores_masks_and_reports():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 6), ExcitableReLU(6), nn.Linear(6, 3))
    x, y = torch.randn(50, 4), torch.randint(0, 3, (50,))
    unit = model[1]
    unit.u.copy_(torch.arange(6.0))
    res = lesion_check(model, [unit], torch.zeros(6), x, y, frac=0.34, n_random=5)
    assert res["k"] == 2 and set(res) >= {"drop_top", "drop_random", "pass"}
    assert (unit.mask == 1).all()


def test_load_balancer_matches_paper_rule():
    lb = LoadBalancer(2, 0.4, 0.6, momentum=0.0, step=0.001)
    lb.train()
    lb(torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]))  # unit 0 rate 0 (too low), unit 1 rate 1 (too high)
    assert torch.allclose(lb.offset, torch.tensor([0.001, -0.001]))
    lb.eval()
    lb(torch.zeros(2, 2))
    assert torch.allclose(lb.offset, torch.tensor([0.001, -0.001]))
    assert lb(torch.zeros(1, 4, 2, 2).transpose(1, 1)[:, :2]).shape == (1, 2, 2, 2)


def test_paired_ci():
    r = paired_ci([2.0, 3.0, 4.0], [1.0, 1.0, 1.0])
    assert r["mean"] == pytest.approx(2.0) and r["lo"] < 2.0 < r["hi"]
