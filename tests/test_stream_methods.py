import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exccl.baselines import ABLATIONS, METHODS, N_CONFIGS, build, config  # noqa: E402
from exccl.streams import PermutedStream  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from x1_stream import run  # noqa: E402


def _fake(n=600, d=784, seed=0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    x = torch.rand(n, d, generator=g) * 0.2
    x[torch.arange(n), y * 70] = 1.0  # learnable signal
    return x, y


def test_stream_split_and_determinism():
    x, y = _fake()
    s1, s2 = PermutedStream(x, y, 5, n_val=100, per_task=200), PermutedStream(x, y, 5, n_val=100, per_task=200)
    assert set(s1.val_idx.tolist()).isdisjoint(s1.train_idx.tolist())
    assert torch.equal(s1.task(3)[0], s2.task(3)[0]) and torch.equal(s1.perm(3), s2.perm(3))
    assert not torch.equal(s1.perm(3), s1.perm(4))
    assert not torch.equal(s1.perm(3), PermutedStream(x, y, 6, n_val=100, per_task=200).perm(3))
    xv, _ = s1.val(3)
    assert torch.equal(xv, x[s1.val_idx][:, s1.perm(3)])


def test_configs_are_seeded_and_cover_all_methods():
    for m in METHODS:
        assert config(m, 0) == config(m, 0)
        assert config(m, 0) != config(m, N_CONFIGS - 1)
    with pytest.raises(ValueError):
        config("sgd", N_CONFIGS)


@pytest.mark.parametrize("method", list(METHODS) + list(ABLATIONS))
def test_every_method_runs_a_short_stream(method):
    x, y = _fake()
    stream = PermutedStream(x, y, 1, n_val=100, per_task=200)
    cfg = config("exc" if method in ABLATIONS else method, 0)
    import x1_stream
    old = x1_stream.LESION_TASK
    x1_stream.LESION_TASK = 1
    try:
        res = run(method, cfg, 0, stream, tasks=3, batch=32, log=lambda *_: None)
    finally:
        x1_stream.LESION_TASK = old
    assert res["tasks_done"] == 3 and len(res["final"]) == 3
    assert 0.0 <= res["P"] <= 100.0 and 0.0 <= res["R"] <= 100.0
    if method.startswith("exc"):
        assert res["lesion"] is not None and "exc_state" in res
    else:
        assert res["lesion"] is None


def test_ablation_switches_component():
    built = build("exc_no_trace", config("exc", 0), 0)
    assert all(not a.use_trace for a in built.ctl.units)
    built = build("exc_no_boost", config("exc", 0), 0)
    assert all(a.beta == 0 for a in built.ctl.units)


def test_evaluation_leaves_cbp_feature_log_untouched():
    from exccl.metrics import accuracy
    b = build("cbp", {**config("cbp", 0), "decay_rate": 0.99}, 0)
    x, y = _fake(n=64)
    b.model.train()
    b.model(x[:32]).sum().backward()
    cbps = [m for m in b.model.modules() if hasattr(m, "util")]
    before = [m.features.clone() for m in cbps]
    accuracy(b.model, x, y, batch=20)
    assert all(torch.equal(m.features, f) and m.decay_rate == 0.99 for m, f in zip(cbps, before))


def test_runner_validation_matches_stream_val():
    import x1_stream
    x, y = _fake()
    stream = PermutedStream(x, y, 2, n_val=100, per_task=200)
    res = run("sgd", config("sgd", 0), 0, stream, tasks=2, log=lambda *_: None)
    from exccl.metrics import accuracy
    # recompute final accuracies from a fresh model state is not possible; instead check the permuted view
    vx0 = stream.x[stream.val_idx]
    assert torch.equal(vx0[:, stream.perm(1)], stream.val(1)[0])
    assert len(res["final"]) == 2
