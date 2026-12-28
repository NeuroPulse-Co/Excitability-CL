"""Tests for experiments/x7_analyse.py: sealing hides arm identity, the analysis never reads the key, and unsealing
maps letters back. Synthetic run summaries only (CPU, seconds)."""
import ast
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import x7_analyse as A  # noqa: E402

ARMS = A.PARTIAL + A.ISO


def fake_run(arm, budget, seed, level):
    n = 16
    just = [0.7] * n
    acc = [[0.7 - (level if s < p else 0.0) for s in range(p + 1)] for p in range(n)]
    ro = lambda p: {"pos": p, "R1": acc[p], "R2": [0.5] * (p + 1), "R3": [0.6] * (p + 1),
                    "R2g_seen": [0.5] * (p + 1), "R3g_seen": [0.55] * (p + 1), "R2g_never": [0.4] * 4,
                    "R3g_never": [0.45] * 4}
    return {"arm": arm, "budget": budget, "seed": seed, "epochs": 5, "lr": 0.01, "part_a": False, "shared_bn": False,
            "acc": acc, "just": just, "after_close": [[0.69] * (p + 1) for p in range(n)] if arm != "sgd" else [],
            "counts": [], "readouts": [ro(p) for p in (3, 7, 11, 15)], "seconds": 123.0 + len(arm),
            "seconds_total": 130.0, "probe_steps": 14, "checks": {}}


@pytest.fixture
def runs(tmp_path):
    d = tmp_path / "runs"
    d.mkdir()
    for s in (910, 911, 912):
        (d / f"scratch_e5_lr0.01_s{s}.json").write_text(json.dumps({"seed": s, "acc": [0.66] * 16}))
        r = fake_run("sgd", "none", s, 0.5)
        r["part_a"] = True
        (d / f"run_sgd_none_partA_e5_lr0.01_s{s}.json").write_text(json.dumps(r))
        for k, arm in enumerate(ARMS):
            for b in ("tight", "even"):
                (d / f"run_{arm}_{b}_e5_lr0.01_s{s}.json").write_text(json.dumps(fake_run(arm, b, s, 0.5 - 0.02 * k)))
    return d


def test_seal_hides_identity(runs, tmp_path):
    blind, key = tmp_path / "blind", tmp_path / "sealed" / "x7_key.json"
    key.parent.mkdir()
    A.seal([runs], blind, key)
    files = list(blind.glob("blind_*.json"))
    assert len(files) == 3 * len(ARMS) * 2
    for f in files:
        text = f.read_text() + f.name
        assert not any(f'"{a}"' in text or f"_{a}_" in f.name for a in ARMS), f
        r = json.loads(f.read_text())
        assert "arm" not in r and "seconds" not in r and "seconds_total" not in r
        assert r["letter"] in A.LETTERS_PARTIAL + A.LETTERS_ISO
    mapping = json.loads(key.read_text())["mapping"]
    assert sorted(mapping) == sorted(ARMS) and len(set(mapping.values())) == len(ARMS)
    assert all(mapping[a] in A.LETTERS_ISO for a in A.ISO)


def test_reuse_key_keeps_letters(runs, tmp_path):
    key = tmp_path / "sealed" / "x7_key.json"
    key.parent.mkdir()
    sha1 = A.seal([runs], tmp_path / "blind1", key)
    before = key.read_text()
    sha2 = A.seal([runs], tmp_path / "blind2", key, reuse_key=True)
    assert sha1 == sha2 and key.read_text() == before
    names1 = sorted(f.name for f in (tmp_path / "blind1").glob("*.json"))
    names2 = sorted(f.name for f in (tmp_path / "blind2").glob("*.json"))
    assert names1 == names2
    for n in names1:
        assert (tmp_path / "blind1" / n).read_text() == (tmp_path / "blind2" / n).read_text()


def test_key_inside_blind_folder_is_refused(runs, tmp_path):
    blind = tmp_path / "blind"
    with pytest.raises(SystemExit):
        A.seal([runs], blind, blind / "x7_key.json")
    blind.mkdir(exist_ok=True)
    (blind / "x7_key.json").write_text("{}")
    with pytest.raises(SystemExit):
        A.analyse(blind)


def test_analysis_code_never_reads_the_key():
    """No function on the analysis path refers to the key: analyse, part_a, run_metrics, print_summary."""
    src = (ROOT / "experiments" / "x7_analyse.py").read_text()
    tree = ast.parse(src)
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name in ("analyse", "part_a", "run_metrics", "print_summary",
                                                           "boot", "spearman", "partial_spearman"):
            names = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)} | \
                    {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
            assert "mapping" not in names and "unseal" not in names, fn.name
            consts = [n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
            assert not any("mapping" in c for c in consts), fn.name


def test_analyse_runs_blind_and_unseal_maps_back(runs, tmp_path, capsys):
    blind, key = tmp_path / "blind", tmp_path / "k" / "x7_key.json"
    key.parent.mkdir()
    A.seal([runs], blind, key)
    s = A.analyse(blind)
    assert set(s["partB"]) == {"partial/tight", "partial/even", "iso/tight", "iso/even"}
    assert set(s["partB"]["partial/even"]) == set(A.LETTERS_PARTIAL)
    row = s["partB"]["partial/even"][next(iter(s["partB"]["partial/even"]))]
    assert row["old_R1"]["n"] == 3 and row["old_R1_minus_sgd"]["mean"] is not None
    assert len(s["pairs"]["partial/even"]) == 28
    # the arm with the largest planted protection must come out on top, by letter
    mapping = json.loads(key.read_text())["mapping"]
    best = max(s["partB"]["partial/even"], key=lambda L: s["partB"]["partial/even"][L]["old_R1"]["mean"])
    assert {v: k for k, v in mapping.items()}[best] == "untrained_need"   # planted: last partial arm forgets least
    out = tmp_path / "summary.json"
    out.write_text(json.dumps(s))
    A.unseal(key, out)
    assert "untrained_need" in capsys.readouterr().out


def test_boot_and_spearman():
    b = A.boot([0.1, 0.2, 0.3])
    assert b["mean"] == 0.2 and b["ci95"][0] <= 0.2 <= b["ci95"][1]
    assert A.spearman([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
    assert A.partial_spearman([1, 2, 3, 4, 5], [5, 3, 4, 1, 2], [1, 2, 3, 4, 5]) != A.partial_spearman(
        [1, 2, 3, 4, 5], [5, 3, 4, 1, 2], [5, 1, 4, 2, 3])
