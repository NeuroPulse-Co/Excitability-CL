"""x2-unit-cascade: one run of the 200-task permuted-MNIST stream (x1 Part A protocol, longer).

    python experiments/x2_stream.py --method exc_cascade --config-index 7 --seed 0 --out OUT
    python experiments/x2_stream.py --method npc --config-json chosen.json --seed 42 --out OUT

Writes OUT/<method>_c<index|chosen>_s<seed>.json (same fields as x1). The lesion
check (C4) runs at the end of task 100. Validation data only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exccl.baselines import MLP  # noqa: E402,F401
from exccl.streams import PermutedStream, load_mnist_train  # noqa: E402
from exccl.x2_methods import METHODS_X2, build_x2, config_x2  # noqa: E402
from x1_stream import run  # noqa: E402

TASKS = 200
LESION_TASK = 99  # 0-indexed: "task 100"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS_X2)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--config-index", type=int)
    grp.add_argument("--config-json", help="file with {method: cfg} (selected configs)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tasks", type=int, default=TASKS)
    ap.add_argument("--out", default=os.environ.get("NP_RUN_DIR", "outputs/x2"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    if a.config_index is not None:
        cfg, tag = config_x2(a.method, a.config_index), f"c{a.config_index:02d}"
    else:
        cfg, tag = json.loads(Path(a.config_json).read_text())[a.method], "chosen"
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{a.method}_{tag}_s{a.seed}.json"
    if path.exists():
        print(f"exists, skipping: {path}")
        return
    x, y = load_mnist_train()
    res = run(a.method, cfg, a.seed, PermutedStream(x, y, a.seed), tasks=a.tasks, device=a.device,
              builder=build_x2, lesion_task=min(LESION_TASK, a.tasks - 1))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res))
    tmp.rename(path)
    print(f"{a.method} {tag} s{a.seed}: P={res['P']:.2f} R={res['R']:.2f} -> {path}")


if __name__ == "__main__":
    main()
