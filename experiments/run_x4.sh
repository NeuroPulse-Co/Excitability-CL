#!/usr/bin/env bash
# x4-use-maps: maps from three disjoint Pile samples, per-layer lesions, then the pre-registered checks.
# Run from the repo root with the LM venv.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # the GPU is shared with another project
PY=${PY_LM:-.venv-lm/bin/python}
OUT=${NP_RUN_DIR:-outputs/x4}
"$PY" experiments/x4_maps.py --out "$OUT"
"$PY" experiments/x4_analyse.py --runs "$OUT"
