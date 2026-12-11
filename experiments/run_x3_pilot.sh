#!/usr/bin/env bash
# x3 pilot: forgetting under plain sequential full fine-tuning (no lesions, no importance measures).
# Order O1, seed 0, three learning rates. Run from the repo root with the LM venv.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # the GPU is shared with another project
PY=${PY_LM:-.venv-lm/bin/python}
OUT=${NP_RUN_DIR:-outputs/x3_pilot}
for lr in 1e-5 3e-5 1e-4; do
  "$PY" experiments/x3_pilot.py --order O1 --lr "$lr" --seed 0 --out "$OUT"
done
