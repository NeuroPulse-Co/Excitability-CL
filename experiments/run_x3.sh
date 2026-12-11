#!/usr/bin/env bash
# x3-lm-forgetting: 3 orders x 3 seeds of sequential fine-tuning with task maps, lesions, change and probes,
# then the pre-registered checks M, P1, P2. Learning rate 1e-5 by the locked rule (pilot extension:
# mean forgetting at 1e-5 was 14.2 in O2 and 7.7 in O3, both at least 5). Run from the repo root.
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # the GPU is shared with another project
PY=${PY_LM:-.venv-lm/bin/python}
OUT=${NP_RUN_DIR:-outputs/x3}
for o in O1 O2 O3; do
  for s in 0 1 2; do
    "$PY" experiments/x3_maps.py --order "$o" --seed "$s" --lr 1e-5 --out "$OUT"
  done
done
"$PY" experiments/x3_analyse.py --runs "$OUT"
