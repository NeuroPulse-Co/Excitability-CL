#!/usr/bin/env bash
# x3-lm-forgetting: 3 orders x 3 seeds of sequential fine-tuning with task maps, lesions, change and probes,
# then the pre-registered checks M, P1, P2. Learning rate 1e-5 by the locked rule (pilot extension:
# mean forgetting at 1e-5 was 14.2 in O2 and 7.7 in O3, both at least 5). Run from the repo root.
#
# The GPU is shared with another project whose memory use grows over time, so a run can fail with an
# out-of-memory error. Runs that already wrote their results are skipped, and a failed run is retried
# after a pause (up to RETRIES times). Each run is seeded, so a retry repeats the same experiment.
set -uo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_LM:-.venv-lm/bin/python}
OUT=${NP_RUN_DIR:-outputs/x3}
RETRIES=${RETRIES:-6}
PAUSE=${PAUSE:-600}
failed=0
for o in O1 O2 O3; do
  for s in 0 1 2; do
    tag="${o}_s${s}"
    for attempt in $(seq 1 "$RETRIES"); do
      [ -f "$OUT/x3_${tag}.json" ] && break
      echo "[run_x3] $tag attempt $attempt ($(date +%H:%M))"
      "$PY" experiments/x3_maps.py --order "$o" --seed "$s" --lr 1e-5 --out "$OUT" && break
      echo "[run_x3] $tag failed (attempt $attempt); waiting ${PAUSE}s"
      sleep "$PAUSE"
    done
    [ -f "$OUT/x3_${tag}.json" ] || { echo "[run_x3] $tag gave up after $RETRIES attempts"; failed=1; }
  done
done
[ "$failed" -eq 0 ] || exit 1
"$PY" experiments/x3_analyse.py --runs "$OUT"
