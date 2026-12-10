#!/usr/bin/env bash
# x2-unit-cascade driver. Phases:
#   tune     40 configs x 8 arms x tuning seeds 0,1   (resumable: finished runs are skipped)
#   select   pick each method's config by mean (P+R)/2 on the tuning seeds
#   confirm  selected configs + EXC ablations, seeds 42-46
#   analyse  score C1-C4
#   all      tune -> select -> confirm -> analyse
# Env: PY (python with torch), EXCCL_DATA (MNIST root), JOBS (parallel runs, default 4),
#      NP_RUN_DIR (set by record.py run; outputs go there).
set -euo pipefail
cd "$(dirname "$0")/.."
export PY=${PY:-python3}
JOBS=${JOBS:-4}
export OUT=${NP_RUN_DIR:-outputs/x2}
phase=${1:-all}
METHODS="exc_cascade exc_exp exc_nodecay npc weight_cascade sgd ewc upgd"
ABLATIONS=""

one_tune() {  # method config seed
  "$PY" experiments/x2_stream.py --method "$1" --config-index "$2" --seed "$3" --out "$OUT/tune" \
    >> "$OUT/tune.log" 2>&1 || echo "FAILED tune $*" >> "$OUT/tune.log"
}
one_confirm() {  # method seed
  "$PY" experiments/x2_stream.py --method "$1" --config-json "$OUT/chosen.json" --seed "$2" --out "$OUT/confirm" \
    >> "$OUT/confirm.log" 2>&1 || echo "FAILED confirm $*" >> "$OUT/confirm.log"
}
export -f one_tune one_confirm

mkdir -p "$OUT"
"$PY" -c "from exccl.streams import load_mnist_train; load_mnist_train()"  # download once, before parallel jobs

tune() {
  mkdir -p "$OUT/tune"
  for m in $METHODS; do for c in $(seq 0 39); do for s in 0 1; do echo "$m $c $s"; done; done; done |
    xargs -P "$JOBS" -n 3 bash -c 'one_tune "$@"' _
}
select_() { "$PY" experiments/x1_select.py --runs "$OUT/tune" --out "$OUT/chosen.json"; }
confirm() {
  mkdir -p "$OUT/confirm"
  for m in $METHODS $ABLATIONS; do for s in 42 43 44 45 46; do echo "$m $s"; done; done |
    xargs -P "$JOBS" -n 2 bash -c 'one_confirm "$@"' _
}
analyse() { "$PY" experiments/x2_analyse.py --runs "$OUT/confirm" --out "$OUT/results"; }

case "$phase" in
  tune) tune ;;
  select) select_ ;;
  confirm) confirm ;;
  analyse) analyse ;;
  all) tune; select_; confirm; analyse ;;
  *) echo "unknown phase $phase" >&2; exit 2 ;;
esac
grep -c FAILED "$OUT"/*.log 2>/dev/null || true
