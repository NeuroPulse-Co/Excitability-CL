#!/usr/bin/env bash
# x1 Part B driver (CIFAR-100 superclass pairs). Phases:
#   tune     40 configs x 5 methods x tuning seeds 0,1 x 8 pairs (resumable)
#   select   mean (first-after + second)/2 over the 16 pair-seed runs
#   confirm  selected configs + exc_no_boost + exc_random_boost, seeds 42-46, 8 pairs, with scratch runs
#   analyse  score B1, B2
#   all      tune -> select -> confirm -> analyse
# Env: PY, EXCCL_CIFAR100 (dir containing cifar-100-python), JOBS (default 3), NP_RUN_DIR.
set -euo pipefail
cd "$(dirname "$0")/.."
export PY=${PY:-python3}
JOBS=${JOBS:-3}
export OUT=${NP_RUN_DIR:-outputs/x1b}
phase=${1:-all}
METHODS="sgd ewc upgd hat exc"
ABLATIONS="exc_no_boost exc_random_boost"

one_tune() {  # method config seed pair
  "$PY" experiments/x1_link.py --method "$1" --config-index "$2" --seed "$3" --pair "$4" --out "$OUT/tune" \
    >> "$OUT/tune.log" 2>&1 || echo "FAILED tune $*" >> "$OUT/tune.log"
}
one_confirm() {  # method seed pair
  "$PY" experiments/x1_link.py --method "$1" --config-json "$OUT/chosen.json" --seed "$2" --pair "$3" --scratch \
    --out "$OUT/confirm" >> "$OUT/confirm.log" 2>&1 || echo "FAILED confirm $*" >> "$OUT/confirm.log"
}
export -f one_tune one_confirm
mkdir -p "$OUT"
"$PY" -c "from exccl.cifar_pairs import load_cifar100_train; load_cifar100_train()"

tune() {
  mkdir -p "$OUT/tune"
  for m in $METHODS; do for c in $(seq 0 39); do for s in 0 1; do for p in $(seq 0 7); do
    echo "$m $c $s $p"; done; done; done; done | xargs -P "$JOBS" -n 4 bash -c 'one_tune "$@"' _
}
select_() { "$PY" experiments/x1b_select.py --runs "$OUT/tune" --out "$OUT/chosen.json"; }
confirm() {
  mkdir -p "$OUT/confirm"
  for m in $METHODS $ABLATIONS; do for s in 42 43 44 45 46; do for p in $(seq 0 7); do
    echo "$m $s $p"; done; done; done | xargs -P "$JOBS" -n 3 bash -c 'one_confirm "$@"' _
}
analyse() { "$PY" experiments/x1b_analyse.py --runs "$OUT/confirm" --out "$OUT/results"; }

case "$phase" in
  tune) tune ;;
  select) select_ ;;
  confirm) confirm ;;
  analyse) analyse ;;
  all) tune; select_; confirm; analyse ;;
  *) echo "unknown phase $phase" >&2; exit 2 ;;
esac
grep -c FAILED "$OUT"/*.log 2>/dev/null || true
