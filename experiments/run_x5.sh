#!/usr/bin/env bash
# x5-cnn-use-trace driver. Phases:
#   time     one CNN run and one MLP run (config 0, seed 0) to measure runtime; goes to OUT/timing
#   tune     phase 1: 12 arms x 16 configs x seed 0, on the MLP and the CNN (resumable)
#   select   chosen configs per network + best gate variant (x5_select.py)
#   confirm  phase 2: seeds 42-46; arms = baselines, sgd, ut_x1, ut_x1_shuf, best, best_shuf;
#            settings mlp/main, cnn/main, cnn/heldout (heldout: gates and baselines, no shuffles)
#   analyse  score the checks (x5_analyse.py)
# Env: PY, EXCCL_DATA, JOBS (parallel runs, default 3), NP_RUN_DIR (set by record.py run).
set -euo pipefail
cd "$(dirname "$0")/.."
export PY=${PY:-python3}
JOBS=${JOBS:-3}
export OUT=${NP_RUN_DIR:-outputs/x5}
phase=${1:-all}
ARMS="sgd ewc si upgd npc ut_x1 g_use_sum g_use_leak g_act_sum g_act_leak g_taylor_sum g_taylor_leak"
BASE="sgd ewc si upgd npc"

one() {  # net method config|chosen seed bench dir
  local cfgarg
  if [ "$3" = chosen ]; then cfgarg="--config-json $OUT/chosen_$1.json"; else cfgarg="--config-index $3"; fi
  "$PY" experiments/x5_run.py --net "$1" --method "$2" $cfgarg --seed "$4" --bench "$5" --out "$OUT/$6" \
    >> "$OUT/$6.log" 2>&1 || echo "FAILED $*" >> "$OUT/$6.log"
}
export -f one

mkdir -p "$OUT"
"$PY" -c "from exccl.streams import load_mnist_train; load_mnist_train(); from exccl.cifar_pairs import load_cifar100_train; load_cifar100_train()"

timing() {
  mkdir -p "$OUT/timing"
  one cnn sgd 0 0 main timing; one cnn ut_x1 0 0 main timing; one mlp ut_x1 0 0 main timing
  grep -h '"seconds"' -o "$OUT"/timing/*.json >/dev/null 2>&1 || true
  "$PY" - <<'EOF'
import json, glob, os
for f in sorted(glob.glob(os.environ["OUT"] + "/timing/*.json")):
    r = json.load(open(f)); print(os.path.basename(f), round(r["seconds"]), "s", "ACC", round(r["ACC"], 2))
EOF
}
tune() {
  mkdir -p "$OUT/tune"
  for net in cnn mlp; do for m in $ARMS; do for c in $(seq 0 15); do echo "$net $m $c 0 main tune"; done; done; done |
    xargs -P "$JOBS" -n 6 bash -c 'one "$@"' _
}
select_() { "$PY" experiments/x5_select.py --runs "$OUT/tune" --out "$OUT"; }
confirm() {
  mkdir -p "$OUT/confirm"
  best=$("$PY" -c "import json; print(json.load(open('$OUT/best_variant.json'))['best'])")
  gates=$(echo "ut_x1 $best" | tr ' ' '\n' | sort -u | tr '\n' ' ')
  {
    for s in 42 43 44 45 46; do
      for net in cnn mlp; do
        for m in $BASE $gates; do echo "$net $m chosen $s main confirm"; done
        for g in $gates; do echo "$net ${g}_shuf chosen $s main confirm"; done
      done
      for m in $BASE $gates; do echo "cnn $m chosen $s heldout confirm"; done
    done
  } | xargs -P "$JOBS" -n 6 bash -c 'one "$@"' _
}
analyse() { "$PY" experiments/x5_analyse.py --runs "$OUT/confirm" --best "$OUT/best_variant.json" --out "$OUT/results"; }

case "$phase" in
  time) timing ;;
  tune) tune ;;
  select) select_ ;;
  confirm) confirm ;;
  analyse) analyse ;;
  all) tune; select_; confirm; analyse ;;
  *) echo "unknown phase $phase" >&2; exit 2 ;;
esac
grep -c FAILED "$OUT"/*.log 2>/dev/null || true
