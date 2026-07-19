#!/usr/bin/env bash
# CAGE-4 LHC ablation matrix. Each run = one (comm-mode, seed); threads=1 so many run in parallel.
# Usage:  UPDATES=40 SEEDS="42 1 2" PARALLEL=6 ./cage_matrix.sh
set -uo pipefail
cd "$(dirname "$0")"
UPDATES="${UPDATES:-40}"; ROLLOUT="${ROLLOUT:-2000}"
SEEDS="${SEEDS:-42 1 2}"; PARALLEL="${PARALLEL:-6}"
OUT="${OUT:-checkpoints/cage_matrix}"; mkdir -p "$OUT"
export TORCH_THREADS=1
export PYTHONPATH="$HOME/hmarl-soc-code/cyborg_cage4:${PYTHONPATH:-}"
PY="$HOME/.venvs/cage/bin/python"

IFS=' ' read -r -a ARMS <<< "${ARMS_OVERRIDE:-none attn no_hier vertical_only lateral_only meanpool}"

caffeinate -dimsu -w $$ & CAFF=$!
PIDS=""
throttle() {
  while :; do
    local live="" n=0 p
    for p in $PIDS; do kill -0 "$p" 2>/dev/null && { live="$live $p"; n=$((n + 1)); }; done
    PIDS="$live"; [ "$n" -lt "$1" ] && break; sleep 5
  done
}

# seed-major (interleave arms across time)
JOBS=()
for s in $SEEDS; do for arm in "${ARMS[@]}"; do JOBS+=("$arm|$s"); done; done
echo "cage matrix: ${#JOBS[@]} runs | arms=${#ARMS[@]} | seeds=($SEEDS) | parallel=$PARALLEL | updates=$UPDATES"
echo "output: $OUT"; start=$(date +%s)

for job in "${JOBS[@]}"; do
  IFS='|' read -r arm seed <<< "$job"
  (
    echo "[start $(date +%H:%M:%S)] $arm seed=$seed"
    "$PY" cage_mappo.py --comm-mode "$arm" --updates "$UPDATES" --rollout "$ROLLOUT" \
        --seed "$seed" --save-dir "$OUT" --log-every 5 > "$OUT/${arm}_seed${seed}.out" 2>&1
    echo "[done  $(date +%H:%M:%S)] $arm seed=$seed"
  ) &
  PIDS="$PIDS $!"
  throttle "$PARALLEL"
done
for p in $PIDS; do wait "$p" 2>/dev/null; done
kill "$CAFF" 2>/dev/null || true
echo "CAGE MATRIX COMPLETE in $(( ($(date +%s) - start) / 60 )) min -> $OUT"
