#!/usr/bin/env bash
# HMARL-SOC journal experiment matrix — LHC ablation family.
# Runs each arm x each seed with train_fast.py on CPU, in parallel, keeping the Mac awake.
# Portable to bash 3.2 (macOS default). Measured on Apple M4: ~20 min/seed baseline, ~33 min/seed LHC.
#
# Usage:   ./run_matrix.sh
# Tune:    EPISODES=10000 SEEDS="42 1 2 3 4 5 6 7 8 9" PARALLEL=2 WORKERS=4 ./run_matrix.sh
# Results: checkpoints/matrix/<arm>_seed<seed>.csv  (+ .out logs)

set -uo pipefail
cd "$(dirname "$0")"
source ~/.venvs/hmarl/bin/activate 2>/dev/null || true
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"   # cap per-process threads so PARALLEL runs don't fight for cores

EPISODES="${EPISODES:-10000}"
SEEDS="${SEEDS:-42 1 2 3 4 5 6 7 8 9}"
PARALLEL="${PARALLEL:-3}"        # concurrent runs, HELD CONSTANT across all arms (contention affects
                                 # actor-learner staleness -> outcomes, so it must not vary per arm).
                                 # Measured: 2 LHC runs ~= 1.6 cores busy (learner/GIL-bound), so 3 fits a 10-core M4.
WORKERS="${WORKERS:-4}"
OUT="${OUT:-checkpoints/matrix}"
mkdir -p "$OUT"

# arm tag  |  extra train_fast args      (A0 = P1-fixed control, no LHC)
ARMS=(
  "A0_baseline|"
  "A1_lhc_attn|--lhc --comm-mode attn"
  "B1_meanpool|--lhc --comm-mode meanpool"
  "B2_no_hier|--lhc --comm-mode no_hier"
  "B3a_vertical|--lhc --comm-mode vertical_only"
  "B3b_lateral|--lhc --comm-mode lateral_only"
  "C1_detach_at|--lhc --comm-mode attn --comm-lambda-at 0.0"
  "C1b_at_lam02|--lhc --comm-mode attn --comm-lambda-at 0.2"
)

# keep the Mac awake for the whole matrix
caffeinate -dimsu -w $$ & CAFF=$!
PIDS=""   # space-separated TRAINING job PIDs (deliberately excludes caffeinate)

# throttle: block while >= $1 training jobs are still alive
throttle() {
  while :; do
    local live="" n=0 p
    for p in $PIDS; do
      if kill -0 "$p" 2>/dev/null; then live="$live $p"; n=$((n + 1)); fi
    done
    PIDS="$live"
    [ "$n" -lt "$1" ] && break
    sleep 5
  done
}

# build the flat job list — SEED-MAJOR (interleave arms across time) so slow drift
# over the run (thermal, contention as the queue drains) hits every arm equally,
# not one arm's whole seed-block. Each seed-wave is a mix of all arms.
JOBS=()
for s in $SEEDS; do
  for arm in "${ARMS[@]}"; do
    tag="${arm%%|*}"; extra="${arm#*|}"
    JOBS+=("$tag|$extra|$s")
  done
done
echo "matrix: ${#JOBS[@]} runs  |  arms=${#ARMS[@]}  |  seeds=($SEEDS)  |  parallel=$PARALLEL  |  episodes=$EPISODES"
echo "output: $OUT"
start=$(date +%s)

for job in "${JOBS[@]}"; do
  IFS='|' read -r tag extra seed <<< "$job"
  (
    echo "[start $(date +%H:%M:%S)] $tag seed=$seed"
    # shellcheck disable=SC2086
    python3 train_fast.py --episodes "$EPISODES" --seed "$seed" --workers "$WORKERS" --cpu \
        $extra --ablation-tag "$tag" --save-dir "$OUT" > "$OUT/${tag}_seed${seed}.out" 2>&1
    echo "[done  $(date +%H:%M:%S)] $tag seed=$seed"
  ) &
  PIDS="$PIDS $!"
  throttle "$PARALLEL"
done
# wait only for training jobs, then stop caffeinate (avoids the wait-on-caffeinate deadlock)
for p in $PIDS; do wait "$p" 2>/dev/null; done
kill "$CAFF" 2>/dev/null || true

echo "MATRIX COMPLETE in $(( ($(date +%s) - start) / 60 )) min  ->  $OUT"
echo
echo "Note: the 5 conference baselines (Rule-SOAR/Single-DRL/IQL/QMIX/MAPPO) are separate scripts."
echo "  Re-run them for 10 seeds too (P1 RO fix affects any MADDPG-based path):"
echo "  for s in $SEEDS; do"
echo "    python3 train_baselines.py --method rule_soar  --episodes $EPISODES --seed \$s"
echo "    python3 train_baselines.py --method single_drl --episodes $EPISODES --seed \$s"
echo "    python3 train_baselines.py --method iql        --episodes $EPISODES --seed \$s"
echo "    python3 train_baselines.py --method mappo      --episodes $EPISODES --seed \$s"
echo "    python3 train_qmix.py      --episodes $EPISODES --seed \$s"
echo "  done"
