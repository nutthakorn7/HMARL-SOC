#!/usr/bin/env bash
# Push-button CAGE fixed-eval: parallel stochastic (or greedy) eval of all checkpoints on a COMMON
# episode set, merge, and analyze (median[IQR] + Mann-Whitney vs no-comm). Run after the matrix.
#   CKDIR=checkpoints/cage_matrix2 MODE=stoch NEVAL=30 N=8 ./cage_run_eval.sh
set -uo pipefail
cd "$(dirname "$0")"
CKDIR="${CKDIR:-checkpoints/cage_matrix2}"
NEVAL="${NEVAL:-30}"; N="${N:-8}"; MODE="${MODE:-stoch}"
export TORCH_THREADS=1
export PYTHONPATH="$HOME/hmarl-soc-code/cyborg_cage4:${PYTHONPATH:-}"
PY="$HOME/.venvs/cage/bin/python"
[ "$MODE" = "stoch" ] && SFLAG="--stochastic" || SFLAG=""

rm -f "$CKDIR"/eval_${MODE}_shard*.csv
echo "### fixed-eval ($MODE): N=$N shards, n_eval=$NEVAL common episodes, $(date) ###"
for i in $(seq 0 $((N - 1))); do
  "$PY" cage_eval.py --ckpt-dir "$CKDIR" --n-eval "$NEVAL" $SFLAG --shard "$i/$N" \
      --out "$CKDIR/eval_${MODE}_shard$i.csv" > "/tmp/ceval_$i.log" 2>&1 &
done
wait
first=$(ls "$CKDIR"/eval_${MODE}_shard*.csv 2>/dev/null | head -1)
head -1 "$first" > "$CKDIR/eval_${MODE}.csv"
for f in "$CKDIR"/eval_${MODE}_shard*.csv; do tail -n +2 "$f" >> "$CKDIR/eval_${MODE}.csv"; done
echo
"$PY" cage_analyze.py --eval "$CKDIR/eval_${MODE}.csv"
