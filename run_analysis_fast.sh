#!/usr/bin/env bash
# Parallel fixed-eval + stats. Uses the now-idle cores (training done): N shards of
# checkpoints eval'd concurrently, then merged and analyzed. Writes analysis_report.txt.
set -uo pipefail
cd "$(dirname "$0")"
source ~/.venvs/hmarl/bin/activate 2>/dev/null || true
OUT="${OUT:-checkpoints/matrix}"
N="${N:-8}"
N_EVAL="${N_EVAL:-200}"
STOCH="${STOCH:-}"                                    # non-empty -> stochastic (sample SC+TH)
if [ -n "$STOCH" ]; then SFLAG="--stochastic"; TAG="stoch"; else SFLAG=""; TAG="greedy"; fi
EVALCSV="${EVALCSV:-$OUT/eval_results_$TAG.csv}"
REPORT="${REPORT:-analysis_report_$TAG.txt}"
DONEFLAG="${DONEFLAG:-/tmp/analysis_${TAG}_done}"

rm -f "$OUT"/eval_shard*.csv "$DONEFLAG"
echo "### parallel fixed-eval ($TAG): N=$N shards, n_eval=$N_EVAL, started $(date) ###"
for i in $(seq 0 $((N-1))); do
  EVAL_THREADS=1 python3 eval_checkpoint.py --ckpt-dir "$OUT" --sub final \
    --n-eval "$N_EVAL" --eval-base 100000 --shard "$i/$N" $SFLAG \
    --out "$OUT/eval_shard$i.csv" > "/tmp/shard$i.log" 2>&1 &
done
wait
# merge shards (header once)
first=$(ls "$OUT"/eval_shard*.csv 2>/dev/null | head -1)
head -1 "$first" > "$EVALCSV"
for f in "$OUT"/eval_shard*.csv; do tail -n +2 "$f" >> "$EVALCSV"; done
nrows=$(( $(wc -l < "$EVALCSV") - 1 ))

{
  echo "############ HMARL-SOC LHC matrix — FIXED-EVAL ($TAG) ($(date)) ############"
  echo "checkpoints: $nrows/80   |   n_eval=$N_EVAL common episodes each   |   mode=$TAG"
  echo
  echo "### STATS on FIXED-EVAL ($TAG; median[IQR] + Mann-Whitney U) ###"
  python3 analyze_stats.py --mode eval --in "$EVALCSV"
} > "$REPORT" 2>&1
echo "DONE $(date)" > "$DONEFLAG"
echo "wrote $REPORT ($nrows eval rows, mode=$TAG)"
