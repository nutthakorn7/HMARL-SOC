#!/usr/bin/env bash
# Final analysis for the HMARL-SOC LHC ablation matrix. Run AFTER training completes.
#   ssh macmini 'cd hmarl-soc-code && ./run_analysis.sh 2>&1 | tee analysis_report.txt'
# Fixed-eval is the CLEAN, low-variance comparison (esp. FPR); training-window is a cross-check.
set -uo pipefail
cd "$(dirname "$0")"
source ~/.venvs/hmarl/bin/activate 2>/dev/null || true
OUT="${OUT:-checkpoints/matrix}"
N_EVAL="${N_EVAL:-200}"

nfin=$(for f in "$OUT"/train_*.csv; do [ -f "$f" ] && [ "$(wc -l < "$f")" -ge 10001 ] && echo x; done 2>/dev/null | wc -l | tr -d ' ')
nckpt=$(ls "$OUT"/checkpoint_*_final.pt 2>/dev/null | wc -l | tr -d ' ')
echo "############ HMARL-SOC LHC matrix analysis ############"
echo "finished train runs (10001 rows): $nfin/80   |   final checkpoints: $nckpt"
echo

echo "### 1. FIXED-EVAL (greedy, common $N_EVAL episodes across all checkpoints) ###"
EVAL_THREADS="${EVAL_THREADS:-6}" python3 eval_checkpoint.py --ckpt-dir "$OUT" --sub final \
    --n-eval "$N_EVAL" --eval-base 100000 --out "$OUT/eval_results.csv"
echo

echo "### 2. STATS on FIXED-EVAL  (median[IQR] + unpaired Mann-Whitney U) ###"
python3 analyze_stats.py --mode eval --in "$OUT/eval_results.csv"
echo

echo "### 3. STATS on TRAINING trailing-window (cross-check; includes collapses) ###"
python3 analyze_stats.py --mode train --dir "$OUT"
echo

echo "### 4. Means table + per-arm collapse rate ###"
python3 ~/analyze_matrix.py "$OUT" 2>/dev/null || python3 analyze_matrix.py "$OUT"
echo
python3 ~/collapse_check.py "$OUT" 2>/dev/null || python3 collapse_check.py "$OUT"
echo "############ done ############"
