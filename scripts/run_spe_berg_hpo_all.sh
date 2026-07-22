#!/bin/bash
# Run all 16 SPE BERG HPO studies sequentially
# Usage: bash scripts/run_spe_berg_hpo_all.sh [logfile]
# Output: results/hpo/spe_berg/{model}_{horizon}.json for all 16 combos

set -euo pipefail

LOGFILE="${1:-logs/spe_berg_hpo_all.log}"
mkdir -p "$(dirname "$LOGFILE")"
mkdir -p results/hpo/spe_berg

export MLFLOW_TRACKING_URI=mlruns

MODELS=(lstm deeponet patchtst tcn)
HORIZONS=(h7 h14 h30 h90)
N_TRIALS=30
DEVICE=cuda

claim_grade_result_paths() {
  local dataset="$1"
  shift
  PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" python -c '
import sys
from pathlib import Path
from offshore_dl.training.hpo_artifact_writer import existing_claim_grade_path
for raw_path in sys.argv[2:]:
    if existing_claim_grade_path(Path(raw_path), sys.argv[1]) is not None:
        print(raw_path)
' "$dataset" "$@"
}

has_claim_grade_result() {
  [ "$(claim_grade_result_paths "spe_berg" "$1")" = "$1" ]
}

EXPECTED_RESULTS=()
for model in "${MODELS[@]}"; do
  for h in "${HORIZONS[@]}"; do
    EXPECTED_RESULTS+=("results/hpo/spe_berg/${model}_${h}.json")
  done
done
declare -A CLAIM_GRADE_RESULTS=()
while IFS= read -r result_path; do
  CLAIM_GRADE_RESULTS["$result_path"]=1
done < <(claim_grade_result_paths "spe_berg" "${EXPECTED_RESULTS[@]}")

total=0
done_count=0
failed_count=0
FAILED_COMBOS=()

for model in "${MODELS[@]}"; do
  for h in "${HORIZONS[@]}"; do
    total=$((total + 1))
    out="results/hpo/spe_berg/${model}_${h}.json"
    
    if [ "${CLAIM_GRADE_RESULTS[$out]:-}" = "1" ]; then
      echo "$(date '+%Y-%m-%d %H:%M:%S') [SKIP] $model $h — claim-grade result already exists" | tee -a "$LOGFILE"
      done_count=$((done_count + 1))
      continue
    fi

    echo "$(date '+%Y-%m-%d %H:%M:%S') [START] $model $h (trial $total/16)" | tee -a "$LOGFILE"
    start_ts=$(date +%s)
    
    if MLFLOW_TRACKING_URI=mlruns python scripts/run_optuna_hpo.py \
        --dataset spe_berg \
        --models "$model" \
        --horizon "$h" \
        --n-trials $N_TRIALS \
        --device $DEVICE \
        >> "$LOGFILE" 2>&1 && has_claim_grade_result "$out"; then
      end_ts=$(date +%s)
      elapsed=$((end_ts - start_ts))
      echo "$(date '+%Y-%m-%d %H:%M:%S') [DONE] $model $h in ${elapsed}s" | tee -a "$LOGFILE"
      done_count=$((done_count + 1))
    else
      end_ts=$(date +%s)
      elapsed=$((end_ts - start_ts))
      echo "$(date '+%Y-%m-%d %H:%M:%S') [FAIL] $model $h after ${elapsed}s — no claim-grade result" | tee -a "$LOGFILE"
      FAILED_COMBOS+=("${model}_${h}")
      failed_count=$((failed_count + 1))
    fi
    
    echo "$(date '+%Y-%m-%d %H:%M:%S') [PROGRESS] done=$done_count failed=$failed_count remaining=$((16 - done_count - failed_count))" | tee -a "$LOGFILE"
  done
done

echo "" | tee -a "$LOGFILE"
echo "$(date '+%Y-%m-%d %H:%M:%S') === ALL RUNS COMPLETE ===" | tee -a "$LOGFILE"
echo "$(date '+%Y-%m-%d %H:%M:%S') done=$done_count failed=$failed_count" | tee -a "$LOGFILE"

# Final count
count=$(ls results/hpo/spe_berg/*.json 2>/dev/null | wc -l)
echo "$(date '+%Y-%m-%d %H:%M:%S') Total JSON files: $count" | tee -a "$LOGFILE"

if [ "$failed_count" -gt 0 ]; then
  echo "$(date '+%Y-%m-%d %H:%M:%S') FAILED: ${FAILED_COMBOS[*]}" | tee -a "$LOGFILE"
  exit 1
fi

if [ "$done_count" -eq "$total" ]; then
  echo "$(date '+%Y-%m-%d %H:%M:%S') PASS: $done_count claim-grade results" | tee -a "$LOGFILE"
  exit 0
else
  echo "$(date '+%Y-%m-%d %H:%M:%S') FAIL: only $done_count of $total claim-grade results" | tee -a "$LOGFILE"
  exit 1
fi
