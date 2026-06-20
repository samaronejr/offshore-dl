#!/bin/bash
#SBATCH --job-name=forecast-mase-post
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/forecasting_mase_post_%j.out
#SBATCH --error=logs/forecasting_mase_post_%j.err

set -euo pipefail

PROJECT="${PROJECT:-${HOME}/offshore-dl}"
SIF="${SIF:-${PROJECT}/offshore-dl-train.sif}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT}/results/post_fix}"
CAMPAIGN_ID="${CAMPAIGN_ID:-forecast_preproc}"
case "${RESULTS_ROOT}" in
    /*) ;;
    *) RESULTS_ROOT="${PROJECT}/${RESULTS_ROOT}" ;;
esac
cd "${PROJECT}"

mkdir -p logs reports "${RESULTS_ROOT}" "reports/${CAMPAIGN_ID}"
CONTAINER_RESULTS_DIR="/app/results/${CAMPAIGN_ID}"
if [[ "$(basename "${RESULTS_ROOT}")" == "${CAMPAIGN_ID}" ]]; then
    CONTAINER_RESULTS_DIR="/app/results"
fi

echo "=== Forecasting MASE postprocess ==="
echo "Node: $(hostname), Date: $(date)"
echo "Campaign: ${CAMPAIGN_ID}"
echo "Campaign results dir in container: ${CONTAINER_RESULTS_DIR}"

export SINGULARITYENV_PYTHONPATH="/app/scripts:/app/src${SINGULARITYENV_PYTHONPATH:+:${SINGULARITYENV_PYTHONPATH}}"

singularity exec \
    --no-home \
    --bind "${PROJECT}/data:/app/data" \
    --bind "${RESULTS_ROOT}:/app/results" \
    --bind "${PROJECT}/reports:/app/reports" \
    --bind "${PROJECT}/src:/app/src" \
    --bind "${PROJECT}/scripts:/app/scripts" \
    --bind "${PROJECT}/configs:/app/configs" \
    --pwd /app \
    "${SIF}" \
    bash -lc 'OFFSHORE_DL_RESULTS_DIR="'"${CONTAINER_RESULTS_DIR}"'" python scripts/aggregate_forecasting_results.py --results-dir "'"${CONTAINER_RESULTS_DIR}"'" --reports-dir /app/reports/'"${CAMPAIGN_ID}"' && python -m offshore_dl.analysis.forecasting_pareto --input "'"${CONTAINER_RESULTS_DIR}"'"/forecasting_summary.csv --output /app/reports/'"${CAMPAIGN_ID}"'/forecasting_pareto_summary.csv --campaign-id "'"${CAMPAIGN_ID}"'" && python -m offshore_dl.analysis.forecasting_audit --results-dir "'"${CONTAINER_RESULTS_DIR}"'" --output-dir /app/reports/'"${CAMPAIGN_ID}"'/forecasting_performance_audit'

echo "=== Forecasting MASE postprocess DONE: $(date) ==="
