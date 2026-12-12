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
case "${PROJECT}" in
    /*) ;;
    *) PROJECT="${PWD}/${PROJECT}" ;;
esac
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT}/results/post_fix}"
CAMPAIGN_ID="${CAMPAIGN_ID:-forecast_preproc}"
: "${EXPECTED_ARTIFACTS:?Set EXPECTED_ARTIFACTS to the approved expected-path manifest}"
: "${REPORT_BUNDLE:?Set REPORT_BUNDLE to a new TAR path outside preserved inputs}"
case "${CAMPAIGN_ID}" in
    ""|"."|".."|*/*) echo "Invalid campaign path component" >&2; exit 1 ;;
esac
for variable in RESULTS_ROOT EXPECTED_ARTIFACTS REPORT_BUNDLE; do
    case "${!variable}" in
        /*) ;;
        *) printf -v "${variable}" '%s/%s' "${PROJECT}" "${!variable}" ;;
    esac
done
LITERAL_RESULTS_ROOT="${RESULTS_ROOT}"
PROJECT="$(realpath -e -- "${PROJECT}")"
SIF="${SIF:-${PROJECT}/offshore-dl-train.sif}"
if [[ -e "${REPORT_BUNDLE}" || -L "${REPORT_BUNDLE}" ]]; then
    echo "The report bundle destination must be new" >&2
    exit 1
fi
RESULTS_ROOT="$(realpath -e -- "${RESULTS_ROOT}")"
EXPECTED_ARTIFACTS="$(realpath -e -- "${EXPECTED_ARTIFACTS}")"
REPORT_BUNDLE="$(realpath -m -- "${REPORT_BUNDLE}")"
if [[ ! -f "${EXPECTED_ARTIFACTS}" || ! -d "$(dirname -- "${REPORT_BUNDLE}")" ]]; then
    echo "The manifest and report destination parent must exist" >&2
    exit 1
fi
case "${REPORT_BUNDLE}" in
    "${RESULTS_ROOT}"|"${RESULTS_ROOT}/"*)
        echo "The report bundle must be outside preserved inputs" >&2
        exit 1 ;;
esac
cd "${PROJECT}"

# Preserve the resolved source path: remapping to /app/results would erase
# approved legacy roots (or incorrectly grant them to unapproved inputs).
# Pass literal provenance separately; aliases need not be mounted or reachable.
CONTAINER_RESULTS_DIR="${RESULTS_ROOT}/${CAMPAIGN_ID}"
RESULTS_ROOT_PROVENANCE="${LITERAL_RESULTS_ROOT}/${CAMPAIGN_ID}"
if [[ "$(basename "${RESULTS_ROOT}")" == "${CAMPAIGN_ID}" ]]; then
    CONTAINER_RESULTS_DIR="${RESULTS_ROOT}"
    RESULTS_ROOT_PROVENANCE="${LITERAL_RESULTS_ROOT}"
fi

echo "=== Forecasting MASE postprocess ==="
echo "Node: $(hostname), Date: $(date)"
echo "Campaign: ${CAMPAIGN_ID}"
echo "Campaign results dir in container: ${CONTAINER_RESULTS_DIR}"

export SINGULARITYENV_PYTHONPATH="/app/scripts:/app/src${SINGULARITYENV_PYTHONPATH:+:${SINGULARITYENV_PYTHONPATH}}"

singularity exec \
    --no-home \
    --bind "${RESULTS_ROOT}:${RESULTS_ROOT}:ro" \
    --bind "${EXPECTED_ARTIFACTS}:/app/expected-artifacts.json:ro" \
    --bind "$(dirname -- "${REPORT_BUNDLE}"):/app/report-output" \
    --bind "${PROJECT}/src:/app/src:ro" \
    --bind "${PROJECT}/scripts:/app/scripts:ro" \
    --bind "${PROJECT}/configs:/app/configs:ro" \
    --bind "${PROJECT}/requirements:/app/requirements:ro" \
    --pwd /app \
    "${SIF}" \
    python scripts/aggregate_forecasting_results.py \
    --results-dir "${CONTAINER_RESULTS_DIR}" \
    --results-root-provenance "${RESULTS_ROOT_PROVENANCE}" \
    --expected-artifacts /app/expected-artifacts.json \
    --report-bundle "/app/report-output/$(basename -- "${REPORT_BUNDLE}")" \
    --pareto

echo "=== Forecasting MASE postprocess DONE: $(date) ==="
