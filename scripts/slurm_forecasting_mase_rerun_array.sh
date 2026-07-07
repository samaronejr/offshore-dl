#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=48:00:00

# Run one forecasting MASE-repair rerun slice from a TSV manifest.
# Submit example:
#   sbatch --array=0-307%6 scripts/slurm_forecasting_mase_rerun_array.sh logs/forecasting_mase_manifest.tsv

set -euo pipefail

MANIFEST="${1:?Usage: slurm_forecasting_mase_rerun_array.sh <manifest.tsv>}"
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
JOB_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}"
PYTHON="${PYTHON:-python3}"
PROJECT="${PROJECT:-${HOME}/offshore-dl}"
SIF="${SIF:-${PROJECT}/offshore-dl-train.sif}"
LOG_DIR="${LOG_DIR:-${PROJECT}/logs}"
RESULTS_ROOT="${RESULTS_ROOT:-${PROJECT}/results/post_fix}"
case "${RESULTS_ROOT}" in
    /*) ;;
    *) RESULTS_ROOT="${PROJECT}/${RESULTS_ROOT}" ;;
esac

mkdir -p "${LOG_DIR}" "${RESULTS_ROOT}"
exec >"${LOG_DIR}/forecasting_mase_${JOB_ID}_${TASK_ID}.out" \
     2>"${LOG_DIR}/forecasting_mase_${JOB_ID}_${TASK_ID}.err"

cd "${PROJECT}"

if ! command -v "${PYTHON}" >/dev/null 2>&1; then
    echo "ERROR: Python interpreter '${PYTHON}' not found on host for manifest parsing" >&2
    exit 2
fi

if ! LINE=$("${PYTHON}" - "${MANIFEST}" "${TASK_ID}" <<'PY'
import csv
import sys

manifest = sys.argv[1]
task_id = int(sys.argv[2])
fieldnames = [
    "dataset",
    "model",
    "horizon",
    "modes",
    "wells",
    "campaign_id",
    "preprocessing_profile",
    "evaluation_track",
    "results_root",
    "resource_hint",
]
with open(manifest, newline="") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for idx, row in enumerate(reader):
        if idx == task_id:
            print("\037".join((row.get(name) or "") for name in fieldnames))
            break
    else:
        sys.exit(42)
PY
); then
    echo "ERROR: SLURM_ARRAY_TASK_ID=${TASK_ID} outside manifest ${MANIFEST}" >&2
    exit 42
fi
IFS=$'\037' read -r DATASET MODEL HORIZON MODES WELLS CAMPAIGN_ID PREPROCESSING_PROFILE EVALUATION_TRACK ROW_RESULTS_ROOT RESOURCE_HINT <<<"${LINE}"

CAMPAIGN_ID="${CAMPAIGN_ID:-}"
PREPROCESSING_PROFILE="${PREPROCESSING_PROFILE:-}"
EVALUATION_TRACK="${EVALUATION_TRACK:-all_period}"
RESOURCE_HINT="${RESOURCE_HINT:-gpu}"
if [[ -n "${ROW_RESULTS_ROOT:-}" ]]; then
    RESULTS_ROOT="${ROW_RESULTS_ROOT}"
    case "${RESULTS_ROOT}" in
        /*) ;;
        *) RESULTS_ROOT="${PROJECT}/${RESULTS_ROOT}" ;;
    esac
    mkdir -p "${RESULTS_ROOT}"
fi

case "${DATASET}" in
    ganymede)       SCRIPT="scripts/run_production_ganymede.py" ;;
    spe_berg)       SCRIPT="scripts/run_production_spe_berg.py" ;;
    volve)          SCRIPT="scripts/run_production_volve.py" ;;
    inner_mongolia) SCRIPT="scripts/run_production_inner_mongolia.py" ;;
    *)
        echo "ERROR: Unknown dataset '${DATASET}'" >&2
        exit 2
        ;;
esac

CMD=(
    python "${SCRIPT}"
    --device cuda
    --no-mlflow
    --models "${MODEL}"
    --horizons "${HORIZON}"
    --results-dir /app/results
)

if [[ -n "${CAMPAIGN_ID}" ]]; then
    CMD+=(--campaign-id "${CAMPAIGN_ID}")
fi
if [[ -n "${PREPROCESSING_PROFILE}" ]]; then
    CMD+=(--preprocessing-profile "${PREPROCESSING_PROFILE}")
fi
if [[ -n "${EVALUATION_TRACK}" ]]; then
    CMD+=(--evaluation-track "${EVALUATION_TRACK}")
fi

IFS=',' read -ra MODE_LIST <<<"${MODES}"
if [[ ${#MODE_LIST[@]} -gt 0 && -n "${MODE_LIST[0]}" ]]; then
    CMD+=(--modes "${MODE_LIST[@]}")
fi

IFS=',' read -ra WELL_LIST <<<"${WELLS}"
if [[ ${#WELL_LIST[@]} -gt 0 && -n "${WELL_LIST[0]}" ]]; then
    CMD+=(--wells "${WELL_LIST[@]}")
fi

export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-file:/tmp/mlruns-${USER}}"
export OFFSHORE_DL_RESULTS_DIR="${OFFSHORE_DL_RESULTS_DIR:-/app/results}"
# Production entrypoints import shared helpers from /app/scripts and the
# checked-out package from /app/src. Some Singularity/Python combinations do
# not preserve both paths automatically when launched from Slurm, so make the
# container import path explicit.
export SINGULARITYENV_PYTHONPATH="/app/scripts:/app/src${SINGULARITYENV_PYTHONPATH:+:${SINGULARITYENV_PYTHONPATH}}"

printf '=== Forecasting MASE rerun slice ===\n'
printf 'Job: %s task %s\n' "${JOB_ID}" "${TASK_ID}"
printf 'Node: %s\n' "$(hostname)"
printf 'Date: %s\n' "$(date)"
printf 'Dataset=%s Model=%s Horizon=%s Modes=%s Wells=%s Campaign=%s Profile=%s Track=%s Results=%s Resource=%s\n' \
    "${DATASET}" "${MODEL}" "${HORIZON}" "${MODES}" "${WELLS:-<none>}" \
    "${CAMPAIGN_ID:-<legacy>}" "${PREPROCESSING_PROFILE:-<none>}" \
    "${EVALUATION_TRACK}" "${RESULTS_ROOT}" "${RESOURCE_HINT}"
if ! nvidia-smi -L; then
    echo "ERROR: GPU resource is not usable on $(hostname); nvidia-smi failed" >&2
    exit 70
fi
printf 'Command: %q ' "${CMD[@]}"; printf '\n'
if [[ "${DRY_RUN:-0}" == "1" || "${DRY_RUN:-0}" == "true" ]]; then
    printf 'DRY_RUN=1; skipping singularity execution.\n'
    exit 0
fi

singularity exec --nv \
    --no-home \
    --bind "${PROJECT}/data:/app/data" \
    --bind "${RESULTS_ROOT}:/app/results" \
    --bind "${PROJECT}/reports:/app/reports" \
    --bind "${PROJECT}/src:/app/src" \
    --bind "${PROJECT}/scripts:/app/scripts" \
    --bind "${PROJECT}/configs:/app/configs" \
    --bind "${HOME}/.cache/huggingface:/app/.cache/huggingface" \
    --pwd /app \
    "${SIF}" \
    "${CMD[@]}"

if [[ -n "${CAMPAIGN_ID}" && -n "${PREPROCESSING_PROFILE}" && -n "${EVALUATION_TRACK}" \
      && ${#MODE_LIST[@]} -eq 1 && -n "${MODE_LIST[0]}" && -z "${WELLS}" ]]; then
    EXPECTED_RESULT="${RESULTS_ROOT}/${CAMPAIGN_ID}/${PREPROCESSING_PROFILE}/${EVALUATION_TRACK}/${MODEL}/${DATASET}_h${HORIZON}_${MODE_LIST[0]}.json"
    if [[ ! -s "${EXPECTED_RESULT}" ]]; then
        echo "ERROR: Expected result artifact missing after run: ${EXPECTED_RESULT}" >&2
        exit 71
    fi
fi

printf '=== DONE %s ===\n' "$(date)"
