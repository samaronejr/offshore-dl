#!/bin/bash
#SBATCH --account=hubdigital_coppe
#SBATCH --partition=lncc-cpu_amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120000M
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --job-name=rf-3w-cpu
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#
# Single-job random_forest Stage-1 HPO on lncc-cpu_amd (CPU-bound, sklearn).
# Runs the governed --stage1-claim path: --stage1-segmented rejects non-neural
# models (run_optuna_hpo.py:3449), so RF cannot be segmented; --stage1-claim is
# the non-segmented governed equivalent (the segmented driver sets
# stage1_claim=True internally). It enforces n-trials=30, trial-folds=5,
# final-eval, single model, immutable SQLite storage, and produces the full
# new-schema result: hpo.best_params (all sampled params), cv_aggregate with
# per-metric _std, cv_fold_results, test_metrics, split_metadata.
#
# Required env: PROJECT (checkout), DATASET (fingerprint dir), SIF, CAMPAIGN_ID,
# RUN_DIR (writable campaign run dir; results + optuna + mlruns live under it).
set -euo pipefail

PROJECT="${PROJECT:?PROJECT required}"
DATASET="${DATASET:?DATASET required}"
SIF="${SIF:?SIF required}"
CAMPAIGN_ID="${CAMPAIGN_ID:?CAMPAIGN_ID required}"
RUN_DIR="${RUN_DIR:?RUN_DIR required}"
N_TRIALS="${N_TRIALS:-30}"
DEVICE=cpu

CONTAINER_PROJECT=/workspace/offshore-dl
CONTAINER_RUN=/run/offshore-dl-campaign
CONTAINER_OUT="${CONTAINER_RUN}/results/hpo"
CONTAINER_STORAGE="${CONTAINER_RUN}/optuna"

mkdir -p "${RUN_DIR}"

echo "================================================================="
echo "3W random_forest HPO (CPU, --stage1-claim, new schema)"
echo "  campaign: ${CAMPAIGN_ID}"
echo "  job:      ${SLURM_JOB_ID:-manual}"
echo "  node:     $(hostname)"
echo "  start:    $(date -Is)"
echo "  project:  ${PROJECT}"
echo "  run_dir:  ${RUN_DIR}"
echo "  device:   ${DEVICE}  trials: ${N_TRIALS}"
echo "================================================================="

singularity exec --no-home --cleanenv \
    --bind "${PROJECT}:${CONTAINER_PROJECT}:ro" \
    --bind "${DATASET}:${CONTAINER_PROJECT}/data/processed/3w:ro" \
    --bind "${RUN_DIR}:${CONTAINER_RUN}" \
    --pwd "${CONTAINER_PROJECT}" "${SIF}" \
    env \
    GIT_DIR="${CONTAINER_PROJECT}/.git" GIT_WORK_TREE="${CONTAINER_PROJECT}" \
    GIT_OPTIONAL_LOCKS=0 PYTHONPATH="${CONTAINER_PROJECT}/src" \
    PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 \
    MLFLOW_TRACKING_URI="file:${CONTAINER_RUN}/mlruns" \
    HPO_STORAGE_DIR="${CONTAINER_STORAGE}" \
    XDG_CACHE_HOME="${CONTAINER_RUN}/cache" TMPDIR="${CONTAINER_RUN}/tmp" \
    HOME="${CONTAINER_RUN}/home" \
    OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}" \
    python -B scripts/run_optuna_hpo.py \
        --dataset 3w \
        --models random_forest \
        --stage1-claim \
        --n-trials "${N_TRIALS}" \
        --trial-folds 5 \
        --final-eval \
        --device "${DEVICE}" \
        --campaign-id "${CAMPAIGN_ID}" \
        --output-dir "${CONTAINER_OUT}" \
        --storage-dir "${CONTAINER_STORAGE}" \
        --no-summary

echo "================================================================="
echo "3W random_forest HPO done  end: $(date -Is)"
echo "  result: ${RUN_DIR}/results/hpo/3w/${CAMPAIGN_ID}/random_forest.json"
echo "================================================================="
