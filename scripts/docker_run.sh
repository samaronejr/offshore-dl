#!/usr/bin/env bash
# Convenience wrapper for running commands inside the offshore-dl Docker container.
#
# Usage:
#   scripts/docker_run.sh pytest tests/ --tb=short
#   scripts/docker_run.sh python -m offshore_dl.run_experiment --model lstm --dataset cdf --device cuda
#   scripts/docker_run.sh bash    # interactive shell
#
# GPU is enabled by default (--gpus all). Set NO_GPU=1 to disable.
# Data and results are volume-mounted from the host.

set -euo pipefail

IMAGE="${OFFSHORE_DL_IMAGE:-offshore-dl:train}"
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# GPU flag
GPU_FLAG="--gpus all"
if [ "${NO_GPU:-0}" = "1" ]; then
    GPU_FLAG=""
fi

# Volume mounts: data (read-only), results + mlruns + reports (read-write)
MOUNTS=(
    -v "${PROJECT_ROOT}/data:/app/data:ro"
    -v "${PROJECT_ROOT}/results:/app/results"
    -v "${PROJECT_ROOT}/mlruns:/app/mlruns"
    -v "${PROJECT_ROOT}/reports:/app/reports"
)

# HuggingFace cache (persist across runs)
HF_CACHE="${PROJECT_ROOT}/.cache/huggingface"
mkdir -p "${HF_CACHE}"
MOUNTS+=(-v "${HF_CACHE}:/app/.cache/huggingface")

# If no args, drop into bash
if [ $# -eq 0 ]; then
    set -- bash
fi

exec docker run --rm -it \
    ${GPU_FLAG} \
    "${MOUNTS[@]}" \
    -w /app \
    "${IMAGE}" \
    "$@"
