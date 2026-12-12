#!/usr/bin/env bash
#SBATCH --account=hubdigital_coppe
#SBATCH --partition=lncc-cpu_amd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=120000M
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append

# Install exits before subprocesses, as on the Stage-1 batch surface.
trap 'exit 138' USR1
trap 'exit 143' TERM
set -euo pipefail
refuse() { printf 'REFUSED=%s\n' "$*" >&2; exit 4; }
for name in RESULTS_ROOT VARIANT FEATURE_VARIANT CAMPAIGN_ID PROJECT DATASET SIF \
    FEATURE_CACHE STAGE2_GRANT EXPECTED_HEAD EXPECTED_TREE EXPECTED_SIF_SHA256 \
    EXPECTED_DATASET_FINGERPRINT EXPECTED_DATASET_MANIFEST_SHA256 \
    EXPECTED_BASE_CONFIG_SHA256 EXPECTED_DATA_CONFIG_SHA256 EXPECTED_MODEL_CONFIG_SHA256 \
    EXPECTED_FEATURE_CACHE_KEY SLURM_JOB_ID SLURM_CPUS_PER_TASK SLURM_JOB_PARTITION; do
    [[ -n ${!name:-} ]] || refuse "missing_input:$name"
done
[[ $SLURM_JOB_ID =~ ^[0-9]+$ ]] || refuse invalid_job_id
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# sbatch COPIES the batch script into the node spool directory, so BASH_SOURCE
# resolves to /var/spool/slurmd/job<N>/ where the sibling scripts/lib and ../src
# do not exist. Resolve the real checkout instead: use the script's own tree when
# it carries lib/ (direct invocation, tests, local runs), otherwise fall back to
# the deployed checkout named by PROJECT. PROJECT's identity is still verified
# below by stage1_gate_4 and by the in-container EXPECTED_HEAD/EXPECTED_TREE
# checks, exactly as before; this only restores the path the script always meant.
if [[ -d $SCRIPT_DIR/lib ]]; then
    CHECKOUT_DIR=$(cd -- "$SCRIPT_DIR/.." && pwd)
elif [[ -n ${PROJECT:-} && -d ${PROJECT:-}/scripts/lib ]]; then
    CHECKOUT_DIR=$PROJECT
else
    printf 'REFUSED=%s\n' "unresolvable_checkout_dir:SCRIPT_DIR=$SCRIPT_DIR PROJECT=${PROJECT:-unset}" >&2
    exit 4
fi
LIB_DIR=$CHECKOUT_DIR/scripts/lib
export PYTHONPATH="$CHECKOUT_DIR:$CHECKOUT_DIR/src"
export PYTHONDONTWRITEBYTECODE=1
source "$LIB_DIR/stage1_segment_gates.sh"
helper=$LIB_DIR/stage2_cpu.py
# Gate 1: bind every exported pin/path back to the validated grant. Fixed-config
# jobs have no resumable trial state: LATEST/checkpoints are refused, never
# adopted as a fresh run or passed to Stage-1's 30-trial lineage reader.
data_config=$(python3 "$helper" inputs)
exec 9>"$RESULTS_ROOT/.stage2-running.lock"
flock -n 9 || refuse another_batch
python3 "$helper" fresh
started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
finish() {
    local code=$?
    trap - EXIT
    python3 "$helper" finish "$code" "$started" || { (( code != 0 )) || code=4; }
    exit "$code"
}
trap finish EXIT
stage1_gate_2 "$SIF" "$EXPECTED_SIF_SHA256"
stage1_gate_3 "$DATASET" "$EXPECTED_DATASET_FINGERPRINT" "$EXPECTED_DATASET_MANIFEST_SHA256"
stage1_gate_4 "$PROJECT"
# Gate 5 uses the selected variant config and the common RF config, not a
# model-named deep-learning config or the standard 720-window data config.
[[ $(sha256sum "$PROJECT/configs/base.yaml" | cut -d' ' -f1) == "$EXPECTED_BASE_CONFIG_SHA256" \
    && $(sha256sum "$PROJECT/$data_config" | cut -d' ' -f1) == "$EXPECTED_DATA_CONFIG_SHA256" \
    && $(sha256sum "$PROJECT/configs/models/random_forest.yaml" | cut -d' ' -f1) == "$EXPECTED_MODEL_CONFIG_SHA256" ]] || refuse config_identity
printf 'CONFIG_IDENTITY_GATE=passed\n'
# Gate 6 checks the allocated CPU regime instead of probing a graphics card.
[[ $SLURM_CPUS_PER_TASK == 48 && $SLURM_JOB_PARTITION == lncc-cpu_amd ]] || refuse cpu_allocation
mkdir -p "$RESULTS_ROOT"/{tmp,home,cache}
CONTAINER_PROJECT=/workspace/offshore-dl
CONTAINER_RUN=/run/offshore-dl-campaign
container_exec=(singularity exec --no-home --cleanenv
    --bind "$PROJECT:$CONTAINER_PROJECT:ro"
    --bind "$DATASET:$CONTAINER_PROJECT/data/processed/3w:ro"
    --bind "$FEATURE_CACHE:/feature-cache:ro"
    --bind "$STAGE2_GRANT:/stage2-grant.json:ro"
    --bind "$RESULTS_ROOT:$CONTAINER_RUN"
    --pwd "$CONTAINER_PROJECT" "$SIF")
container_env=(env
    GIT_DIR="$CONTAINER_PROJECT/.git" GIT_WORK_TREE="$CONTAINER_PROJECT"
    GIT_OPTIONAL_LOCKS=0 GIT_MASTER=1 PYTHONPATH="$CONTAINER_PROJECT/src:$CONTAINER_PROJECT"
    PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42 PYTHONFAULTHANDLER=1
    OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK" SLURM_JOB_ID="$SLURM_JOB_ID"
    STAGE2_GRANT=/stage2-grant.json VARIANT="$VARIANT" FEATURE_VARIANT="$FEATURE_VARIANT"
    FEATURE_CACHE=/feature-cache RESULTS_ROOT="$CONTAINER_RUN"
    XDG_CACHE_HOME="$CONTAINER_RUN/cache" TMPDIR="$CONTAINER_RUN/tmp" HOME="$CONTAINER_RUN/home")
# Gates 7-10 retain clean-tree/import, runtime, numeric and config/bind checks.
# Check Python *inside* the image before importing code requiring Python 3.10.
"${container_exec[@]}" "${container_env[@]}" python -B -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "REFUSED=python_version")'
"${container_exec[@]}" "${container_env[@]}" bash -s -- "$EXPECTED_HEAD" "$EXPECTED_TREE" <<'IDENTITY'
set -euo pipefail
# Check each Git exit status before inspecting its output: a failed status
# command can emit nothing, which is not evidence of a clean source tree.
actual_head=$(git rev-parse HEAD) || { echo REFUSED=repository_identity; exit 4; }
actual_tree=$(git rev-parse 'HEAD^{tree}') || { echo REFUSED=repository_identity; exit 4; }
status=$(git status --porcelain=v1 --untracked-files=normal) || { echo REFUSED=repository_identity; exit 4; }
[[ $actual_head == "$1" && $actual_tree == "$2" && -z $status ]] || { echo REFUSED=repository_identity; exit 4; }
python -B -c 'import scripts.run_production_3w_features'
echo REPOSITORY_IDENTITY_GATE=passed
IDENTITY
"${container_exec[@]}" "${container_env[@]}" python -B scripts/lib/stage2_cpu.py preflight
# Task-7's fixed grant carries a byte cap, not a Stage-1 qualification/study
# binding. Qualify free space and durable publication here; never invent a
# Stage-1 storage record or consume an unauthenticated LATEST pointer.
python3 "$helper" storage
printf 'ALL_STARTUP_GATES=passed\n'
child=
forward_signal() {
    if [[ -n $child ]]; then kill -"$1" "$child"; else exit "$2"; fi
}
trap 'forward_signal USR1 138' USR1
trap 'forward_signal TERM 143' TERM
"${container_exec[@]}" "${container_env[@]}" python -B scripts/run_production_3w_features.py \
    --device cpu --models "$VARIANT" --stage2-fixed --no-mlflow --results-dir "$CONTAINER_RUN" &
child=$!
set +e
wait "$child"
code=$?
while kill -0 "$child" 2>/dev/null; do wait "$child"; code=$?; done
set -e
exit "$code"
