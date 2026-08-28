#!/usr/bin/env bash
# One bounded, non-claim Santos Dumont preflight definition. Run only inside an
# allocated GPU job after the inventory and governed environment are complete.
set -euo pipefail

readonly EXPECTED_PYTHON=3.11.14
readonly EXPECTED_TORCH=2.5.1+cu124
readonly EXPECTED_TRANSFORMERS=5.15.0
readonly EXPECTED_CUDA=12.4
readonly EXPECTED_CONTAINER_DIGEST=sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6
readonly EXPECTED_GPU_LOCK_SHA256=7c7447533063168134bf99316c219ad43ec82cccf40ea160e6f2797e717c294e

: "${SD_PROJECT_ROOT:?set SD_PROJECT_ROOT to the checked-out repository}"
: "${SD_SIF_IMAGE:?set SD_SIF_IMAGE to the governed container}"
: "${SD_CONTAINER_DIGEST:?set SD_CONTAINER_DIGEST to the measured image digest}"
: "${SD_RESULTS_ROOT:?set SD_RESULTS_ROOT outside the repository worktree}"
: "${SD_CAMPAIGN_ID:?set SD_CAMPAIGN_ID to the governed campaign id}"
: "${SD_PREFLIGHT_ARTIFACT:?set SD_PREFLIGHT_ARTIFACT to the expected result JSON}"

project_root=$(realpath "$SD_PROJECT_ROOT")
results_root=$(realpath -m "$SD_RESULTS_ROOT")
preflight_artifact=$(realpath -m "$SD_PREFLIGHT_ARTIFACT")
case "${results_root}/" in
    "${project_root}/"*)
        printf 'preflight stop: SD_RESULTS_ROOT must be outside the repository worktree\n' >&2
        exit 64
        ;;
esac
case "$preflight_artifact" in
    "${results_root}/"*) ;;
    *)
        printf 'preflight stop: SD_PREFLIGHT_ARTIFACT must be beneath SD_RESULTS_ROOT\n' >&2
        exit 64
        ;;
esac

emit() {
    local key=$1 value=$2
    value=${value//$'\t'/ }
    value=${value//$'\n'/; }
    printf 'SD_PREFLIGHT\t%s\t%s\n' "$key" "$value"
}

env_marker() {
    printf 'SD_ENV\t%s\t%s\t%s\n' "$1" "$2" "$3"
}

if command -v apptainer >/dev/null 2>&1; then
    runtime=apptainer
elif command -v singularity >/dev/null 2>&1; then
    runtime=singularity
else
    printf 'preflight stop: apptainer/singularity unavailable\n' >&2
    exit 64
fi

source_sha=$(git -C "$SD_PROJECT_ROOT" rev-parse HEAD)
source_tree=$(git -C "$SD_PROJECT_ROOT" rev-parse 'HEAD^{tree}')
emit source_sha "$source_sha"
emit source_tree "$source_tree"
emit claim_grade false
emit screening_only true
emit promotion_allowed false
emit nonclaim_reason santos_dumont_bounded_preflight

mapfile -t environment < <(
    "$runtime" exec --nv --no-home --pwd /app \
        --bind "$SD_PROJECT_ROOT:/app:ro" "$SD_SIF_IMAGE" \
        python - <<'PY'
import platform
import torch
import transformers

print(platform.python_version())
print(torch.__version__)
print(transformers.__version__)
print(torch.version.cuda or "unavailable")
PY
)
if (( ${#environment[@]} != 4 )); then
    printf 'preflight stop: governed environment probe returned %s fields\n' "${#environment[@]}" >&2
    exit 65
fi
found_python=${environment[0]}
found_torch=${environment[1]}
found_transformers=${environment[2]}
found_cuda=${environment[3]}
env_marker python "$EXPECTED_PYTHON" "$found_python"
env_marker torch "$EXPECTED_TORCH" "$found_torch"
env_marker transformers "$EXPECTED_TRANSFORMERS" "$found_transformers"
env_marker cuda "$EXPECTED_CUDA" "$found_cuda"
env_marker container_digest "$EXPECTED_CONTAINER_DIGEST" "$SD_CONTAINER_DIGEST"

mismatches=()
[[ $found_python == "$EXPECTED_PYTHON" ]] || mismatches+=("python expected=$EXPECTED_PYTHON found=$found_python")
[[ $found_torch == "$EXPECTED_TORCH" ]] || mismatches+=("torch expected=$EXPECTED_TORCH found=$found_torch")
[[ $found_transformers == "$EXPECTED_TRANSFORMERS" ]] || mismatches+=("transformers expected=$EXPECTED_TRANSFORMERS found=$found_transformers")
[[ $found_cuda == "$EXPECTED_CUDA" ]] || mismatches+=("cuda expected=$EXPECTED_CUDA found=$found_cuda")
[[ $SD_CONTAINER_DIGEST == "$EXPECTED_CONTAINER_DIGEST" ]] || mismatches+=("container_digest expected=$EXPECTED_CONTAINER_DIGEST found=$SD_CONTAINER_DIGEST")
if (( ${#mismatches[@]} > 0 )); then
    printf 'preflight stop: governed environment mismatch\n' >&2
    printf '  %s\n' "${mismatches[@]}" >&2
    exit 65
fi
emit environment_parity match
emit expected_gpu_lock_sha256 "$EXPECTED_GPU_LOCK_SHA256"
pip_freeze_sha=$(
    "$runtime" exec --nv --no-home "$SD_SIF_IMAGE" python -m pip freeze \
        | LC_ALL=C sort | sha256sum | awk '{print $1}'
)
emit pip_freeze_sha256 "$pip_freeze_sha"
emit nvidia_driver "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u | tr '\n' ',')"

if [[ -n ${SD_DATASET_FINGERPRINT:-} ]]; then
    dataset_fingerprint=$SD_DATASET_FINGERPRINT
else
    dataset_fingerprint=$(
        find "$SD_PROJECT_ROOT/data/processed/ganymede" -type f -print0 \
            | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
    )
fi
emit dataset_fingerprint "$dataset_fingerprint"

mkdir -p "$SD_RESULTS_ROOT"
time_log=$(mktemp)
vram_log=$(mktemp)
cleanup() { rm -f -- "$time_log" "$vram_log"; }
trap cleanup EXIT
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits --loop-ms=500 >"$vram_log" &
monitor_pid=$!
set +e
/usr/bin/time -v -o "$time_log" \
    "$runtime" exec --nv --no-home --pwd /app \
    --bind "$SD_PROJECT_ROOT:/app:ro" \
    --bind "$SD_PROJECT_ROOT/data:/app/data:ro" \
    --bind "$SD_RESULTS_ROOT:/app/results" \
    "$SD_SIF_IMAGE" \
    python scripts/run_production_ganymede.py \
        --device cuda --models lstm --horizons 7 --modes multi_well \
        --preprocessing-profile A0_current_baseline \
        --evaluation-track all_period --campaign-id "$SD_CAMPAIGN_ID" \
        --results-dir /app/results --no-mlflow --screening-only \
        --max-epochs 1 --max-samples 512
run_exit=$?
set -e
kill "$monitor_pid" 2>/dev/null || true
wait "$monitor_pid" 2>/dev/null || true
emit termination_state "exit_${run_exit}"
emit peak_rss "$(awk -F: '/Maximum resident set size/{gsub(/^[ \t]+/,"",$2); print $2 " KiB"}' "$time_log")"
emit peak_vram "$(awk 'BEGIN{m=0} $1+0>m{m=$1+0} END{print m " MiB"}' "$vram_log")"
if (( run_exit != 0 )); then
    exit "$run_exit"
fi

validation=$(
    PYTHONPATH="$SD_PROJECT_ROOT/src" python - "$SD_PREFLIGHT_ARTIFACT" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
assert payload["status"] == "ok"
assert payload["n_train"] > 0 and payload["n_test"] > 0
assert payload["screening_only"] is True
assert payload["claim_grade"] is False
assert payload["promotion_allowed"] is False
print(payload["n_train"], payload["n_test"])
PY
)
read -r n_train n_test <<<"$validation"
emit construction_time "bounded run wall time recorded by GNU time"
emit sample_counts_after_split "n_train=$n_train n_test=$n_test"
emit epoch_duration "single-epoch bounded run; see elapsed_wall_time"
emit elapsed_wall_time "$(awk -F: '/Elapsed \(wall clock\) time/{sub(/^[ \t]+/,"",$2); print $2}' "$time_log")"
emit result_writing "$SD_PREFLIGHT_ARTIFACT"
emit validator_result pass
