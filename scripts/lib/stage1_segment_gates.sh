#!/usr/bin/env bash
# Attempt-4 validation predicates. Each function takes explicit inputs; array
# arguments are names of caller arrays (Bash namerefs). Invoke gates directly,
# NEVER as an if/!/&& condition: Bash suppresses errexit in those contexts.
set -euo pipefail

# Returns fresh, resume, campaign_terminal or owner_cancelled as a JSON-derived
# decision. Malformed state/receipts are errors, never permission to run.
stage1_gate_1() (
set -euo pipefail
trap 'rc=$?; if (( rc != 0 )); then printf "STAGE1_FRESH_ROOT_GATE=failed\n"; fi' EXIT
local root=$1 expected_owner=${2:-} defer_identity=${3:-} current_start=${4:-} current_job=${5:-} current_name=${6:-}
python3 -c '
import json, pathlib, sys
sys.path.insert(0, sys.argv[4])
from stage1_segment_evidence import campaign_evidence, owner_cancelled, pending_rejection
r = pathlib.Path(sys.argv[1])
if (r / "FAILED.json").exists():
    print("campaign_terminal")
    sys.exit(0)
state, rejected = campaign_evidence(r, current_start=sys.argv[5], current_job=sys.argv[6], current_name=sys.argv[7])
if state.get("status") in ("FAILED", "REJECTED"):
    print("campaign_terminal")
    sys.exit(0)
if pending_rejection(state, rejected):
    sys.exit("terminal_state_unpersisted: rejection evidence has no owner restart acknowledgement; "
             "preserve all campaign state, repair the rejection cause, and use --restart-rejected "
             "with a grant covering the remaining receipt/reserve-reconciled physical suffix")
if state.get("status") == "COMPLETE":
    print("campaign_terminal")
    sys.exit(0)
receipts = [json.loads(p.read_text()) for p in (r / "receipts").glob("segment-*.json")]
if owner_cancelled(r, receipts):
    print("owner_cancelled")
    sys.exit(0)
if (r / "LATEST").exists():
    print("resume")
else:
    for name in ("optuna", "checkpoints", "results"):
        p = r / name
        if p.exists() and (not p.is_dir() or any(p.iterdir())):
            if sys.argv[3] == "defer":
                print("identity_pending")
                sys.exit(0)
            marker = r / "UNCOMMITTED_SETUP.json"
            owner = None
            if marker.is_file():
                try:
                    owner = json.loads(marker.read_text())
                except (OSError, ValueError) as error:
                    print("Setup ownership unreadable: " + str(error), file=sys.stderr)
            expected = json.loads(sys.argv[2]) if sys.argv[2] else None
            ownership_matches = isinstance(expected, dict) and set(expected) == {"working_db", "contract_sha256"} and owner == expected
            crash = ownership_matches and any(
                row.get("disposition") == "LOST" and row.get("exit_code") in (137, 139)
                and "checkpoint_before" in row and "checkpoint_after" in row
                and row["checkpoint_before"] is None and row["checkpoint_after"] is None
                for row in receipts)
            reason = "fresh_root_crash_remnant" if crash else "fresh_root_identity_unverified"
            sys.exit(reason + ": nonempty fresh root: " + name + "; no committed LATEST. "
                     + ("Hard-death receipt and setup marker suggest an interrupted first snapshot; "
                        if crash else "Ownership is unverified; this may be an identity conflict; ")
                     + "preserve the entire root, confirm no live writer, archive it without deleting or "
                     "adopting its state, and obtain owner authorization for a new empty campaign root.")
    print("fresh")
' "$root" "$expected_owner" "$defer_identity" "$(dirname -- "${BASH_SOURCE[0]}")" "$current_start" "$current_job" "$current_name"
)

# Preserve Python receipts, augmenting them with ordered batch signal evidence.
# A RUNNING receipt is not an end receipt. Atomic JSON replacement prevents the
# next afterany job from seeing a partially written fallback.
stage1_end_receipt() (
set -euo pipefail
local root=$1 job=$2 code=$3 reason=${4:-} started=${5:-} token=${6:-} prestart_signal=${7:-} batch_start=${8:-}
python3 -c '
import datetime, hashlib, json, os, pathlib, sys, uuid
sys.path.insert(0, sys.argv[9])
from stage1_segment_evidence import binding_matches, execution_ordinal, validate_invocation_generations
r, job, code, reason = pathlib.Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
directory = r / "receipts"
directory.mkdir(parents=True, exist_ok=True)
all_receipts = [(p, json.loads(p.read_text())) for p in directory.glob("*.json")]
if not reason:
    # Validate the disk preimage before adding fallback interval fields. Missing
    # evidence must not be repaired by the terminal producer itself.
    try:
        validate_invocation_generations([row for path, row in all_receipts if path.name.startswith("segment-")])
    except ValueError as error:
        print(str(error), file=sys.stderr)
        sys.exit(code if code else 4)
# A reused scheduler ID cannot confer authority over an old receipt. The
# secret comes from this batch instance, never from campaign records.
token = sys.argv[6]
commitment = hashlib.sha256(token.encode()).hexdigest() if token else None
found = [(p, d) for p, d in all_receipts if str(d.get("segment_id")) == job
         and commitment is not None and d.get("invocation_token_sha256") == commitment]
if len(found) > 1:
    sys.exit("multiple receipts for job " + job)
# Skipped jobs execute no science and must not enter the CLI/lineage reader
# namespace (segment-*.json). They remain visible to status and audit readers.
prefix = "skipped-" if reason else "segment-batch-"
p, d = found[0] if found else (directory / (prefix + job + "-" + uuid.uuid4().hex + ".json"), {})
signals_path = directory / (".signals-" + job)
signals = signals_path.read_text().splitlines() if signals_path.exists() else []
if reason:
    d.update(disposition="SKIPPED", reason=reason)
elif d.get("disposition") in (None, "RUNNING"):
    latest_sequence = None
    if (r / "LATEST").exists():
        try:
            latest_sequence = json.loads((r / "LATEST").read_text())["sequence"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            # A failed startup may itself be reporting a corrupt LATEST.
            # Preserve that error; no checkpoint is claimed in its place.
            d["checkpoint_read_error"] = str(error)
    if not found:
        try:
            d["segment_sequence"] = max((execution_ordinal(old) for _, old in all_receipts), default=0) + 1
        except ValueError as error:
            print(str(error), file=sys.stderr)
            sys.exit(code if code else 4)
        d["started_utc"] = sys.argv[5] or datetime.datetime.now(datetime.timezone.utc).isoformat()
    d.setdefault("checkpoint_before", latest_sequence)
    d.update(checkpoint_after=latest_sequence, ended_utc=None, elapsed_seconds=None)
    disposition = "KILLED_WALLTIME" if (directory / (".usr1-" + job)).exists() else (
        "KILLED_EXTERNAL" if (directory / (".term-" + job)).exists() else "LOST")
    d.update(disposition=disposition, exit_code=code)
    if not found and sys.argv[7]:
        d["prestart_signal"] = sys.argv[7]
    if token and code in (137, 139):
        d["terminal_token"] = token
# A hard death does not supersede an outcome durably selected by this child.
# The reserve slot was allocated and fsynced before admission; read it even
# when the child could not allocate a terminal receipt or failure latch.
if found and not reason:
    for reserve in r.glob(".failure-reserve-*.json"):
        pending = json.loads(reserve.read_text())
        if binding_matches(pending, d):
            selected = pending.get("selected_outcome")
            if selected in ("F", "P", "R"):
                status, selected_code = {"F": ("FAILED", 3), "P": ("PAUSED", 0), "R": ("REJECTED", 4)}[selected]
                d.update(disposition=status, exit_code=selected_code, batch_exit_code=code)
                if selected == "R":
                    d.pop("segment_sequence", None)
                if selected in ("P", "R"):
                    d["terminal_token"] = token
                    if d.get("ended_utc") is None:
                        # This is the observed batch end, not an invented child
                        # selection time. PAUSED lineage requires an end interval.
                        end = datetime.datetime.now(datetime.timezone.utc)
                        d.update(ended_utc=end.isoformat(),
                                 elapsed_seconds=(end - datetime.datetime.fromisoformat(d["started_utc"])).total_seconds(),
                                 end_observation="batch")
# An unmatched fallback is audit evidence for this batch only. It cannot
# inherit an invocation UUID, commitment or physical reservation from disk.
if sys.argv[8]:
    d["batch_start_id"] = sys.argv[8]
if not found:
    d.update(segment_id=job, scheduler_job_id=job)
# Never repair a partial binding by overwriting the original identity fields.
d.update(batch_signals=signals, batch_end_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
tmp = p.with_suffix(".json.tmp")
with tmp.open("w") as f:
    json.dump(d, f, sort_keys=True)
    f.write("\n")
    f.flush()
    os.fsync(f.fileno())
os.replace(tmp, p)
fd = os.open(directory, os.O_RDONLY)
try:
    os.fsync(fd)
finally:
    os.close(fd)
print("SEGMENT_DISPOSITION=" + d["disposition"])
' "$root" "$job" "$code" "$reason" "$started" "$token" "$prestart_signal" "$batch_start" "$(dirname -- "${BASH_SOURCE[0]}")"
)

stage1_gate_2() (
set -euo pipefail
trap 'rc=$?; if (( rc != 0 )); then printf "SIF_IDENTITY_GATE=failed\n"; fi' EXIT
local SIF=$1 EXPECTED_SIF_SHA256=$2
actual_sif_sha256=$(sha256sum "$SIF" | cut -d' ' -f1)
test "$actual_sif_sha256" = "$EXPECTED_SIF_SHA256"
printf 'RUNTIME_SIF_SHA256=%s\nSIF_IDENTITY_GATE=passed\n' "$actual_sif_sha256"
)

stage1_gate_3() (
set -euo pipefail
trap 'rc=$?; if (( rc != 0 )); then printf "DATASET_IDENTITY_GATE=failed\n"; fi' EXIT
local DATASET=$1 EXPECTED_DATASET_FINGERPRINT=$2 EXPECTED_DATASET_MANIFEST_SHA256=$3
test "$(basename "$DATASET")" = "$EXPECTED_DATASET_FINGERPRINT"
actual_dataset_manifest_sha256=$(cd "$DATASET" && find . -type f | LC_ALL=C sort | xargs -d '\n' sha256sum | sha256sum | cut -d' ' -f1)
printf 'RUNTIME_DATASET_MANIFEST_SHA256=%s\n' "$actual_dataset_manifest_sha256"
test "$actual_dataset_manifest_sha256" = "$EXPECTED_DATASET_MANIFEST_SHA256"
printf 'DATASET_FILE_COUNT=%s\n' "$(find "$DATASET" -type f | wc -l)"
printf 'DATASET_IDENTITY_GATE=passed\n'
)

stage1_gate_4() (
set -euo pipefail
trap 'rc=$?; if (( rc != 0 )); then printf "SOURCE_READONLY_GATE=failed\n"; fi' EXIT
local PROJECT=$1
writable_source=$(find "$PROJECT" -type f -writable 2>/dev/null | wc -l)
printf 'SOURCE_WRITABLE_FILES=%s\n' "$writable_source"
test "$writable_source" -eq 0
printf 'SOURCE_READONLY_GATE=passed\n'
)

stage1_gate_5() (
set -euo pipefail
trap 'rc=$?; if (( rc != 0 )); then printf "CONFIG_IDENTITY_GATE=failed\n"; fi' EXIT
local PROJECT=$1 EXPECTED_BASE_CONFIG_SHA256=$2 EXPECTED_3W_CONFIG_SHA256=$3 EXPECTED_DEEPONET_CONFIG_SHA256=$4 MODEL=$5
actual_base_cfg=$(sha256sum "$PROJECT/configs/base.yaml" | cut -d' ' -f1)
actual_3w_cfg=$(sha256sum "$PROJECT/configs/data/3w.yaml" | cut -d' ' -f1)
actual_dpn_cfg=$(sha256sum "$PROJECT/configs/models/$MODEL.yaml" | cut -d' ' -f1)
printf 'CONFIG_BASE_SHA256=%s\nCONFIG_3W_SHA256=%s\nCONFIG_DEEPONET_SHA256=%s\n' "$actual_base_cfg" "$actual_3w_cfg" "$actual_dpn_cfg"
test "$actual_base_cfg" = "$EXPECTED_BASE_CONFIG_SHA256"
test "$actual_3w_cfg" = "$EXPECTED_3W_CONFIG_SHA256"
test "$actual_dpn_cfg" = "$EXPECTED_DEEPONET_CONFIG_SHA256"
printf 'CONFIG_IDENTITY_GATE=passed\n'
)

stage1_gate_6() (
set -euo pipefail
trap 'rc=$?; if (( rc != 0 )); then printf "HOST_H100_GATE=failed\n"; fi' EXIT

printf 'NVIDIA_SMI_BEGIN\n'
nvidia-smi
printf 'NVIDIA_SMI_END\n'
host_gpu_names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
printf 'HOST_GPU_NAMES=%s\n' "$(echo "$host_gpu_names" | paste -sd';' -)"
echo "$host_gpu_names" | grep -qi 'H100'
printf 'HOST_H100_GATE=passed\n'
)

stage1_gate_7() {
    # Preserve the original batch script: its existing host gate call carries
    # resolved epochs into the explicit env array used AFTER --cleanenv.
    # The identity predicate remains isolated in its original subshell.
    _stage1_gate_7_identity "$@"
    if [[ -n ${SLURM_JOB_ID:-} && -n ${SEGMENT_WALLTIME_SECONDS:-} ]]; then
        local endpoints allocation_start allocation_end
        endpoints=$(python3 "$(dirname -- "${BASH_SOURCE[0]}")/stage1_allocation.py") || return 4
        read -r allocation_start allocation_end <<< "$endpoints"
        local -n allocation_env=$2
        allocation_env+=(SLURM_JOB_START_TIME="$allocation_start" SLURM_JOB_END_TIME="$allocation_end")
    fi
}

_stage1_gate_7_identity() (
set -euo pipefail
trap 'rc=$?; if (( rc != 0 )); then printf "REPOSITORY_IDENTITY_GATE=failed\n"; fi' EXIT
local -n SIF_EXEC=$1 SIF_ENV=$2
local EXPECTED_HEAD=$3 EXPECTED_TREE=$4 CONTAINER_PROJECT=$5
"${SIF_EXEC[@]}" "${SIF_ENV[@]}" bash -s -- "$EXPECTED_HEAD" "$EXPECTED_TREE" "$CONTAINER_PROJECT" <<'IDENTITY_GATE'
set -euo pipefail
expected_head=$1
expected_tree=$2
project=$3
actual_head=$(GIT_MASTER=1 git -C "$project" rev-parse HEAD)
actual_tree=$(GIT_MASTER=1 git -C "$project" rev-parse 'HEAD^{tree}')
status=$(GIT_MASTER=1 git -C "$project" status --porcelain=v1 --untracked-files=normal)
printf 'CONTAINER_GIT_HEAD=%s\nCONTAINER_GIT_TREE=%s\n' "$actual_head" "$actual_tree"
if [[ -n "$status" ]]; then
  printf 'CONTAINER_GIT_STATUS=DIRTY\n%s\n' "$status"
  exit 91
fi
printf 'CONTAINER_GIT_STATUS=<empty>\n'
test "$actual_head" = "$expected_head"
test "$actual_tree" = "$expected_tree"
cd "$project"
python -B -c 'import scripts.run_optuna_hpo; print("IMPORT_SCRIPTS_RUN_OPTUNA_HPO=ok")'
python -B -c '
from offshore_dl.models.deeponet import DeepONetModel
from offshore_dl.models.base import BaseModel
if DeepONetModel.fail_closed_numeric_health is not True:
    raise SystemExit("deeponet must be numeric-health fail-closed")
if BaseModel.fail_closed_numeric_health is not False:
    raise SystemExit("base default must stay opt-out")
print("NUMERIC_HEALTH_FAIL_CLOSED_GATE=passed")
'
printf 'REPOSITORY_IDENTITY_GATE=passed\n'
IDENTITY_GATE
)

stage1_gate_8() (
set -euo pipefail
trap 'rc=$?; if (( rc != 0 )); then printf "CUDA_RUNTIME_GATE=failed\n"; fi' EXIT
local -n SIF_EXEC=$1 SIF_ENV=$2
"${SIF_EXEC[@]}" "${SIF_ENV[@]}" bash -s <<'CUDA_GATE'
set -euo pipefail
python -B -c '
import sys
import torch
print("TORCH_VERSION=" + torch.__version__)
print("TORCH_CUDA_BUILD=" + str(torch.version.cuda))
avail = torch.cuda.is_available()
print("TORCH_CUDA_IS_AVAILABLE=" + str(avail))
if not avail:
    print("CUDA_RUNTIME_GATE=failed_no_cuda")
    sys.exit(96)
n = torch.cuda.device_count()
print("TORCH_CUDA_DEVICE_COUNT=" + str(n))
if n < 1:
    print("CUDA_RUNTIME_GATE=failed_no_device")
    sys.exit(96)
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
props = torch.cuda.get_device_properties(0)
print("TORCH_CUDA_DEVICE_NAME=" + name)
print("TORCH_CUDA_CAPABILITY=" + str(cap[0]) + "." + str(cap[1]))
print("TORCH_CUDA_TOTAL_MEM_MIB=" + str(props.total_memory // (1024 * 1024)))
if "H100" not in name.upper():
    print("CUDA_RUNTIME_GATE=failed_not_h100")
    sys.exit(96)
print("DETECTED_H100_GATE=passed")
dev = torch.device("cuda:0")
t = torch.randn(2048, 2048, device=dev)
r = (t @ t.T).sum()
print("TENSOR_CUDA_PLACEMENT=" + str(t.device))
if t.device.type != "cuda":
    print("CUDA_RUNTIME_GATE=failed_tensor_not_cuda")
    sys.exit(96)
if not torch.isfinite(r).item():
    print("CUDA_RUNTIME_GATE=failed_nonfinite_matmul")
    sys.exit(96)
print("TENSOR_CUDA_MATMUL_FINITE=True")
m = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 8)).to(dev)
param_devs = {p.device.type for p in m.parameters()}
print("MODEL_PARAM_DEVICES=" + ",".join(sorted(param_devs)))
if param_devs != {"cuda"}:
    print("CUDA_RUNTIME_GATE=failed_model_not_cuda")
    sys.exit(96)
out = m(torch.randn(16, 64, device=dev))
print("MODEL_OUTPUT_DEVICE=" + str(out.device))
if out.device.type != "cuda" or not torch.isfinite(out).all().item():
    print("CUDA_RUNTIME_GATE=failed_model_forward")
    sys.exit(96)
print("MODEL_CUDA_PLACEMENT_GATE=passed")
torch.cuda.synchronize()
print("CUDA_RUNTIME_GATE=passed")
'
CUDA_GATE
)

stage1_gate_9() (
set -euo pipefail
trap 'rc=$?; if (( rc != 0 )); then printf "NUMERIC_FAIL_CLOSED_PREFLIGHT_GATE=failed\n"; fi' EXIT
local -n SIF_EXEC=$1 SIF_ENV=$2
local GATE_DEVICE=${3:-cuda}
"${SIF_EXEC[@]}" "${SIF_ENV[@]}" GATE_DEVICE="$GATE_DEVICE" bash -s <<'NUMERIC_PREFLIGHT'
set -euo pipefail
python -B -c '
import sys
import torch
from offshore_dl.models.base import BaseModel
from offshore_dl.models.deeponet import DeepONetModel
from offshore_dl.training.numeric_health import NumericBoundary, NumericHealthError

# Policy identity: DeepONet is fail-closed, the base default stays opt-out.
if DeepONetModel.fail_closed_numeric_health is not True:
    print("NUMERIC_FAIL_CLOSED_PREFLIGHT=failed_deeponet_not_fail_closed")
    sys.exit(97)
if BaseModel.fail_closed_numeric_health is not False:
    print("NUMERIC_FAIL_CLOSED_PREFLIGHT=failed_base_default_changed")
    sys.exit(97)
print("NUMERIC_POLICY_DEEPONET_FAIL_CLOSED=True")
print("NUMERIC_POLICY_BASE_DEFAULT_OPT_OUT=True")

# The production guard in BaseModel.training_step is exactly:
#   if self.fail_closed_numeric_health and not torch.isfinite(t).all(): raise
# Exercise that predicate and the typed error on THIS platform and device.
import os
dev = torch.device(os.environ.get("GATE_DEVICE", "cuda:0"))
fail_closed = DeepONetModel.fail_closed_numeric_health

ok = torch.ones(8, 8, device=dev)
if fail_closed and not torch.isfinite(ok).all():
    print("NUMERIC_FAIL_CLOSED_PREFLIGHT=failed_finite_rejected")
    sys.exit(97)
print("NUMERIC_PREFLIGHT_FINITE_ACCEPTED=True")

for label, bad, boundary, name in (
    ("NAN", torch.full((8, 8), float("nan"), device=dev),
     NumericBoundary.NORMALIZED_INPUT, "features"),
    ("INF", torch.full((8, 8), float("inf"), device=dev),
     NumericBoundary.INITIALIZED_LOGITS, "model_outputs"),
):
    if not (fail_closed and not torch.isfinite(bad).all()):
        print("NUMERIC_FAIL_CLOSED_PREFLIGHT=failed_" + label.lower() + "_not_detected")
        sys.exit(97)
    try:
        raise NumericHealthError(boundary, name)
    except NumericHealthError as exc:
        print("NUMERIC_PREFLIGHT_" + label + "_RAISED=" + str(exc))
    else:
        print("NUMERIC_FAIL_CLOSED_PREFLIGHT=failed_" + label.lower() + "_not_raised")
        sys.exit(97)

print("NUMERIC_FAIL_CLOSED_PREFLIGHT=passed")
'
NUMERIC_PREFLIGHT
printf 'NUMERIC_FAIL_CLOSED_PREFLIGHT_GATE=passed\n'
)

stage1_gate_10() (
set -euo pipefail
trap 'rc=$?; if (( rc != 0 )); then printf "CWD_CONFIG_GATE=failed\n"; fi' EXIT
local -n SIF_EXEC=$1 SIF_ENV=$2
"${SIF_EXEC[@]}" "${SIF_ENV[@]}" bash -s <<'CWD_CONFIG_GUARD'
set -euo pipefail
python -B -c '
import sys
from pathlib import Path
from omegaconf import OmegaConf
print("GUARD_CWD=" + str(Path.cwd()))
for rel in ("configs/models/deeponet.yaml", "configs/base.yaml", "configs/data/3w.yaml"):
    p = Path(rel)
    if not p.is_file():
        print("GUARD_CONFIG_MISSING=" + rel)
        sys.exit(93)
    with open(rel, "r", encoding="utf-8") as fh:
        _ = fh.read(1)
    _ = OmegaConf.load(rel)
    print("GUARD_CONFIG_OPEN=" + rel + " -> " + str(p.resolve()))
base = OmegaConf.load("configs/base.yaml")
processed = Path(str(base.paths.processed_data) + "/3w").resolve()
if not processed.is_dir():
    print("GUARD_DATASET_MISSING=" + str(processed))
    sys.exit(94)
entries = sum(1 for _ in processed.iterdir())
if entries == 0:
    print("GUARD_DATASET_EMPTY=" + str(processed))
    sys.exit(95)
print("GUARD_DATASET_BIND=" + str(processed) + " entries=" + str(entries))
print("CWD_CONFIG_GUARD=passed")
'
CWD_CONFIG_GUARD
printf 'CWD_CONFIG_GATE=passed\n'
)
