#!/usr/bin/env bash
#SBATCH --account=hubdigital_coppe
#SBATCH --partition=lncc-h100_shared
#SBATCH --qos=normal_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@900
#SBATCH --exclude=sdumont2nd2038

# No subprocess, validation, or sourcing precedes these handlers.
trap 'DISPOSITION=killed_walltime; if declare -F stop_child >/dev/null; then stop_child; fi; exit 138' USR1
trap 'DISPOSITION=killed_external; if declare -F stop_child >/dev/null; then stop_child; fi; exit 143' TERM
trap 'rc=$?; if declare -F finish >/dev/null; then finish "$rc"; else printf "fsd2: EXIT_BEFORE_RECEIPT_SETUP=%s\n" "$rc" >&2; fi' EXIT
set -euo pipefail
umask 077
# A no-match grep must not abort startup under pipefail.
unset $(env | grep -oE '^(SINGULARITY|APPTAINER)_[A-Z_]+' )
fail() { printf 'fsd2: %s\n' "$*" >&2; exit "${2:-64}"; }

# State belongs to this invocation, never to inherited shell variables.
unset GATE
DISPOSITION=
PHASE=setup
child=
RUN_OWNED=0
RECEIPT_WRITTEN=0
START=
ARTIFACT_SHA=
SOURCE_CLEAN=
COMPUTE_COMMIT=
COMPUTE_TREE=
GPU_NAME=

stop_child() {
    # Repeated signals cannot interrupt receipt publication or extend the grace period.
    trap '' USR1 TERM
    [[ -n ${child:-} ]] || return 0
    if kill -0 "$child" 2>/dev/null; then
        # setsid gives the producer and its descendants a private process group.
        if ! kill -TERM -- "-$child" 2>/dev/null; then
            if ! kill -TERM "$child" 2>/dev/null; then
                printf 'fsd2: CHILD_ALREADY_EXITED=%s\n' "$child" >&2
            fi
        fi
        # A single-process watchdog bounds wait, without leaving a sleeping grandchild.
        python3 -B -c '
import os, select, signal, sys
select.select([], [], [], 600)
try:
    os.killpg(int(sys.argv[1]), signal.SIGKILL)
except ProcessLookupError:
    pass  # The group exited at the deadline.
' "$child" &
        local watchdog=$! child_rc watchdog_rc
        if wait "$child"; then child_rc=0; else child_rc=$?; fi
        printf 'fsd2: SIGNAL_CHILD_EXIT=%s\n' "$child_rc" >&2
        # TERM is deliberately ignored during finalization, including by new children.
        if ! kill -KILL "$watchdog" 2>/dev/null; then
            printf 'fsd2: SIGNAL_GRACE_EXPIRED\n' >&2
        fi
        if wait "$watchdog"; then watchdog_rc=0; else watchdog_rc=$?; fi
        if (( watchdog_rc != 0 && watchdog_rc != 137 )); then
            printf 'fsd2: SIGNAL_WATCHDOG_EXIT=%s\n' "$watchdog_rc" >&2
        fi
    else
        local child_rc
        if wait "$child"; then child_rc=0; else child_rc=$?; fi
        printf 'fsd2: SIGNAL_CHILD_EXIT=%s\n' "$child_rc" >&2
    fi
}

write_receipt() {
    local exit_code=$1 disposition=$2
    [[ ${RUN_OWNED:-0} == 1 ]] || return 0
    [[ ${RECEIPT_WRITTEN:-0} == 0 ]] || return 0
    python3 -B -c '
import datetime, json, os, sys
from pathlib import Path
run = Path(sys.argv[1])
rc, disposition, gate, start, artifact_sha, clean, commit, tree, gpu = sys.argv[2:]

def load(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        print("fsd2: RECEIPT_UNREADABLE %s: %s" % (path, exc), file=sys.stderr)
        return None

def observed(name):
    path = run / name
    return path.read_text().strip() if path.exists() else None

env = os.environ
root = Path(env["FSD2_ROOT"])
cell = load(run / "cell.json") or {}
campaign = load(root / "campaign.json") or {}
paths = load(run / "paths.json") or {}
artifact_path = paths.get("artifact")
artifact_file = Path(artifact_path) if artifact_path else None
artifact = load(artifact_file) if artifact_file else None
artifact = artifact if isinstance(artifact, dict) else {}
now = datetime.datetime.now(datetime.timezone.utc)
start_dt = datetime.datetime.fromtimestamp(int(start), datetime.timezone.utc) if start else None
index = int(env["SLURM_ARRAY_TASK_ID"])
job_name = env.get("SLURM_JOB_NAME")
log_base = "%s-%s_%s" % (job_name, env["SLURM_ARRAY_JOB_ID"], env["SLURM_ARRAY_TASK_ID"]) if job_name else None
row = {
    "schema": "fsd2-cell-receipt-v1",
    "cell_id": cell.get("cell_id"), "array_index": index,
    "attempt": int(env["FSD2_ATTEMPT"]), "stage": env["FSD2_STAGE"],
    "campaign": campaign.get("campaign"),
    "slurm_job_id": env["SLURM_JOB_ID"], "slurm_array_job_id": env["SLURM_ARRAY_JOB_ID"],
    "slurm_array_task_id": env["SLURM_ARRAY_TASK_ID"], "node": env["SLURMD_NODENAME"],
    "start_utc": start_dt.isoformat() if start_dt else None, "end_utc": now.isoformat(),
    "duration_s": (now - start_dt).total_seconds() if start_dt else None,
    "exit_code": int(rc), "disposition": disposition,
    "gate_failed": gate if disposition.startswith("gate_failed:") else None,
    "compute_command": cell.get("compute_command"), "argv": load(run / "argv.json"),
    "compute_commit": commit or None, "compute_tree": tree or None,
    "source_clean": True if clean == "true" else None,
    "config_sha256": load(run / "configs.json"),
    "dataset_fingerprint_sha256": observed("data.sha256"),
    "sif_sha256": observed("sif.sha256"), "manifest_sha256": observed("manifest.sha256"),
    "oci_digest": campaign.get("sif", {}).get("oci_digest"),
    "artifact_path": artifact_path, "artifact_sha256": artifact_sha or None,
    "artifact_bytes": artifact_file.stat().st_size if artifact_file and artifact_file.is_file() else None,
    "summary_path": paths.get("summary"), "epochs": artifact.get("epochs"),
    "screening_only": artifact.get("screening_only"), "claim_grade": artifact.get("claim_grade"),
    "promotion_allowed": artifact.get("promotion_allowed"),
    "preprocessing_profile": artifact.get("preprocessing_profile"),
    "split_fingerprint": artifact.get("split_fingerprint"), "gpu_name": gpu or None,
    "log_out": str(root / "logs" / (log_base + ".out")) if log_base else None,
    "log_err": str(root / "logs" / (log_base + ".err")) if log_base else None,
    "producer_log": str(run / "producer.log") if (run / "producer.log").exists() else None,
}
tmp = run / "receipt.tmp"
with tmp.open("x") as stream:
    json.dump(row, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
' "$RUN_DIR" "$exit_code" "$disposition" "${GATE:-}" "${START:-}" \
        "${ARTIFACT_SHA:-}" "${SOURCE_CLEAN:-}" "${COMPUTE_COMMIT:-}" \
        "${COMPUTE_TREE:-}" "${GPU_NAME:-}" || return $?
    mv -- "$RUN_DIR/receipt.tmp" "$RECEIPT" || return $?
    RECEIPT_WRITTEN=1
}

finish() {
    local rc=$1 disposition=${DISPOSITION:-}
    trap - EXIT
    trap '' USR1 TERM
    if [[ -z $disposition ]]; then
        if [[ -n ${GATE:-} ]]; then disposition="gate_failed:$GATE"
        else disposition="unknown_exit:$rc"; fi
    fi
    if ! write_receipt "$rc" "$disposition"; then
        printf 'fsd2: RECEIPT_WRITE_FAILED exit=%s\n' "$rc" >&2
        (( rc != 0 )) || rc=73
    fi
    exit "$rc"
}

for name in FSD2_ROOT FSD2_STAGE FSD2_ATTEMPT SLURM_ARRAY_TASK_ID SLURM_JOB_ID SLURM_ARRAY_JOB_ID SLURMD_NODENAME; do
    [[ -n ${!name:-} ]] || fail "MISSING_INPUT=$name"
done
case "$FSD2_ATTEMPT" in
    1|2) ;;
    0) [[ ${DRY_RUN:-0} == 1 ]] || fail INVALID_ATTEMPT ;;
    *) fail INVALID_ATTEMPT ;;
esac
[[ $SLURM_ARRAY_TASK_ID =~ ^([0-9]|[1-3][0-9])$ ]] || fail INVALID_ARRAY_INDEX
printf -v CELL_TAG 'cell-%02d' "$SLURM_ARRAY_TASK_ID"
RESULT_ROOT=$FSD2_ROOT/results/$CELL_TAG/attempt-$FSD2_ATTEMPT
RUN_DIR=$FSD2_ROOT/receipts/$CELL_TAG.attempt-$FSD2_ATTEMPT.d
RECEIPT=$FSD2_ROOT/receipts/$CELL_TAG.attempt-$FSD2_ATTEMPT.json
[[ ! -e $RUN_DIR && ! -e $RECEIPT ]] || fail ATTEMPT_EXISTS 65
mkdir -p -- "$FSD2_ROOT/receipts" || fail RECEIPTS_MKDIR_FAILED 65
mkdir -- "$RUN_DIR" || fail ATTEMPT_EXISTS 65
RUN_OWNED=1

python3 -B -c '
import hashlib, json, shlex, sys
from pathlib import Path
root, run, result = map(Path, sys.argv[1:4])
index = int(sys.argv[4])
try:
    campaign = json.loads((root / "campaign.json").read_text())
    raw = (root / "manifest.json").read_bytes()
    manifest_sha = hashlib.sha256(raw).hexdigest()
    (run / "manifest.sha256").write_text(manifest_sha + "\n")
    if manifest_sha != campaign["manifest"]["sha256"]:
        raise ValueError("MANIFEST_SHA_MISMATCH")
    cell = json.loads(raw)["cells"][index]
    if cell["array_index"] != index:
        raise ValueError("CELL_INDEX_MISMATCH")
    prefix = "results/cell-%02d/" % index
    expected = cell["expected_artifact_path"]
    if not expected.startswith(prefix):
        raise ValueError("ARTIFACT_PREFIX_MISMATCH")
    suffix = Path(expected[len(prefix):])
    if suffix.is_absolute() or ".." in suffix.parts:
        raise ValueError("ARTIFACT_PATH_ESCAPE")
    artifact = result / suffix
    summary = artifact.parent / ("summary_production_%s.json" % cell["dataset"])
    argv = shlex.split(cell["compute_command"].replace("${RESULT_ROOT}", str(result)))
    if not argv:
        raise ValueError("EMPTY_COMPUTE_COMMAND")
    (run / "cell.json").write_text(json.dumps(cell))
    (run / "argv.json").write_text(json.dumps(argv))
    (run / "argv.nul").write_bytes(b"".join(arg.encode() + b"\0" for arg in argv))
    (run / "paths.json").write_text(json.dumps({"artifact": str(artifact), "summary": str(summary)}))
    fields = dict(zip(
        ("DATASET", "MODEL", "HORIZON", "MODE", "SCENARIO", "PROFILE", "CELL_ID", "ARTIFACT", "SUMMARY"),
        (cell["dataset"], cell["model"], cell["horizon"], cell["mode"], cell["scenario_id"],
         cell["preprocessing_profile"], cell["cell_id"], artifact, summary)))
    (run / "cell.env").write_text("".join(k + "=" + shlex.quote(str(v)) + "\n" for k, v in fields.items()))
    (run / "source.env").write_text("PIN=%s\nTREE=%s\n" % (
        shlex.quote(campaign["compute_source"]["commit"]),
        shlex.quote(campaign["compute_source"]["tree"])))
except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
    print("fsd2: CELL_RESOLUTION_FAILED %s" % exc, file=sys.stderr)
    sys.exit(65)
' "$FSD2_ROOT" "$RUN_DIR" "$RESULT_ROOT" "$SLURM_ARRAY_TASK_ID" || fail CELL_RESOLUTION_FAILED 65
source "$RUN_DIR/cell.env"
source "$RUN_DIR/source.env"
mapfile -d '' -t argv < "$RUN_DIR/argv.nul"

host_gate() {
    python3 -B -c '
import hashlib, json, sys
from pathlib import Path
root, run = map(Path, sys.argv[1:3])
gate = sys.argv[3]
codes = {"SIF_GATE": 66, "DATA_GATE": 69, "CONFIG_GATE": 68}
def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
try:
    campaign = json.loads((root / "campaign.json").read_text())
    cell = json.loads((run / "cell.json").read_text())
    if gate == "SIF_GATE":
        actual = sha(root / "sif/offshore-dl_train.sif")
        (run / "sif.sha256").write_text(actual + "\n")
        if actual != campaign["sif"]["sha256"]:
            raise ValueError("SIF_SHA_MISMATCH")
    elif gate == "DATA_GATE":
        rows = []
        for entry in cell["dataset_fingerprint"]["files"]:
            path = entry["path"]
            prefix = "data/processed/"
            if not path.startswith(prefix):
                raise ValueError("DATA_PATH_PREFIX")
            relative = Path(path[len(prefix):])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("DATA_PATH_ESCAPE")
            rows.append({"path": path, "sha256": sha(root / "data/processed" / relative)})
        actual = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        (run / "data.sha256").write_text(actual + "\n")
        if actual != cell["dataset_fingerprint"]["sha256"]:
            raise ValueError("DATA_FINGERPRINT_MISMATCH")
    else:
        paths = ("configs/base.yaml", "configs/data/%s.yaml" % cell["dataset"],
                 "configs/models/%s.yaml" % cell["model"])
        actual = {path: sha(root / "checkout" / path) for path in paths}
        (run / "configs.json").write_text(json.dumps(actual, sort_keys=True))
        if any(actual[path] != campaign["configs"][path] for path in paths):
            raise ValueError("CONFIG_SHA_MISMATCH")
except (OSError, ValueError, KeyError, TypeError) as exc:
    print("fsd2: %s_FAILED %s" % (gate, exc), file=sys.stderr)
    sys.exit(codes[gate])
print(gate + "=passed")
' "$FSD2_ROOT" "$RUN_DIR" "$GATE"
}
GATE=SIF_GATE
host_gate || fail SIF_GATE_FAILED 66
GATE=DATA_GATE
host_gate || fail DATA_GATE_FAILED 69
GATE=CONFIG_GATE
host_gate || fail CONFIG_GATE_FAILED 68
GATE=DISK_GATE
free=$(df -PB1 "$FSD2_ROOT" | awk 'NR==2{print $4}') || fail DISK_QUERY_FAILED 71
[[ $free =~ ^[0-9]+$ ]] || fail DISK_QUERY_INVALID 71
(( free >= 10000000000 )) || fail DISK_SPACE_INSUFFICIENT 71
printf 'DISK_GATE=passed\n'

container=(singularity exec --nv --no-home --cleanenv --pwd /compute
    --bind "$FSD2_ROOT/checkout:/compute:ro"
    --bind "$FSD2_ROOT/data/processed:/compute/data/processed:ro"
    --bind "$FSD2_ROOT:$FSD2_ROOT:rw"
    "$FSD2_ROOT/sif/offshore-dl_train.sif"
    env PYTHONPATH=/compute/src OFFSHORE_DL_SOURCE_COMMIT="$PIN"
    PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42
    MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true /opt/venv/bin/python -s)
if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf 'SOURCE_GATE_ARGV:'; printf ' %q' "${container[@]}" "$FSD2_ROOT/bin/source_gate.py" "$PIN" "$TREE"; printf '\n'
    printf 'SCIENCE_ARGV:'; printf ' %q' "${container[@]}" "${argv[@]}"; printf '\n'
    unset GATE
    DISPOSITION=dry_run
    printf 'DRY_RUN=passed\n'
    exit 0
fi
GATE=SOURCE_GATE
source_output=$("${container[@]}" "$FSD2_ROOT/bin/source_gate.py" "$PIN" "$TREE") || fail SOURCE_GATE_FAILED 67
printf '%s\n' "$source_output"
[[ $source_output == "SOURCE_GATE=passed $PIN $TREE" ]] || fail SOURCE_GATE_OUTPUT_INVALID 67
SOURCE_CLEAN=true
COMPUTE_COMMIT=$PIN
COMPUTE_TREE=$TREE
GATE=GPU_GATE
gpu_output=$("${container[@]}" "$FSD2_ROOT/bin/gpu_gate.py") || fail GPU_GATE_FAILED 70
printf '%s\n' "$gpu_output"
[[ $gpu_output == 'GPU_GATE=passed '?* ]] || fail GPU_GATE_OUTPUT_INVALID 70
GPU_NAME=${gpu_output#GPU_GATE=passed }
unset GATE
PHASE=science

mkdir -p -- "$RESULT_ROOT" || { DISPOSITION=failed_execution; fail RESULTS_MKDIR_FAILED 72; }
# A fresh attempt must not certify an artifact left by another invocation.
[[ ! -e $ARTIFACT && ! -e $SUMMARY ]] || { DISPOSITION=failed_execution; fail RESULT_ALREADY_EXISTS 72; }
START=$(date -u +%s)
setsid "${container[@]}" "${argv[@]}" > "$RUN_DIR/producer.log" 2>&1 &
child=$!
while :; do
    if wait "$child"; then producer_rc=0; else producer_rc=$?; fi
    if ! kill -0 "$child" 2>/dev/null; then break; fi
done
child=
if (( producer_rc != 0 )); then
    DISPOSITION=failed_execution
    fail "PRODUCER_EXIT=$producer_rc" 72
fi
DISPOSITION=failed_execution
[[ -s $ARTIFACT ]] || fail ARTIFACT_MISSING_OR_EMPTY 72
[[ -f $SUMMARY ]] || fail SUMMARY_MISSING 72
python3 -B -c '
import json, sys
try:
    with open(sys.argv[1]) as stream:
        artifact = json.load(stream)
    with open(sys.argv[2]) as stream:
        summary = json.load(stream)
    if not (artifact["status"] == "ok" and artifact["screening_only"] is True
            and artifact["claim_grade"] is False and artifact["promotion_allowed"] is False
            and artifact["preprocessing_profile"] == sys.argv[3]):
        raise ValueError("ARTIFACT_STATUS_OR_FLAGS")
    if not (isinstance(summary, list) and len(summary) == 1 and summary[0]["status"] == "ok"):
        raise ValueError("SUMMARY_NOT_ONE_OK_ENTRY")
except (OSError, ValueError, KeyError, TypeError) as exc:
    print("fsd2: STATUS_BRIDGE_FAILED %s" % exc, file=sys.stderr)
    sys.exit(72)
' "$ARTIFACT" "$SUMMARY" "$PROFILE" || fail STATUS_BRIDGE_FAILED 72
ARTIFACT_SHA=$(sha256sum -- "$ARTIFACT") || fail ARTIFACT_HASH_FAILED 72
ARTIFACT_SHA=${ARTIFACT_SHA%% *}
DISPOSITION=artifact_ready
printf 'ARTIFACT_READY=%s\n' "$ARTIFACT"
exit 0
