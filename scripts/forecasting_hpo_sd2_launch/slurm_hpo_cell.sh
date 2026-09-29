#!/usr/bin/env bash
#SBATCH --account=hubdigital_coppe
#SBATCH --partition=lncc-h100_shared
#SBATCH --qos=normal_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=20:00:00
#SBATCH --no-requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@900
#SBATCH --exclude=sdumont2nd2038

# fhpo cell runner: one SLURM array task = one chunk attempt of one cell.
# Required environment (exported by submit_hpo_cells.sh):
#   FHPO_ROOT   campaign scratch root (contains campaign.json, manifest.json,
#               checkout/, data/processed/, sif/, optuna/, preflight/, bin/)
#   FHPO_STAGE  s0 (pre-flight namespace) or s1/s2/s3 (science namespace)
#   FHPO_CHUNK  chunk index in 1..64 (hard ceiling; the per-campaign derived
#               ceiling, usually lower, is enforced by the planner below)
#   FHPO_ATTEMPT attempt index in {1,2}
#   FHPO_N_TRIALS optional explicit --n-trials for the bootstrap rule
#                 (science only; pre-flight K is fixed by the argv contract)
#   SLURM_ARRAY_TASK_ID cell index in 0..7
# Receipts:   receipts/cell-NN.chunk-CC.attempt-A.json            (science)
#             receipts/preflight/cell-NN.chunk-CC.attempt-A.json  (pre-flight)
# Chunk roles (D11): every chunk is exactly one of TRIAL or FINALIZE, decided
#               from study state by the planner (plan.json role, receipt
#               chunk_role). A TRIAL chunk reserves only overhead_s + MARGIN_S
#               and runs trials; a FINALIZE chunk runs zero trials and
#               reserves final_eval_s + overhead_s + MARGIN_S. In the science
#               namespace only the FINALIZE chunk carries final_eval=true -
#               trial work and the final evaluation never compete for the
#               same allocation. The pre-flight namespace keeps its argv
#               contract rows (2+final-eval / 1 / 0+final-eval).
# Dispositions: artifact_ready (any successful chunk; final_eval in the
#               receipt marks the terminal finalize), chunk_exhausted,
#               finalize_blocked (target reached on attempted but the
#               COMPLETE/evaluated floor is unmet - terminal, not resubmitted),
#               STUDY_STATE_LOST, failed_setup, failed_execution,
#               gate_failed:<GATE>, killed_walltime, killed_external,
#               unknown_exit:<rc>, dry_run.
# A receipt is written on every exit once the run directory is owned.

# No subprocess, validation, or sourcing precedes these handlers.
trap 'DISPOSITION=killed_walltime; if declare -F stop_child >/dev/null; then stop_child; fi; exit 138' USR1
trap 'DISPOSITION=killed_external; if declare -F stop_child >/dev/null; then stop_child; fi; exit 143' TERM
trap 'rc=$?; if declare -F finish >/dev/null; then finish "$rc"; else printf "fhpo: EXIT_BEFORE_RECEIPT_SETUP=%s\n" "$rc" >&2; fi' EXIT
set -euo pipefail
umask 077
JOB_START=$(date -u +%s)
# A no-match grep must not abort startup under pipefail.
unset $(env | grep -oE '^(SINGULARITY|APPTAINER)_[A-Z_]+' )
fail() {
    printf 'fhpo: %s\n' "$*" >&2
    if [[ -n ${RUN_DIR:-} ]]; then
        printf '%s\n' "$*" >> "$RUN_DIR/failures.txt" 2>/dev/null || true
    fi
    exit "${2:-64}"
}

# State belongs to this invocation, never to inherited shell variables.
unset GATE
DISPOSITION=
PHASE=setup
child=
RUN_OWNED=0
RECEIPT_WRITTEN=0
START=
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
                printf 'fhpo: CHILD_ALREADY_EXITED=%s\n' "$child" >&2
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
        printf 'fhpo: SIGNAL_CHILD_EXIT=%s\n' "$child_rc" >&2
        # TERM is deliberately ignored during finalization, including by new children.
        if ! kill -KILL "$watchdog" 2>/dev/null; then
            printf 'fhpo: SIGNAL_GRACE_EXPIRED\n' >&2
        fi
        if wait "$watchdog"; then watchdog_rc=0; else watchdog_rc=$?; fi
        if (( watchdog_rc != 0 && watchdog_rc != 137 )); then
            printf 'fhpo: SIGNAL_WATCHDOG_EXIT=%s\n' "$watchdog_rc" >&2
        fi
    else
        local child_rc
        if wait "$child"; then child_rc=0; else child_rc=$?; fi
        printf 'fhpo: SIGNAL_CHILD_EXIT=%s\n' "$child_rc" >&2
    fi
}

write_receipt() {
    local exit_code=$1 disposition=$2
    [[ ${RUN_OWNED:-0} == 1 ]] || return 0
    [[ ${RECEIPT_WRITTEN:-0} == 0 ]] || return 0
    python3 -B - "$RUN_DIR" "$RECEIPT" "$exit_code" "$disposition" "${GATE:-}" \
        "${JOB_START:-}" "${START:-}" "${SOURCE_CLEAN:-}" "${COMPUTE_COMMIT:-}" \
        "${COMPUTE_TREE:-}" "${GPU_NAME:-}" <<'PY_RECEIPT' || return $?
import datetime
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
from pathlib import Path

run = Path(sys.argv[1])
receipt_path = Path(sys.argv[2])
rc, disposition, gate, job_start, start, clean, commit, tree, gpu = sys.argv[3:12]


def load(path):
    try:
        if not path.exists():
            return None
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        print("fhpo: RECEIPT_UNREADABLE %s: %s" % (path, exc), file=sys.stderr)
        return None


def observed(name):
    path = run / name
    try:
        return path.read_text().strip() if path.exists() else None
    except OSError:
        return None


def sha256_of(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def trial_counts(db_path, study_name):
    """attempted := n_trials_total = all five Optuna states for this study."""
    counts = {"total": 0, "complete": 0, "pruned": 0, "failed": 0,
              "running": 0, "waiting": 0}
    if not db_path or not Path(db_path).is_file():
        return counts
    try:
        connection = sqlite3.connect(str(db_path))
        try:
            rows = connection.execute(
                "SELECT t.state, COUNT(*) FROM trials t JOIN studies s "
                "ON t.study_id = s.study_id WHERE s.study_name = ? "
                "GROUP BY t.state", (study_name,)).fetchall()
        finally:
            connection.close()
    except (OSError, sqlite3.Error):
        return counts
    names = {"COMPLETE": "complete", "PRUNED": "pruned", "FAIL": "failed",
             "RUNNING": "running", "WAITING": "waiting"}
    for state, number in rows:
        key = names.get(state)
        if key is not None:
            counts[key] += int(number)
            counts["total"] += int(number)
    return counts


def distinct_params(db_path, study_name):
    if not db_path or not Path(db_path).is_file():
        return None
    try:
        connection = sqlite3.connect(str(db_path))
        try:
            rows = connection.execute(
                "SELECT p.trial_id, p.param_name, p.param_value "
                "FROM trial_params p JOIN trials t ON p.trial_id = t.trial_id "
                "JOIN studies s ON t.study_id = s.study_id "
                "WHERE s.study_name = ?", (study_name,)).fetchall()
        finally:
            connection.close()
    except (OSError, sqlite3.Error):
        return None
    vectors = {}
    for trial_id, name, value in rows:
        vectors.setdefault(trial_id, []).append((name, value))
    return len({tuple(sorted(items)) for items in vectors.values()})


def backup_study_db(db_path, backup_path):
    """Checkpoint WAL, then copy the DB so the backup is self-contained."""
    db = Path(db_path)
    backup = Path(backup_path)
    backup.parent.mkdir(parents=True, exist_ok=True)
    wal_included = False
    try:
        connection = sqlite3.connect(str(db))
        try:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        finally:
            connection.close()
    except (OSError, sqlite3.Error) as exc:
        print("fhpo: DB_CHECKPOINT_FAILED %s" % exc, file=sys.stderr)
    temporary = backup.with_name(backup.name + ".tmp")
    shutil.copyfile(str(db), str(temporary))
    wal = db.with_name(db.name + "-wal")
    shm = db.with_name(db.name + "-shm")
    for side in (wal, shm):
        target = backup.with_name(backup.name + side.name[len(db.name):])
        try:
            if side.is_file() and side.stat().st_size > 0:
                shutil.copyfile(str(side), str(target))
                wal_included = True
            elif target.exists():
                target.unlink()
        except OSError:
            pass
    os.replace(str(temporary), str(backup))
    return sha256_of(backup), wal_included


env = os.environ
root = Path(env["FHPO_ROOT"])
cell = load(run / "cell.json") or {}
paths = load(run / "paths.json") or {}
plan = load(run / "plan.json") or {}
check = load(run / "check.json") or {}
versions = load(run / "versions.json") or {}
campaign = load(run / "campaign.snapshot.json") or load(root / "campaign.json") or {}
argv = load(run / "argv.json")
artifact_path = check.get("artifact_path")
artifact_file = Path(artifact_path) if artifact_path else None
artifact = load(artifact_file) if artifact_file else None
artifact = artifact if isinstance(artifact, dict) else {}
hpo = artifact.get("hpo") if isinstance(artifact.get("hpo"), dict) else {}
db_path = paths.get("study_db")
study_name = paths.get("study_name") or cell.get("study_name")
counts = trial_counts(db_path, study_name)
backup_sha = None
backup_wal = None
backup_error = None
batch_result = load(run / "batch.json")
if not env.get("FHPO_BATCH_GPUS") and db_path and Path(db_path).is_file() and paths.get("study_db_backup"):
    try:
        backup_sha, backup_wal = backup_study_db(db_path, paths["study_db_backup"])
    except (OSError, sqlite3.Error) as exc:
        backup_error = str(exc)
        print("fhpo: STUDY_BACKUP_FAILED %s" % exc, file=sys.stderr)
db_sha = None
if db_path and Path(db_path).is_file():
    try:
        db_sha = sha256_of(Path(db_path))
    except OSError:
        db_sha = None
now = datetime.datetime.now(datetime.timezone.utc)
job_dt = (datetime.datetime.fromtimestamp(int(job_start), datetime.timezone.utc)
          if job_start else None)
start_dt = (datetime.datetime.fromtimestamp(int(start), datetime.timezone.utc)
            if start else None)
index_text = env["SLURM_ARRAY_TASK_ID"]
index = int(index_text) if re.fullmatch(r"[0-9]+", index_text) else None
job_name = env.get("SLURM_JOB_NAME")
log_base = ("%s-%s_%s" % (job_name, env.get("SLURM_ARRAY_JOB_ID"), index_text)
            if job_name else None)
failures = []
try:
    failures_path = run / "failures.txt"
    if failures_path.exists():
        failures = [line for line in failures_path.read_text().splitlines() if line]
except OSError:
    failures = []
row = {
    "schema": "fhpo-cell-receipt-v1",
    "cell_id": cell.get("cell_id"), "array_index": index,
    "stage": env["FHPO_STAGE"],
    "chunk_index": int(env["FHPO_CHUNK"]),
    "chunks_total": None,
    "attempt": int(env["FHPO_ATTEMPT"]),
    "campaign": campaign.get("campaign"),
    "slurm_job_id": env.get("SLURM_JOB_ID"),
    "slurm_array_job_id": env.get("SLURM_ARRAY_JOB_ID"),
    "slurm_array_task_id": env.get("SLURM_ARRAY_TASK_ID"),
    "node": env.get("SLURMD_NODENAME"),
    "job_start_utc": job_dt.isoformat() if job_dt else None,
    "start_utc": start_dt.isoformat() if start_dt else None,
    "end_utc": now.isoformat(),
    "duration_s": (now - start_dt).total_seconds() if start_dt else None,
    "exit_code": int(rc), "disposition": disposition,
    "gate_failed": gate if disposition.startswith("gate_failed:") else None,
    "failures": failures,
    "compute_command": cell.get("compute_command"), "argv": argv,
    "compute_commit": commit or None, "compute_tree": tree or None,
    "source_clean": True if clean == "true" else None,
    "config_sha256": load(run / "configs.json"),
    "dataset_fingerprint_sha256": observed("data.sha256"),
    "sif_sha256": observed("sif.sha256"),
    "manifest_sha256": observed("manifest.sha256"),
    "oci_digest": campaign.get("sif", {}).get("oci_digest")
    if isinstance(campaign.get("sif"), dict) else None,
    "study_name": study_name,
    "study_db_path": db_path,
    "study_db_sha256": db_sha,
    "study_db_backup_path": paths.get("study_db_backup"),
    "study_db_backup_sha256": backup_sha,
    "study_db_backup_wal_included": backup_wal,
    "study_db_backup_error": backup_error,
    "trials_at_chunk_start": plan.get("trials_at_chunk_start"),
    "trials_at_chunk_end": counts["total"],
    "attempted_cumulative": counts["total"],
    "invocation_id": hpo.get("invocation_id"),
    "n_trials": hpo.get("n_trials"),
    "n_trials_requested": hpo.get("n_trials_requested"),
    "n_trials_target": plan.get("target") if plan.get("target") is not None
    else (campaign.get("science", {}).get("n_trials")
          if isinstance(campaign.get("science"), dict) else None),
    "n_trials_total": counts["total"],
    "n_trials_complete": counts["complete"],
    "n_trials_pruned": counts["pruned"],
    "n_trials_failed": counts["failed"],
    "n_trials_running": counts["running"],
    "n_trials_waiting": counts["waiting"],
    "n_trials_existing_before_run": hpo.get("n_trials_existing_before_run"),
    "n_trials_started_this_run": hpo.get("n_trials_started_this_run"),
    "n_trials_complete_this_run": hpo.get("n_trials_complete_this_run"),
    "n_trials_pruned_this_run": hpo.get("n_trials_pruned_this_run"),
    "n_trials_failed_this_run": hpo.get("n_trials_failed_this_run"),
    "n_trials_running_this_run": hpo.get("n_trials_running_this_run"),
    "n_trials_waiting_this_run": hpo.get("n_trials_waiting_this_run"),
    "n_trials_foreign_started_during_run":
        hpo.get("n_trials_foreign_started_during_run"),
    "n_trials_distinct": distinct_params(db_path, study_name),
    "converged_early": hpo.get("converged_early"),
    "imputer_fit_calls": hpo.get("imputer_fit_calls"),
    "imputer_fit_calls_cumulative": hpo.get("imputer_fit_calls_cumulative"),
    "imputer_fit_scope_sha256": hpo.get("imputer_fit_scope_sha256"),
    "search_space_sha256": hpo.get("search_space_sha256"),
    "best_trial": hpo.get("best_trial"),
    "best_value": hpo.get("best_value"),
    "sampler_seed": cell.get("seed"),
    "final_eval": plan.get("final_eval"),
    "chunk_role": plan.get("role"),
    "chunk_trials": plan.get("chunk_trials"),
    "remaining_trials": plan.get("remaining_trials"),
    "remaining_walltime_s": plan.get("remaining_walltime_s"),
    "walltime_s": plan.get("walltime_s"),
    "walltime_source": plan.get("walltime_source"),
    "cost_driven": plan.get("cost_driven"),
    "plan_reason": plan.get("reason"),
    "artifact_path": artifact_path,
    "artifact_sha256": check.get("artifact_sha256"),
    "artifact_bytes": (artifact_file.stat().st_size
                       if artifact_file and artifact_file.is_file() else None),
    "artifact_validation_status": artifact.get("validation_status"),
    "artifact_claim_grade": artifact.get("claim_grade"),
    "summary_path": paths.get("summary"),
    "epochs": artifact.get("epochs"),
    "screening_only": artifact.get("screening_only"),
    "claim_grade": artifact.get("claim_grade"),
    "promotion_allowed": artifact.get("promotion_allowed"),
    "split_fingerprint": artifact.get("split_fingerprint"),
    "preprocessing_profile": cell.get("preprocessing_profile"),
    "evaluation_track": cell.get("evaluation_track"),
    "gpu_name": gpu or None,
    "optuna_version": versions.get("optuna"),
    "torch_version": versions.get("torch"),
    "cuda_version": versions.get("cuda"),
    "log_out": str(root / "logs" / (log_base + ".out")) if log_base else None,
    "log_err": str(root / "logs" / (log_base + ".err")) if log_base else None,
    "producer_log": str(run / "producer.log")
    if (run / "producer.log").exists() else None,
}
batch_failure = load(run / "batch.failure.json")
if batch_failure is not None:
    row.update(batch_failure)
    row["schema"] = "fhpo-cell-receipt-v1"
    if disposition in ("killed_walltime", "killed_external") and not row.get("batch_recovery_error"):
        row["disposition"] = disposition
    row["exit_code"] = int(rc) or 72
elif batch_result is not None or (env.get("FHPO_BATCH_GPUS") and disposition == "artifact_ready"):
    try:
        sys.path.insert(0, str(root / "bin"))
        from hpo_batch import validate_receipt, worker_exit_warnings
        if batch_result is None:
            raise ValueError("BATCH_RESULT_MISSING")
        if artifact_file is None:
            raise ValueError("BATCH_ARTIFACT_MISSING")
        candidate = {**row, **batch_result}
        generation = candidate["db_generation"]
        candidate.update(artifact_relative_path=str(artifact_file.relative_to(root)),
                         study_db_backup_path=generation["path"],
                         study_db_backup_sha256=generation["sha256"],
                         study_db_backup_wal_included=False)
        validate_receipt(candidate, root)
        candidate["worker_exit_warnings"] = worker_exit_warnings(candidate["workers"])
        row = candidate
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        print("fhpo: BATCH_RECEIPT_REJECTED " + str(error), file=sys.stderr)
        row.update(schema="fhpo-cell-receipt-v1", exit_code=int(rc) or 72,
                   disposition="batch_receipt_invalid:" + str(error),
                   batch_failure_reason=str(error))
temporary = run / "receipt.tmp"
with temporary.open("x") as stream:
    json.dump(row, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())
PY_RECEIPT
    mv -- "$RUN_DIR/receipt.tmp" "$RECEIPT" || return $?
    if [[ -n ${FHPO_BATCH_GPUS:-} ]]; then
        python3 -B -c 'import os,sys; fd=os.open(sys.argv[1],os.O_RDONLY); os.fsync(fd); os.close(fd)' "$RECEIPTS_DIR" || return $?
    fi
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
        printf 'fhpo: RECEIPT_WRITE_FAILED exit=%s\n' "$rc" >&2
        (( rc != 0 )) || rc=73
    fi
    exit "$rc"
}

for name in FHPO_ROOT FHPO_STAGE FHPO_CHUNK FHPO_ATTEMPT \
    SLURM_ARRAY_TASK_ID SLURM_JOB_ID SLURM_ARRAY_JOB_ID SLURMD_NODENAME; do
    [[ -n ${!name:-} ]] || fail "MISSING_INPUT=$name"
done
case "$FHPO_STAGE" in
    s0|s1|s2|s3) ;;
    *) fail "INVALID_STAGE=$FHPO_STAGE" ;;
esac
[[ $FHPO_CHUNK =~ ^[0-9]+$ ]] || fail "INVALID_CHUNK=$FHPO_CHUNK"
# CHUNK_HARD_MAX is only a runaway-resubmission bound; the planner's derived
# ceiling (derive_max_chunk, PY_PLAN) is the real per-campaign limit.
(( FHPO_CHUNK >= 1 && FHPO_CHUNK <= 64 )) || fail "CHUNK_OUT_OF_RANGE=$FHPO_CHUNK"
case "$FHPO_ATTEMPT" in
    1|2) ;;
    *) fail "INVALID_ATTEMPT=$FHPO_ATTEMPT" ;;
esac
if [[ -n ${FHPO_N_TRIALS:-} ]]; then
    [[ $FHPO_N_TRIALS =~ ^[1-9][0-9]*$ ]] || fail "INVALID_N_TRIALS=$FHPO_N_TRIALS"
fi
if [[ $SLURM_ARRAY_TASK_ID =~ ^[0-9]+$ ]]; then
    printf -v CELL_TAG 'cell-%02d' "$SLURM_ARRAY_TASK_ID"
else
    CELL_TAG=cell-invalid
fi
printf -v CHUNK_TAG 'chunk-%02d' "$FHPO_CHUNK"
if [[ $FHPO_STAGE == s0 ]]; then
    RECEIPTS_DIR=$FHPO_ROOT/receipts/preflight
else
    RECEIPTS_DIR=$FHPO_ROOT/receipts
fi
RECEIPT=$RECEIPTS_DIR/$CELL_TAG.$CHUNK_TAG.attempt-$FHPO_ATTEMPT.json
RUN_DIR=$RECEIPTS_DIR/$CELL_TAG.$CHUNK_TAG.attempt-$FHPO_ATTEMPT.d
# A chunk.attempt receipt is immutable evidence; a retry uses the next attempt.
[[ ! -e $RUN_DIR && ! -e $RECEIPT ]] || fail RECEIPT_EXISTS 65
mkdir -p -- "$RECEIPTS_DIR" || fail RECEIPTS_MKDIR_FAILED 65
mkdir -- "$RUN_DIR" || fail RECEIPT_EXISTS 65
RUN_OWNED=1
DISPOSITION=failed_setup

python3 -B - "$FHPO_ROOT" "$RUN_DIR" "$SLURM_ARRAY_TASK_ID" "$FHPO_STAGE" \
    "$FHPO_CHUNK" <<'PY_RESOLVE' || fail CELL_RESOLUTION_FAILED 65
import hashlib
import json
import re
import shlex
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
run = Path(sys.argv[2])
index_text = sys.argv[3]
stage = sys.argv[4]
chunk_index = int(sys.argv[5])
preflight = stage == "s0"


def expand_array(spec):
    indices = []
    for part in spec.split(","):
        ends = [int(value) for value in part.split("-")]
        indices.extend(range(ends[0], ends[-1] + 1))
    return indices


def resolve(template):
    return (template.replace("${ROOT}", str(root))
            .replace("<campaign-id>", campaign_id)
            .replace("chunk-CC", "chunk-%02d" % chunk_index))


def under_root(path):
    resolved = Path(path).resolve(strict=False)
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ValueError("PATH_ESCAPE=%s" % path)
    return resolved


try:
    campaign = json.loads((root / "campaign.json").read_text())
    if campaign.get("schema") != "fhpo-campaign-v1":
        raise ValueError("CAMPAIGN_SCHEMA")
    raw = (root / "manifest.json").read_bytes()
    manifest_sha = hashlib.sha256(raw).hexdigest()
    (run / "manifest.sha256").write_text(manifest_sha + "\n")
    if manifest_sha != campaign["manifest"]["sha256"]:
        raise ValueError("MANIFEST_SHA_MISMATCH")
    if not re.fullmatch(r"[0-9]+", index_text):
        raise ValueError("INVALID_ARRAY_INDEX=%s" % index_text)
    index = int(index_text)
    if not 0 <= index <= 7:
        raise ValueError("ARRAY_INDEX_OUT_OF_RANGE=%s" % index)
    campaign_id = campaign.get("campaign")
    if not (isinstance(campaign_id, str)
            and re.fullmatch(r"fhpo-[A-Za-z0-9-]+", campaign_id)):
        raise ValueError("CAMPAIGN_ID_UNBOUND")
    remote_root = campaign.get("remote", {}).get("root")
    if remote_root and Path(remote_root).resolve(strict=False) != root:
        raise ValueError("ROOT_MISMATCH=%s" % remote_root)
    stage_rows = {row["label"]: row for row in campaign["stages"]}
    if stage not in stage_rows:
        raise ValueError("STAGE_NOT_IN_CAMPAIGN=%s" % stage)
    if index not in expand_array(stage_rows[stage]["array"]):
        raise ValueError("CELL_NOT_IN_STAGE=%s" % stage)
    cell = json.loads(raw)["cells"][index]
    if cell["array_index"] != index:
        raise ValueError("CELL_INDEX_MISMATCH")
    if not preflight and cell.get("stage") != stage:
        raise ValueError("CELL_STAGE_MISMATCH=%s" % cell.get("stage"))
    if preflight:
        output_dir = under_root(resolve(cell["preflight_output_path"]))
        artifact_base = under_root(resolve(cell["preflight_artifact_path"]))
        db_path = under_root(resolve(cell["preflight_study_db_path"]))
        backup_path = under_root(resolve(cell["preflight_study_backup_template"]))
    else:
        output_dir = under_root(resolve(cell["chunk_output_template"]))
        artifact_base = under_root(resolve(cell["chunk_artifact_template"]))
        db_path = under_root(resolve(cell["expected_study_db_path"]))
        backup_path = under_root(resolve(cell["study_backup_template"]))
    expected_db = under_root(resolve(cell["expected_study_db_path"]))
    expected_name = expected_db.name[:-3] if expected_db.name.endswith(".db") \
        else expected_db.name
    study_name = cell["study_name"].replace("<campaign-id>", campaign_id)
    if study_name != expected_name:
        raise ValueError("STUDY_NAME_MISMATCH")
    if not preflight and db_path != expected_db:
        raise ValueError("STUDY_DB_PATH_MISMATCH")
    (run / "cell.json").write_text(json.dumps(cell))
    (run / "campaign.snapshot.json").write_text(json.dumps(campaign))
    (run / "paths.json").write_text(json.dumps({
        "output_dir": str(output_dir), "artifact_base": str(artifact_base),
        "study_db": str(db_path), "study_db_backup": str(backup_path),
        "campaign_id": campaign_id, "study_name": study_name}))
    fields = dict(zip(
        ("DATASET", "MODEL", "HORIZON", "SCENARIO", "PROFILE", "TRACK",
         "CELL_ID", "STUDY_NAME", "SEED", "CAMPAIGN_ID"),
        (cell["dataset"], cell["model"], cell["horizon"], cell["scenario"],
         cell["preprocessing_profile"], cell["evaluation_track"],
         cell["cell_id"], study_name, cell["seed"], campaign_id)))
    (run / "cell.env").write_text(
        "".join(k + "=" + shlex.quote(str(v)) + "\n" for k, v in fields.items()))
    (run / "source.env").write_text("PIN=%s\nTREE=%s\n" % (
        shlex.quote(campaign["compute_source"]["commit"]),
        shlex.quote(campaign["compute_source"]["tree"])))
except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
    print("fhpo: CELL_RESOLUTION_FAILED %s" % exc, file=sys.stderr)
    try:
        with (run / "failures.txt").open("a") as handle:
            handle.write("CELL_RESOLUTION_FAILED %s\n" % exc)
    except OSError:
        pass
    sys.exit(65)
PY_RESOLVE
source "$RUN_DIR/cell.env"
source "$RUN_DIR/source.env"

# STATE GUARD + chunk plan, before any gate or producer work. A resume chunk
# against a missing/corrupt/regressed study DB exits STUDY_STATE_LOST and runs
# no trials: --resume on a missing DB silently creates a fresh study, which
# would produce a plausible "second 30 trials" that no final-state check catches.
python3 -B - "$FHPO_ROOT" "$RUN_DIR" "$JOB_START" <<'PY_PLAN' || fail PLAN_FAILED 65
import json
import math
import os
import re
import shlex
import sqlite3
import sys
import time
from pathlib import Path

MARGIN_S = 1020  # 900 s USR1 grace (SBATCH --signal=B:USR1@900) + 120 s slack
CHUNK_HARD_MAX = 64  # runaway-resubmission bound; the derived ceiling is lower
ZERO_PROGRESS_SLACK = 8  # chunk indices burned without progress (setup kills,
# refused finalizes, exhausted chunks) before the derived ceiling trips
# Finalize authorization floor (D6): attempted := n_trials_total stays the
# accounting definition, but a cell may finalize only over genuinely evaluated
# trials. MIN_EVALUATED_TRIALS matches the oracle's MIN_DISTINCT_TRIALS bar;
# MIN_EVALUATED_PREFLIGHT is the first contract row (2 trials).
MIN_EVALUATED_TRIALS = 25
MIN_EVALUATED_PREFLIGHT = 2
MAX_FAILED_TRIALS = 5
# Unmeasured-cost assumptions (documented, not measured): the volve trial mean
# 54030.517 s comes from the three completed trials of campaign
# fhpo-20260916T193836Z (task-r8-budget.md); the final-evaluation proxy is the
# same document's F = 1.5 * T (one extra 3-fold pass plus a full-pool refit).
ASSUMED_TRIAL_S = 54031.0
ASSUMED_FINAL_EVAL_S = 1.5 * ASSUMED_TRIAL_S  # 81046.5 s; NOT measured
STATE_NAMES = {"COMPLETE": "complete", "PRUNED": "pruned", "FAIL": "failed",
               "RUNNING": "running", "WAITING": "waiting"}


class ContractError(Exception):
    pass


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def walltime_seconds(text):
    match = re.fullmatch(r"([0-9]+):([0-5][0-9]):([0-5][0-9])", str(text))
    if not match:
        raise ContractError("WALLTIME_INVALID=%r" % text)
    hours, minutes, seconds = map(int, match.groups())
    total = hours * 3600 + minutes * 60 + seconds
    if total <= 0:
        raise ContractError("WALLTIME_NONPOSITIVE=%r" % text)
    return total


def slurm_time_limit():
    """This job's actual Slurm TimeLimit as HH:MM:SS, or None if unknown.

    The scheduler can lower a queued job's limit after submission (for example
    `scontrol update TimeLimit=` to satisfy an association MaxWall), so the
    recorded --time is only an upper bound.
    """
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdigit():
        return None
    import subprocess
    try:
        result = subprocess.run(["squeue", "-h", "-j", job, "-o", "%l"],
                                capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):([0-5]\d):([0-5]\d)", result.stdout.strip())
    if result.returncode or match is None:
        return None
    days, hours, minutes, seconds = (int(part or 0) for part in match.groups())
    return "%d:%02d:%02d" % (days * 24 + hours, minutes, seconds)


def job_walltime(root, campaign, stage, chunk_index, attempt):
    """(time, source) of THIS job, capped by its actual Slurm limit."""
    time_text, source = submitted_walltime(root, campaign, stage, chunk_index, attempt)
    actual = slurm_time_limit()
    if actual is not None and walltime_seconds(actual) < walltime_seconds(time_text):
        return actual, "slurm:%s<%s" % (actual, source)
    return time_text, source


def submitted_walltime(root, campaign, stage, chunk_index, attempt):
    """(time, source) of THIS job: the --time its own intent submitted.

    A later walltime amendment never extends an already submitted job. With no
    intent (fixture or hand submission) the staged stage time applies;
    amendments never go below it, so it never exceeds the job's real limit.
    """
    name = os.environ.get("SLURM_JOB_NAME", "")
    path = root / "submissions" / (name + ".intent.json")
    if not re.fullmatch(r"fhpo-[A-Za-z0-9-]+", name) or not path.is_file():
        rows = [row for row in campaign["stages"] if row.get("label") == stage]
        return rows[0].get("time", campaign["slurm"]["time"]), "campaign"
    intent = load(path)
    times = [token[len("--time="):] for token in intent.get("argv", [])
             if isinstance(token, str) and token.startswith("--time=")] \
        if isinstance(intent, dict) and isinstance(intent.get("argv"), list) else []
    if not (isinstance(intent, dict) and intent.get("kind") == "intent"
            and intent.get("dry_run") is False and intent.get("job_name") == name
            and intent.get("stage") == stage and intent.get("chunk_index") == chunk_index
            and intent.get("attempt") == attempt and len(times) == 1):
        raise ContractError("JOB_INTENT_INVALID=%s" % path)
    return times[0], "intent:" + path.name


def study_trial_counts(db_path, study_name):
    """Return the five-state counts, or None when the DB cannot be trusted.

    attempted := n_trials_total counts every state, including stale RUNNING
    rows a walltime kill leaves behind; they are never replaced.
    """
    db = Path(db_path)
    if not db.is_file():
        return None
    try:
        connection = sqlite3.connect(str(db))
        try:
            integrity = connection.execute("PRAGMA integrity_check").fetchall()
            if integrity != [("ok",)]:
                return None
            rows = connection.execute(
                "SELECT t.state, COUNT(*) FROM trials t JOIN studies s "
                "ON t.study_id = s.study_id WHERE s.study_name = ? "
                "GROUP BY t.state", (study_name,)).fetchall()
        finally:
            connection.close()
    except (OSError, sqlite3.Error):
        return None
    counts = {"total": 0, "complete": 0, "pruned": 0, "failed": 0,
              "running": 0, "waiting": 0}
    for state, number in rows:
        key = STATE_NAMES.get(state)
        if key is not None:
            counts[key] += int(number)
            counts["total"] += int(number)
    return counts


def latest_prior_receipt(receipts_dir, cell_tag, chunk_index, attempt):
    pattern = re.compile(
        r"^" + re.escape(cell_tag) + r"\.chunk-([0-9]+)\.attempt-([0-9]+)\.json$")
    best = None
    directory = Path(receipts_dir)
    if not directory.is_dir():
        return None
    for path in directory.iterdir():
        match = pattern.match(path.name)
        if not match:
            continue
        key = (int(match.group(1)), int(match.group(2)))
        if key < (chunk_index, attempt) and (best is None or key > best[0]):
            best = (key, path)
    if best is None:
        return None
    return load(best[1])


def measured_cost_for(measured_cost, cell_id):
    """budget.measured_cost schema (todo 22): {"utc": ..., "cells": {<cell_id>:
    {"per_trial_s": float, "overhead_s": float, "final_eval_s": float}}; a flat
    {"per_trial_s": ...} mapping applies to every cell."""
    if measured_cost is None:
        return None
    if not isinstance(measured_cost, dict):
        raise ContractError("MEASURED_COST_INVALID")
    entry = measured_cost.get("cells", {}).get(cell_id) \
        if isinstance(measured_cost.get("cells"), dict) else None
    if entry is None:
        entry = measured_cost if "per_trial_s" in measured_cost else None
    if entry is None:
        raise ContractError("MEASURED_COST_MISSING_CELL=%s" % cell_id)
    cost = {}
    for key in ("per_trial_s", "final_eval_s", "overhead_s"):
        value = entry.get(key)
        if value is None:
            if key == "overhead_s":
                value = 0.0
            else:
                raise ContractError("MEASURED_COST_MISSING=%s" % key)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0
                or (key != "overhead_s" and value <= 0)):
            raise ContractError("MEASURED_COST_INVALID=%s" % key)
        cost[key] = float(value)
    return cost


def assumed_per_trial_s(measured_cost):
    """Largest usable per-trial cost across the measured-cost model, else the
    documented volve assumption. Lenient by design: the ceiling derivation
    tolerates a partial cost model (the strict per-cell schema is enforced by
    measured_cost_for when a chunk actually plans from it)."""
    values = []
    if isinstance(measured_cost, dict):
        cells = measured_cost.get("cells")
        entries = cells.values() if isinstance(cells, dict) else []
        for entry in entries:
            if isinstance(entry, dict):
                value = entry.get("per_trial_s")
                if (isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value) and value > 0):
                    values.append(float(value))
        flat = measured_cost.get("per_trial_s")
        if (isinstance(flat, (int, float)) and not isinstance(flat, bool)
                and math.isfinite(flat) and flat > 0):
            values.append(float(flat))
    return max(values) if values else ASSUMED_TRIAL_S


def derive_max_chunk(*, target, per_trial_s, walltime_s):
    """Derived chunk ceiling (D9): the largest legal FHPO_CHUNK index.

    A chunk always adds at least one attempted trial once it starts (a
    walltime kill leaves a stale RUNNING row that still counts), so the
    worst case is one attempted trial per chunk: `target` chunks. The
    healthy-path estimate ceil(target * per_trial_s / usable) is larger only
    when a single trial cannot fit one chunk (per_trial_s > usable), in which
    case it correctly prices the one-trial-per-chunk crawl. One extra chunk
    index covers the finalize invocation, and ZERO_PROGRESS_SLACK covers
    chunks consumed without progress. The result is additionally bounded by
    CHUNK_HARD_MAX at the call site so a runaway resubmission loop cannot
    grow without limit.
    """
    usable_s = walltime_s - MARGIN_S
    if usable_s <= 0:
        raise ContractError("WALLTIME_BELOW_MARGIN=%d" % walltime_s)
    healthy = math.ceil(target * per_trial_s / usable_s)
    return max(healthy, target) + 1 + ZERO_PROGRESS_SLACK


def campaign_preflight_target(campaign):
    """The pre-flight attempted-trial target, sourced from campaign.json
    (D7): preflight.n_trials is the single source of truth shared with the
    oracle; the argv contract's 2+1+0 row split assumes it is 3."""
    preflight_block = campaign.get("preflight")
    value = preflight_block.get("n_trials") if isinstance(
        preflight_block, dict) else None
    if (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ContractError("PREFLIGHT_N_TRIALS_INVALID=%r" % value)
    return value


def build_argv(cell, campaign_id, storage_dir, output_dir, n_trials,
               is_resume, final_eval):
    """One of the six literal argv-contract rows; --force is never emitted."""
    argv = [
        "scripts/run_optuna_hpo.py",
        "--dataset", cell["dataset"],
        "--models", cell["model"],
        "--horizon", "h7",
        "--preprocessing-profile", "A1_missing_robust",
        "--evaluation-track", "all_period",
        "--device", "cuda",
        "--campaign-id", campaign_id,
        "--no-summary", "--no-convergence-stop",
        "--storage-dir", storage_dir,
        "--output-dir", output_dir,
        "--n-trials", str(n_trials),
        "--trial-folds", "3",
    ]
    if is_resume:
        argv.append("--resume")
    argv.append("--final-eval" if final_eval else "--no-final-eval")
    return argv


def plan_chunk(*, attempted, target, is_resume, preflight, measured_cost,
               remaining_walltime_s, complete, pruned, explicit_n_trials=None,
               batch_tail_reserve_s=0):
    """Pure chunk decision. Returns a dict with kind run|finalize|
    chunk_exhausted|finalize_blocked; for run/finalize, argv fields
    n_trials/resume/final_eval.

    remaining_trials (what the cell still owes) and chunk_trials (what THIS
    invocation runs) are distinct: the argv contract's K is always
    chunk_trials, a positive integer <= remaining_trials.

    Chunk role (D11): the role is decided from study state, never from
    walltime. When attempted has reached target the chunk is the FINALIZE
    role - it runs zero trials and reserves final_eval_s + overhead_s +
    MARGIN_S. Otherwise the chunk is the TRIAL role - it reserves only
    overhead_s + MARGIN_S and runs trials until the remaining target is met
    or time runs out; it must NOT reserve final_eval_s, because the final
    evaluation gets its own dedicated allocation (the pre-flight contract's
    0-trial finalize row is the same shape). The two failure outcomes stay
    distinct: a FINALIZE chunk that lacks walltime is chunk_exhausted
    FINALIZE_NO_WALLTIME (resubmittable, D10), while a target-met study
    under the evaluated floor is finalize_blocked (terminal, D6).

    attempted := n_trials_total remains the accounting definition (a walltime
    kill must not wrongly reject a cell), but it does NOT authorize finalize:
    Optuna never reaps a stale RUNNING row, so attempted can reach target over
    materially fewer genuinely evaluated trials. Finalize requires
    complete >= 1 (best_trial needs one) and complete + pruned >= the
    evaluated floor (D6); otherwise the cell is finalize_blocked - terminal,
    not resubmittable, because no further chunk can add attempted trials.
    """
    remaining = target - attempted
    if remaining <= 0:
        # FINALIZE role: the trial target is met, so this chunk exists only
        # to run the final nested evaluation.
        evaluated = complete + pruned
        floor = MIN_EVALUATED_PREFLIGHT if preflight else max(1, target - MAX_FAILED_TRIALS)
        if complete < 1:
            return {"kind": "finalize_blocked", "role": "finalize",
                    "reason": "NO_COMPLETE_TRIALS",
                    "remaining_trials": 0, "chunk_trials": 0,
                    "complete": complete, "evaluated": evaluated,
                    "evaluated_floor": floor}
        if evaluated < floor:
            return {"kind": "finalize_blocked", "role": "finalize",
                    "reason": "INSUFFICIENT_EVALUATED=%d<%d" % (evaluated, floor),
                    "remaining_trials": 0, "chunk_trials": 0,
                    "complete": complete, "evaluated": evaluated,
                    "evaluated_floor": floor}
        # Finalize is its own invocation: --resume --final-eval --n-trials 0.
        # D10: the final evaluation is uncheckpointed and its cost is
        # extrapolated, not measured; refuse to start it when the remaining
        # walltime cannot plausibly cover it, emitting chunk_exhausted for
        # resubmission instead of burning an allocation on a doomed attempt.
        final_eval_s = (measured_cost["final_eval_s"]
                        if measured_cost is not None else ASSUMED_FINAL_EVAL_S)
        overhead_s = (measured_cost["overhead_s"]
                      if measured_cost is not None else 0.0)
        need = final_eval_s + overhead_s + MARGIN_S
        if remaining_walltime_s is not None and remaining_walltime_s < need:
            return {"kind": "chunk_exhausted", "role": "finalize",
                    "reason": "FINALIZE_NO_WALLTIME",
                    "remaining_trials": 0, "chunk_trials": 0,
                    "final_eval_s": final_eval_s, "overhead_s": overhead_s,
                    "need_s": need,
                    "final_eval_cost_source": "measured"
                    if measured_cost is not None else "assumed_proxy_1.5x_trial"}
        return {"kind": "finalize", "role": "finalize", "n_trials": 0,
                "resume": True, "final_eval": True, "remaining_trials": 0,
                "chunk_trials": 0, "cost_driven": False,
                "final_eval_s": final_eval_s, "overhead_s": overhead_s,
                "need_s": need}
    # TRIAL role: the target is unmet, so this chunk exists only to run
    # trials; the final evaluation is reserved for its own chunk.
    if remaining_walltime_s is not None and remaining_walltime_s < MARGIN_S + batch_tail_reserve_s:
        return {"kind": "chunk_exhausted", "role": "trial",
                "reason": "WALLTIME_BELOW_MARGIN",
                "remaining_trials": remaining, "chunk_trials": 0}
    reserve_s = None
    if preflight:
        # Pre-flight K and final-eval are fixed by the argv contract, never
        # cost-derived: first chunk runs 2 trials WITH the final refit, resume
        # chunks run 1 trial without it, finalize runs 0 trials with it.
        k = 1 if is_resume else 2
        mode = "preflight"
    elif measured_cost is None:
        # Bootstrap rule: no measured cost yet (pre-flight and the first
        # science chunk before todo 22), so K is the explicit --n-trials
        # argument and the job runs the loop exactly once.
        k = explicit_n_trials if explicit_n_trials is not None else remaining
        mode = "bootstrap"
    else:
        # D11: a TRIAL chunk reserves only overhead + margin. Reserving
        # final_eval_s here made every chunk NO_TRIAL_FITS at the measured
        # costs - no trial could ever start.
        reserve_s = measured_cost["overhead_s"] + MARGIN_S + batch_tail_reserve_s
        if remaining_walltime_s is None:
            raise ContractError("WALLTIME_REQUIRED_FOR_COST_PLAN")
        fit = int((remaining_walltime_s - reserve_s)
                  // measured_cost["per_trial_s"])
        if fit < 1:
            return {"kind": "chunk_exhausted", "role": "trial",
                    "reason": "NO_TRIAL_FITS",
                    "remaining_trials": remaining, "chunk_trials": 0,
                    "reserve_s": reserve_s, "cost_driven": True}
        k = fit
        mode = "cost"
    k = min(k, remaining)
    if k < 1:
        raise ContractError("CHUNK_TRIALS_NONPOSITIVE")
    result = {"kind": "run", "role": "trial", "n_trials": k,
              "resume": is_resume,
              "final_eval": preflight and not is_resume,
              "remaining_trials": remaining, "reserve_s": reserve_s,
              "chunk_trials": k, "cost_driven": mode == "cost", "mode": mode}
    if batch_tail_reserve_s:
        result["batch_tail_reserve_s"] = batch_tail_reserve_s
        result["training_budget_s"] = (max(0, remaining_walltime_s - (reserve_s or MARGIN_S + batch_tail_reserve_s))
                                       if remaining_walltime_s is not None else None)
    return result


def state_guard(*, db_path, study_name, chunk_index, attempt,
                prev_receipt_required, prev_attempted_cumulative):
    """Return (lost_reason_or_None, counts, is_resume).

    Resume chunks require the study DB to exist, pass PRAGMA integrity_check,
    and hold at least as many attempted trials as the previous receipt
    recorded; anything else is STUDY_STATE_LOST and runs zero trials.
    """
    db_exists = Path(db_path).is_file()
    if not db_exists:
        if prev_receipt_required or (prev_attempted_cumulative or 0) > 0:
            return "STUDY_DB_MISSING", None, False
        return None, {"total": 0, "complete": 0, "pruned": 0, "failed": 0,
                      "running": 0, "waiting": 0}, False
    counts = study_trial_counts(db_path, study_name)
    if counts is None:
        return "INTEGRITY_CHECK_FAILED", None, True
    if prev_attempted_cumulative is not None and \
            counts["total"] < prev_attempted_cumulative:
        return "ATTEMPTED_REGRESSED", counts, True
    if chunk_index == 1 and attempt == 1 and counts["total"] > 0:
        # A first chunk must start from an empty study; a populated DB here is
        # namespace contamination, not resumable state.
        return "UNEXPECTED_STUDY_DB", counts, True
    return None, counts, True


def main():
    root = Path(sys.argv[1]).resolve()
    run = Path(sys.argv[2])
    job_start = float(sys.argv[3])
    env = os.environ
    stage = env["FHPO_STAGE"]
    chunk_index = int(env["FHPO_CHUNK"])
    attempt = int(env["FHPO_ATTEMPT"])
    index_text = env["SLURM_ARRAY_TASK_ID"]
    cell_tag = ("cell-%02d" % int(index_text)
                if re.fullmatch(r"[0-9]+", index_text) else "cell-invalid")
    cell = load(run / "cell.json")
    paths = load(run / "paths.json")
    campaign = load(run / "campaign.snapshot.json")
    if not (isinstance(cell, dict) and isinstance(paths, dict)
            and isinstance(campaign, dict)):
        raise ContractError("RESOLUTION_STATE_MISSING")
    study_name = paths.get("study_name") or cell["study_name"]
    preflight = stage == "s0"
    receipts_dir = root / "receipts/preflight" if preflight \
        else root / "receipts"
    prev_required = chunk_index > 1 or attempt > 1
    prior = latest_prior_receipt(receipts_dir, cell_tag, chunk_index, attempt)
    db_exists = Path(paths["study_db"]).is_file()
    if prev_required and prior is None and (db_exists or chunk_index > 1):
        # Continuity cannot be verified: either a DB of unknown provenance or
        # a later chunk with no recorded predecessor.
        lost = "PRIOR_RECEIPT_MISSING" if db_exists else "STUDY_DB_MISSING"
        counts, is_resume, prev_attempted = None, False, None
    elif prev_required and prior is None:
        # Chunk-1 retry whose first attempt died before creating the study DB
        # and left no receipt: nothing exists to resume, so the first-chunk
        # row applies.
        lost, is_resume, prev_attempted = None, False, None
        counts = {"total": 0, "complete": 0, "pruned": 0, "failed": 0,
                  "running": 0, "waiting": 0}
    else:
        prev_attempted = prior.get("attempted_cumulative") if prior else None
        if prev_attempted is not None and (
                isinstance(prev_attempted, bool)
                or not isinstance(prev_attempted, int) or prev_attempted < 0):
            lost, counts, is_resume = "PRIOR_RECEIPT_INVALID", None, False
        else:
            lost, counts, is_resume = state_guard(
                db_path=paths["study_db"], study_name=study_name,
                chunk_index=chunk_index, attempt=attempt,
                prev_receipt_required=prev_required,
                prev_attempted_cumulative=prev_attempted)
    if lost is not None:
        plan = {"kind": "study_state_lost", "reason": lost,
                "attempted": None if counts is None else counts["total"],
                "prev_attempted_cumulative": prev_attempted}
        (run / "plan.json").write_text(json.dumps(plan, sort_keys=True))
        (run / "plan.env").write_text(
            "PLAN_KIND=study_state_lost\nPLAN_REASON=%s\n"
            % shlex.quote(lost))
        print("fhpo: STUDY_STATE_LOST %s" % lost, file=sys.stderr)
        return
    attempted = counts["total"]
    target = campaign_preflight_target(campaign) if preflight \
        else int(campaign["science"]["n_trials"])
    measured_cost_raw = campaign.get("budget", {}).get("measured_cost")
    measured = measured_cost_for(measured_cost_raw, cell["cell_id"])
    walltime, walltime_source = job_walltime(root, campaign, stage, chunk_index, attempt)
    limit_s = walltime_seconds(walltime)
    # D9: the chunk ceiling is derived from the campaign's trial target and
    # per-trial cost (measured when present, else the documented assumption),
    # never a bare constant; exceeding CHUNK_HARD_MAX means the campaign
    # itself is infeasible, which fails loudly instead of silently clamping.
    max_chunk = derive_max_chunk(
        target=target, per_trial_s=assumed_per_trial_s(measured_cost_raw),
        walltime_s=limit_s)
    if max_chunk > CHUNK_HARD_MAX:
        raise ContractError("DERIVED_MAX_CHUNK_EXCEEDS_HARD_MAX=%d>%d"
                            % (max_chunk, CHUNK_HARD_MAX))
    if chunk_index > max_chunk:
        raise ContractError("CHUNK_BEYOND_DERIVED_MAX=%d>%d"
                            % (chunk_index, max_chunk))
    remaining_walltime = max(0, int(limit_s - (time.time() - job_start)))
    explicit = env.get("FHPO_N_TRIALS")
    explicit = int(explicit) if explicit else None
    batch_tail = 0
    if env.get("FHPO_BATCH_GPUS"):
        sys.path.insert(0, str(root / "bin"))
        from hpo_batch import BATCH_TAIL_RESERVE_S
        batch_tail = BATCH_TAIL_RESERVE_S
    plan = plan_chunk(
        attempted=attempted, target=target, is_resume=is_resume,
        preflight=preflight, measured_cost=measured,
        remaining_walltime_s=remaining_walltime,
        complete=counts["complete"], pruned=counts["pruned"],
        explicit_n_trials=explicit, batch_tail_reserve_s=batch_tail)
    if batch_tail and plan.get("training_budget_s") is not None:
        plan["training_deadline_epoch_s"] = time.time() + plan["training_budget_s"]
    plan["trials_at_chunk_start"] = attempted
    plan["attempted"] = attempted
    plan["target"] = target
    plan["remaining_walltime_s"] = remaining_walltime
    plan["walltime_s"] = limit_s
    plan["walltime_source"] = walltime_source
    (run / "plan.json").write_text(json.dumps(plan, sort_keys=True))
    if plan["kind"] in ("run", "finalize"):
        argv = build_argv(
            cell, paths["campaign_id"], str(Path(paths["study_db"]).parent),
            paths["output_dir"], plan["n_trials"], plan["resume"],
            plan["final_eval"])
        (run / "argv.json").write_text(json.dumps(argv))
        (run / "argv.nul").write_bytes(
            b"".join(arg.encode() + b"\0" for arg in argv))
    (run / "plan.env").write_text("".join(
        "%s=%s\n" % (key, shlex.quote(str(value))) for key, value in (
            ("PLAN_KIND", plan["kind"]),
            ("PLAN_ROLE", plan.get("role", "")),
            ("PLAN_REASON", plan.get("reason", "")),
            ("PLAN_FINAL_EVAL", plan.get("final_eval", "")),
            ("PLAN_N_TRIALS", plan.get("n_trials", "")),
            ("OUTPUT_DIR", paths["output_dir"]),
            ("STUDY_DB", paths["study_db"]),
            ("STUDY_DB_BACKUP", paths["study_db_backup"]))))


try:
    main()
except ContractError as exc:
    print("fhpo: PLAN_FAILED %s" % exc, file=sys.stderr)
    try:
        with (Path(sys.argv[2]) / "failures.txt").open("a") as handle:
            handle.write("PLAN_FAILED %s\n" % exc)
    except OSError:
        pass
    sys.exit(65)
except (OSError, ValueError, KeyError, TypeError) as exc:
    print("fhpo: PLAN_FAILED %s" % exc, file=sys.stderr)
    try:
        with (Path(sys.argv[2]) / "failures.txt").open("a") as handle:
            handle.write("PLAN_FAILED %s\n" % exc)
    except OSError:
        pass
    sys.exit(65)
PY_PLAN
source "$RUN_DIR/plan.env"
case "$PLAN_KIND" in
    study_state_lost)
        DISPOSITION=STUDY_STATE_LOST
        fail "STUDY_STATE_LOST=$PLAN_REASON" 74 ;;
    finalize_blocked)
        # Terminal: attempted reached target but the COMPLETE/evaluated floor
        # is unmet, so no later chunk can ever authorize a finalize.
        DISPOSITION=finalize_blocked
        fail "FINALIZE_BLOCKED=$PLAN_REASON" 74 ;;
    chunk_exhausted)
        DISPOSITION=chunk_exhausted
        printf 'CHUNK_EXHAUSTED=%s\n' "$PLAN_REASON"
        exit 0 ;;
    run|finalize) ;;
    *) fail "PLAN_KIND_INVALID=$PLAN_KIND" 65 ;;
esac
mapfile -d '' -t argv < "$RUN_DIR/argv.nul"
(( ${#argv[@]} > 0 )) || fail ARGV_EMPTY 65

host_gate() {
    python3 -B - "$FHPO_ROOT" "$RUN_DIR" "$GATE" <<'PY_HOST_GATE'
import hashlib
import json
import sys
from pathlib import Path

root, run = Path(sys.argv[1]), Path(sys.argv[2])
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
            rows.append({"path": path,
                         "sha256": sha(root / "data/processed" / relative)})
        actual = hashlib.sha256(json.dumps(
            rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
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
    print("fhpo: %s_FAILED %s" % (gate, exc), file=sys.stderr)
    sys.exit(codes[gate])
print(gate + "=passed")
PY_HOST_GATE
}
GATE=SIF_GATE
host_gate || fail SIF_GATE_FAILED 66
GATE=DATA_GATE
host_gate || fail DATA_GATE_FAILED 69
GATE=CONFIG_GATE
host_gate || fail CONFIG_GATE_FAILED 68
GATE=DISK_GATE
free=$(df -PB1 "$FHPO_ROOT" | awk 'NR==2{print $4}') || fail DISK_QUERY_FAILED 71
[[ $free =~ ^[0-9]+$ ]] || fail DISK_QUERY_INVALID 71
(( free >= 10000000000 )) || fail DISK_SPACE_INSUFFICIENT 71
printf 'DISK_GATE=passed\n'

mkdir -p -- "$OUTPUT_DIR" "$(dirname "$STUDY_DB")" \
    "$(dirname "$STUDY_DB_BACKUP")" "$FHPO_ROOT/mlruns" \
    || { DISPOSITION=failed_execution; fail OUTPUT_MKDIR_FAILED 72; }

container=(singularity exec --nv --no-home --cleanenv --pwd /compute
    --bind "$FHPO_ROOT/checkout:/compute:ro"
    --bind "$FHPO_ROOT/data/processed:/compute/data/processed:ro"
    --bind "$FHPO_ROOT:$FHPO_ROOT:rw"
    "$FHPO_ROOT/sif/offshore-dl_train.sif"
    env PYTHONPATH=/compute/src OFFSHORE_DL_SOURCE_COMMIT="$PIN"
    PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=42
    MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=true
    "MLFLOW_TRACKING_URI=file://$FHPO_ROOT/mlruns" /opt/venv/bin/python -s)
if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf 'SOURCE_GATE_ARGV:'; printf ' %q' "${container[@]}" "$FHPO_ROOT/bin/source_gate.py" "$PIN" "$TREE"; printf '\n'
    printf 'SCIENCE_ARGV:'; printf ' %q' "${container[@]}" "${argv[@]}"; printf '\n'
    unset GATE
    DISPOSITION=dry_run
    printf 'DRY_RUN=passed\n'
    exit 0
fi
GATE=SOURCE_GATE
source_output=$("${container[@]}" "$FHPO_ROOT/bin/source_gate.py" "$PIN" "$TREE") || fail SOURCE_GATE_FAILED 67
printf '%s\n' "$source_output"
[[ $source_output == "SOURCE_GATE=passed $PIN $TREE" ]] || fail SOURCE_GATE_OUTPUT_INVALID 67
SOURCE_CLEAN=true
COMPUTE_COMMIT=$PIN
COMPUTE_TREE=$TREE
GATE=GPU_GATE
if [[ -z ${FHPO_BATCH_GPUS:-} ]]; then
gpu_output=$("${container[@]}" "$FHPO_ROOT/bin/gpu_gate.py") || fail GPU_GATE_FAILED 70
printf '%s\n' "$gpu_output"
[[ $gpu_output == 'GPU_GATE=passed '?* ]] || fail GPU_GATE_OUTPUT_INVALID 70
GPU_NAME=${gpu_output#GPU_GATE=passed }
else
    GPU_NAME=H100-per-worker-verified
fi
unset GATE
PHASE=science

# Runtime identity for the receipt; non-fatal because the producer itself
# surfaces a missing dependency with a traceback.
"${container[@]}" -B -c '
import importlib.metadata, json, sys
row = {}
for name in ("optuna", "torch"):
    try:
        row[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        row[name] = None
try:
    import torch
    row["cuda"] = torch.version.cuda
except Exception:
    row["cuda"] = None
json.dump(row, open(sys.argv[1], "w"), sort_keys=True)
' "$RUN_DIR/versions.json" 2>/dev/null || printf 'fhpo: VERSION_PROBE_FAILED\n' >&2

START=$(date -u +%s)
if [[ -n ${FHPO_BATCH_GPUS:-} ]]; then
    setsid python3 -B "$FHPO_ROOT/bin/hpo_batch.py" "$FHPO_ROOT" "$RUN_DIR" \
        --gpus "$FHPO_BATCH_GPUS" > "$RUN_DIR/producer.log" 2>&1 &
else
    setsid "${container[@]}" "${argv[@]}" > "$RUN_DIR/producer.log" 2>&1 &
fi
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

# The artifact is evidence only after its contents check out; existence alone
# collides with the error-payload path.
check_rc=0
python3 -B - "$RUN_DIR" <<'PY_CHECK' || check_rc=$?
import hashlib
import json
import math
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def fail(reason):
    print("fhpo: ARTIFACT_CHECK_FAILED %s" % reason, file=sys.stderr)
    sys.exit(72)


paths = load(run / "paths.json")
plan = load(run / "plan.json")
if not (isinstance(paths, dict) and isinstance(plan, dict)):
    fail("STATE_MISSING")
base = Path(paths["artifact_base"])
candidates = []
authority_path = base.with_name(base.stem + ".hpo-authority.json")
authority = load(authority_path)
if isinstance(authority, dict) and isinstance(authority.get("artifact_name"), str):
    candidates.append(base.with_name(authority["artifact_name"]))
candidates.append(base)
candidates.extend(sorted(
    base.parent.glob(base.stem + ".hpo-v*.json"),
    key=lambda p: [int(t) if t.isdigit() else t
                   for t in re.split(r"([0-9]+)", p.name)]))
artifact_path = next((p for p in candidates if p.is_file()), None)
if artifact_path is None:
    fail("ARTIFACT_MISSING=%s" % base)
artifact = load(artifact_path)
if not isinstance(artifact, dict):
    fail("ARTIFACT_UNREADABLE=%s" % artifact_path)
if artifact.get("artifact_kind") != "hpo_model_result":
    fail("ARTIFACT_KIND=%r" % artifact.get("artifact_kind"))
if artifact.get("final_eval") is not plan["final_eval"]:
    fail("FINAL_EVAL_FLAG=%r" % artifact.get("final_eval"))
expected_status = "complete" if plan["final_eval"] else "incomplete"
if artifact.get("validation_status") != expected_status:
    fail("VALIDATION_STATUS=%r" % artifact.get("validation_status"))
if artifact.get("claim_grade") is not plan["final_eval"]:
    fail("CLAIM_GRADE=%r" % artifact.get("claim_grade"))
hpo = artifact.get("hpo")
if not isinstance(hpo, dict):
    fail("HPO_BLOCK_MISSING")
if not isinstance(hpo.get("n_trials_total"), int):
    fail("N_TRIALS_TOTAL_MISSING")
if plan["final_eval"]:
    metrics = artifact.get("test_metrics")
    mae = metrics.get("mae") if isinstance(metrics, dict) else None
    if not (isinstance(mae, (int, float)) and not isinstance(mae, bool)
            and math.isfinite(mae)):
        fail("TEST_MAE_NOT_FINITE")
digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
(run / "check.json").write_text(json.dumps(
    {"artifact_path": str(artifact_path), "artifact_sha256": digest,
     "n_trials_total": hpo["n_trials_total"]}, sort_keys=True))
PY_CHECK
if (( check_rc != 0 )); then
    DISPOSITION=failed_execution
    fail "ARTIFACT_CHECK_FAILED=$check_rc" 72
fi
# A clean chunk is artifact_ready whether or not it carried the final
# evaluation; the receipt's final_eval flag and attempted_cumulative tell the
# orchestrator whether the cell is done or needs chunk CC+1.
DISPOSITION=artifact_ready
printf 'ARTIFACT_READY cell=%s chunk=%s final_eval=%s\n' \
    "$CELL_TAG" "$CHUNK_TAG" "$PLAN_FINAL_EVAL"
exit 0
