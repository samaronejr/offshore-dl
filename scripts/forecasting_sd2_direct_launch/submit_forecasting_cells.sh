#!/usr/bin/env bash
# submit_forecasting_cells.sh - login-node submitter for one forecasting campaign stage.
#
# Usage: submit_forecasting_cells.sh <ROOT> <s1|s2a|s2b|s3> [--retry <idx,idx,...>] [--dry-run]
#
# Runs ON the SDumont2nd login node. It renders the campaign Slurm contract for
# one stage, records an intent row before touching sbatch, submits exactly once,
# and reconciles an ambiguous sbatch response instead of inventing a job id.
#
# Exit codes:
#   64 usage / argument error            74 AMBIENT_SBATCH_ENV
#   65 campaign or staging input         75 SUBMIT_LOCKED
#   73 unusable squeue/sacct response    76 INFRA_DEFECT
#      (fail closed: never submit on     77 ALREADY_QUEUED
#       an unknown queue state)          78 SLOTS_INSUFFICIENT
#                                        79 SBATCH_REFUSED
#                                        80 UNKNOWN_SBATCH_RESPONSE
#                                        81 GO_REQUIRED
#                                        82 RETRY_AUTHORIZATION_REQUIRED
#                                        83 RETRY_INELIGIBLE

set -euo pipefail
umask 077

fail() { printf 'fsd2: %s\n' "$1" >&2; exit "${2:-64}"; }

CAMPAIGN_PY='
import json, re, sys
path, stage = sys.argv[1], sys.argv[2]


def die(message, code):
    sys.stderr.write("fsd2: " + message + "\n")
    raise SystemExit(code)


try:
    with open(path, "rb") as handle:
        campaign = json.loads(handle.read())
except (OSError, ValueError) as error:
    die("CAMPAIGN_UNREADABLE=" + path + " " + str(error), 65)
if not isinstance(campaign, dict) or campaign.get("schema") != "fsd2-campaign-v1":
    die("CAMPAIGN_SCHEMA=" + str(campaign.get("schema") if isinstance(campaign, dict) else None), 65)
if not isinstance(campaign.get("stages"), list):
    die("CAMPAIGN_FIELD_INVALID=stages", 65)
stages = [row for row in campaign["stages"] if isinstance(row, dict) and row.get("label") == stage]
if len(stages) != 1:
    die("STAGE_NOT_IN_CAMPAIGN=" + stage, 65)
row, slurm, retry = stages[0], campaign.get("slurm", {}), campaign.get("retry", {})
if not isinstance(slurm, dict) or not isinstance(retry, dict):
    die("CAMPAIGN_FIELD_MISSING=slurm|retry", 65)
dispositions = retry.get("retry_dispositions")
if not isinstance(dispositions, list) or not dispositions:
    die("CAMPAIGN_FIELD_MISSING=retry.retry_dispositions", 65)
fields = [
    ("campaign", campaign.get("campaign")),
    ("stages.array", row.get("array")),
    ("stages.limit", row.get("limit")),
    ("slurm.account", slurm.get("account")),
    ("slurm.partition", slurm.get("partition")),
    ("slurm.qos", slurm.get("qos")),
    ("slurm.cpus_per_task", slurm.get("cpus_per_task")),
    ("slurm.gres", slurm.get("gres")),
    ("slurm.mem", slurm.get("mem")),
    ("slurm.time", slurm.get("time")),
    ("slurm.exclude", slurm.get("exclude")),
    ("slurm.signal", slurm.get("signal")),
    ("slurm.max_submit_pu", slurm.get("max_submit_pu")),
]
values = {}
for name, value in fields:
    if isinstance(value, bool) or value is None:
        die("CAMPAIGN_FIELD_MISSING=" + name, 65)
    text = str(value)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@%+/=-]*", text):
        die("CAMPAIGN_FIELD_INVALID=" + name + " " + text, 65)
    values[name] = text
if not re.fullmatch(r"[0-9]+-[0-9]+", values["stages.array"]):
    die("CAMPAIGN_FIELD_INVALID=stages.array " + values["stages.array"], 65)
for name in ("stages.limit", "slurm.cpus_per_task", "slurm.max_submit_pu"):
    if not re.fullmatch(r"[1-9][0-9]*", values[name]):
        die("CAMPAIGN_FIELD_INVALID=" + name + " " + values[name], 65)
gate = row.get("gate")
if gate is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(gate)):
    die("CAMPAIGN_FIELD_INVALID=stages.gate " + str(gate), 65)
for name in ("campaign", "stages.array", "stages.limit"):
    print(values[name])
print("" if gate is None else gate)
for name in fields[3:]:
    print(values[name[0]])
print(",".join(str(item) for item in dispositions))
'

STAGING_PY='
import hashlib, json, os, sys
root = sys.argv[1]


def die(message, code):
    sys.stderr.write("fsd2: " + message + "\n")
    raise SystemExit(code)


receipt_path = os.path.join(root, "staging-receipt.json")
if not os.path.isfile(receipt_path):
    die("STAGING_RECEIPT_REQUIRED=" + receipt_path, 65)
try:
    with open(receipt_path, "rb") as handle:
        receipt = json.loads(handle.read())
except (OSError, ValueError) as error:
    die("STAGING_RECEIPT_UNREADABLE=" + receipt_path + " " + str(error), 65)
if not isinstance(receipt, dict):
    die("STAGING_RECEIPT_INVALID=" + receipt_path, 65)
batch_path = os.path.join(root, "bin", "slurm_forecasting_cell.sh")
if not os.path.isfile(batch_path):
    die("BATCH_SCRIPT_REQUIRED=" + batch_path, 65)
with open(batch_path, "rb") as handle:
    actual = hashlib.sha256(handle.read()).hexdigest()
expected = receipt.get("bin", {}).get("slurm_forecasting_cell.sh") if isinstance(receipt.get("bin"), dict) else None
if expected != actual:
    die("BATCH_SHA256_MISMATCH expected=" + str(expected) + " actual=" + actual, 65)
utc = receipt.get("utc")
if not isinstance(utc, str) or not utc:
    die("STAGING_RECEIPT_UTC=" + str(utc), 65)
print(utc)
'

GO_PY='
import json, os, sys
path = sys.argv[1]
present = 0
if os.path.isfile(path):
    try:
        with open(path, "rb") as handle:
            present = int(json.loads(handle.read()).get("decision") == "GO")
    except (OSError, ValueError, AttributeError) as error:
        sys.stderr.write("fsd2: GO_UNREADABLE=" + path + " " + str(error) + "\n")
print(present)
'

RETRY_PY='
import json, os, re, sys
root, campaign, stage, job, requested, dispositions, array_range = sys.argv[1:8]


def die(message, code):
    sys.stderr.write("fsd2: " + message + "\n")
    raise SystemExit(code)


path = os.path.join(root, "submissions", job + ".retry-authorization.json")
if not os.path.isfile(path):
    die("RETRY_AUTHORIZATION_REQUIRED=" + path, 82)
try:
    with open(path, "rb") as handle:
        auth = json.loads(handle.read())
except (OSError, ValueError) as error:
    die("RETRY_AUTHORIZATION_UNREADABLE=" + path + " " + str(error), 82)
if not isinstance(auth, dict) or auth.get("schema") != "fsd2-retry-authorization-v1":
    die("RETRY_AUTHORIZATION_SCHEMA=" + str(auth.get("schema") if isinstance(auth, dict) else None), 82)
if auth.get("campaign") != campaign:
    die("RETRY_AUTHORIZATION_CAMPAIGN=" + str(auth.get("campaign")), 82)
# Authorization is issued for the parent stage, not the retry job label.
if auth.get("stage") != stage:
    die("RETRY_AUTHORIZATION_STAGE=" + str(auth.get("stage")), 82)
authorized = auth.get("indices")
if not isinstance(authorized, list) or not authorized or any(type(index) is not int for index in authorized):
    die("RETRY_AUTHORIZATION_INDICES=" + str(authorized), 82)
reasons, validated = auth.get("reasons"), auth.get("validated_sha256")
if not isinstance(reasons, dict) or not isinstance(validated, dict):
    die("RETRY_AUTHORIZATION_INCOMPLETE=reasons|validated_sha256", 82)
asked = [int(item) for item in requested.split(",")]
for index in asked:
    if index not in authorized:
        die("RETRY_INELIGIBLE " + str(index) + " not_authorized", 83)
for index in authorized:
    if index not in asked:
        die("RETRY_INELIGIBLE " + str(index) + " authorized_but_not_requested", 83)
if asked != authorized:
    die("RETRY_INELIGIBLE " + str(asked[0]) + " authorization_order", 83)
low, high = (int(item) for item in array_range.split("-"))
for position, index in enumerate(asked):
    if position and index <= asked[position - 1]:
        die("RETRY_INELIGIBLE " + str(index) + " not_increasing", 83)
    if not low <= index <= high:
        die("RETRY_INELIGIBLE " + str(index) + " outside_stage_range", 83)
    if not re.fullmatch(r"[0-9a-f]{64}", str(validated.get(str(index)))):
        die("RETRY_AUTHORIZATION_INCOMPLETE=validated_sha256." + str(index), 82)


def receipt(index, attempt):
    return os.path.join(root, "receipts", "cell-%02d.attempt-%d.json" % (index, attempt))


observed = {}
for index in asked:
    first = receipt(index, 1)
    if not os.path.isfile(first):
        die("RETRY_INELIGIBLE " + str(index) + " missing_attempt_1_receipt", 83)
    try:
        with open(first, "rb") as handle:
            observed[index] = json.loads(handle.read()).get("disposition")
    except (OSError, ValueError, AttributeError) as error:
        die("RETRY_INELIGIBLE " + str(index) + " unreadable_receipt " + str(error), 83)
# An infrastructure gate failure is never retried: it is reported and stops the run.
for index in asked:
    if str(observed[index]).startswith("gate_failed:"):
        die("INFRA_DEFECT " + str(index) + " " + str(observed[index]), 76)
allowed = dispositions.split(",")
for index in asked:
    if os.path.exists(receipt(index, 2)):
        die("RETRY_INELIGIBLE " + str(index) + " attempt_2_receipt_exists", 83)
    disposition, reason = observed[index], reasons.get(str(index))
    if disposition in allowed:
        if reason != "batch:" + str(disposition):
            die("RETRY_INELIGIBLE " + str(index) + " reason=" + str(reason), 83)
    elif disposition == "artifact_ready":
        if reason != "oracle_rejected":
            die("RETRY_INELIGIBLE " + str(index) + " reason=" + str(reason), 83)
    else:
        die("RETRY_INELIGIBLE " + str(index) + " disposition=" + str(disposition), 83)
'

RECORD_PY='
import datetime, hashlib, json, os, sys
root, kind, campaign, stage, job, extra = sys.argv[1:7]
argv = sys.argv[8:] if len(sys.argv) > 7 and sys.argv[7] == "--" else []
extra = json.loads(extra)
row = {
    "kind": kind,
    "campaign": campaign,
    "stage": stage,
    "job_name": job,
    "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}


def digest(*parts):
    with open(os.path.join(root, *parts), "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def captured(stream):
    path = os.path.join(root, "submissions", job + ".sbatch." + stream)
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8", "replace")


if kind == "intent":
    row.update(
        argv=argv,
        ntasks=extra["ntasks"],
        queued_before=extra["queued_before"],
        free_before=extra["free_before"],
        campaign_sha256=digest("campaign.json"),
        batch_sha256=digest("bin", "slurm_forecasting_cell.sh"),
    )
elif kind == "submitted":
    row.update(job_id=extra["job_id"], reconciled=extra["reconciled"])
elif kind == "refused":
    row.update(rc=extra["rc"], label=extra["label"], stderr=captured("stderr"))
elif kind == "unknown":
    row.update(stdout=captured("stdout"), stderr=captured("stderr"))
else:
    sys.stderr.write("fsd2: UNKNOWN_RECORD_KIND=" + kind + "\n")
    raise SystemExit(65)
line = json.dumps(row, sort_keys=True, separators=(",", ":"))
directory = os.path.join(root, "submissions")
target = os.path.join(directory, job + "." + kind + ".json")
# A prior intent may have reached Slurm before accounting became visible. Never
# overwrite that evidence or submit the same named attempt again on a rerun.
if kind == "intent" and os.path.exists(target):
    sys.stderr.write("fsd2: UNKNOWN_SBATCH_RESPONSE job=" + job + " existing_intent\n")
    raise SystemExit(80)
temporary = target + ".tmp"
with open(temporary, "w", encoding="utf-8") as handle:
    handle.write(line + "\n")
    handle.flush()
    os.fsync(handle.fileno())
os.replace(temporary, target)
with open(os.path.join(root, "submissions.jsonl"), "a", encoding="utf-8") as handle:
    handle.write(line + "\n")
    handle.flush()
    os.fsync(handle.fileno())
for path in (directory, root):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
print(row["utc"])
'

SACCT_BOUND_PY='
import datetime, sys
# sacct reads -S in the cluster local timezone and rejects a trailing Z, so
# every bound is emitted as a naive local timestamp of this login node.
stamp = datetime.datetime.fromisoformat(sys.argv[1].replace("Z", "+00:00"))
shift = int(sys.argv[2]) if len(sys.argv) > 2 else 60
print((stamp - datetime.timedelta(seconds=shift)).astimezone().strftime("%Y-%m-%dT%H:%M:%S"))
'

(( $# >= 2 )) || fail "USAGE submit_forecasting_cells.sh <ROOT> <s1|s2a|s2b|s3> [--retry <idx,idx,...>] [--dry-run]" 64
ROOT=$1
STAGE=$2
shift 2
RETRY_LIST=
DRY_RUN=0
while (( $# )); do
    case $1 in
        --retry)
            (( $# >= 2 )) || fail "MISSING_VALUE=--retry" 64
            [[ -z $RETRY_LIST ]] || fail "DUPLICATE_OPTION=--retry" 64
            RETRY_LIST=$2
            [[ -n $RETRY_LIST ]] || fail "BAD_RETRY_LIST=empty" 64
            shift 2 ;;
        --dry-run)
            DRY_RUN=1
            shift ;;
        *) fail "UNKNOWN_ARGUMENT=$1" 64 ;;
    esac
done
case $STAGE in
    s1|s2a|s2b|s3) ;;
    *) fail "BAD_STAGE=$STAGE" 64 ;;
esac
[[ -d $ROOT ]] || fail "ROOT_ABSENT=$ROOT" 64
# --export is comma separated, so a comma in the root would inject a variable.
[[ $ROOT != *,* && $ROOT != *$'\n'* ]] || fail "INVALID_ROOT=$ROOT" 64
if [[ -n $RETRY_LIST ]]; then
    [[ $RETRY_LIST =~ ^[0-9]+(,[0-9]+)*$ ]] || fail "BAD_RETRY_LIST=$RETRY_LIST" 64
fi

campaign_fields=$(python3 -B -c "$CAMPAIGN_PY" "$ROOT/campaign.json" "$STAGE") || exit $?
mapfile -t FIELDS <<< "$campaign_fields"
(( ${#FIELDS[@]} == 15 )) || fail "CAMPAIGN_FIELD_MISSING=count ${#FIELDS[@]}" 65
CAMPAIGN=${FIELDS[0]}
ARRAY=${FIELDS[1]}
LIMIT=${FIELDS[2]}
GATE=${FIELDS[3]}
ACCOUNT=${FIELDS[4]}
PARTITION=${FIELDS[5]}
QOS=${FIELDS[6]}
CPUS=${FIELDS[7]}
GRES=${FIELDS[8]}
MEM=${FIELDS[9]}
TIME=${FIELDS[10]}
EXCLUDE=${FIELDS[11]}
SIGNAL=${FIELDS[12]}
MAX_SUBMIT_PU=${FIELDS[13]}
RETRY_DISPOSITIONS=${FIELDS[14]}

# Slurm SBATCH_* environment overrides the argv this submitter renders and journals.
for name in ${!SBATCH_@}; do fail "AMBIENT_SBATCH_ENV=$name" 74; done

exec 9> "$ROOT/.submit.lock"
flock -n 9 || fail "SUBMIT_LOCKED=$ROOT/.submit.lock" 75

[[ -d $ROOT/submissions ]] || fail "SUBMISSIONS_DIR_MISSING=$ROOT/submissions" 65
STAGING_UTC=$(python3 -B -c "$STAGING_PY" "$ROOT") || exit $?

GO_PRESENT=0
if [[ -n $GATE ]]; then
    GO_PRESENT=$(python3 -B -c "$GO_PY" "$ROOT/$GATE") || exit $?
fi
if [[ -n $GATE ]] && (( ! DRY_RUN && ! GO_PRESENT )); then
    fail "GO_REQUIRED=$ROOT/$GATE" 81
fi

if [[ -n $RETRY_LIST ]]; then
    STAGE_LABEL=r$STAGE
    LIMIT=6
    ARRAY_SPEC=$RETRY_LIST%$LIMIT
    ATTEMPT=2
    NTASKS=$(awk -F, '{print NF}' <<< "$RETRY_LIST")
else
    STAGE_LABEL=$STAGE
    ARRAY_SPEC=$ARRAY%$LIMIT
    ATTEMPT=1
    NTASKS=$(( ${ARRAY#*-} - ${ARRAY%-*} + 1 ))
fi
JOB=$CAMPAIGN-$STAGE_LABEL

if [[ -n $RETRY_LIST ]]; then
    python3 -B -c "$RETRY_PY" "$ROOT" "$CAMPAIGN" "$STAGE" "$JOB" "$RETRY_LIST" \
        "$RETRY_DISPOSITIONS" "$ARRAY" || exit $?
fi

queued_named=$(squeue -h -u "${USER:?}" --name="$JOB" -o %i) || fail "UNKNOWN_SQUEUE name=$JOB" 73
[[ -z ${queued_named//[[:space:]]/} ]] || fail "ALREADY_QUEUED job=$JOB queue=$(printf '%s' "$queued_named" | tr '\n' ' ')" 77
accounted=$(sacct -X -n -P -u "$USER" --name="$JOB" -S "$(python3 -B -c "$SACCT_BOUND_PY" "$STAGING_UTC" 0)" -o JobID) || fail "UNKNOWN_SACCT name=$JOB" 73
[[ -z ${accounted//[[:space:]]/} ]] || fail "ALREADY_QUEUED job=$JOB sacct=$(printf '%s' "$accounted" | tr '\n' ' ')" 77

queued_ids=$(squeue -r -h -u "$USER" -o %i) || fail "UNKNOWN_SQUEUE slots" 73
QUEUED=$(printf '%s\n' "$queued_ids" | awk 'NF {count++} END {print count + 0}')
FREE=$(( MAX_SUBMIT_PU - QUEUED ))
(( FREE >= NTASKS )) || fail "SLOTS_INSUFFICIENT free=$FREE need=$NTASKS" 78

args=(--parsable --account="$ACCOUNT" --partition="$PARTITION" --qos="$QOS"
    --nodes=1 --ntasks=1 --cpus-per-task="$CPUS" --gres="$GRES" --mem="$MEM"
    --time="$TIME" --no-requeue --open-mode=append --signal="$SIGNAL"
    --exclude="$EXCLUDE" --job-name="$JOB" --comment="$CAMPAIGN"
    --array="$ARRAY_SPEC" --output="$ROOT/logs/%x-%A_%a.out"
    --error="$ROOT/logs/%x-%A_%a.err"
    --export="ALL,FSD2_ROOT=$ROOT,FSD2_STAGE=$STAGE_LABEL,FSD2_ATTEMPT=$ATTEMPT"
    "$ROOT/bin/slurm_forecasting_cell.sh")

if (( DRY_RUN )); then
    printf 'GO_PRESENT=%s\n' "$GO_PRESENT"
    printf 'DRY_RUN=1\n'
    python3 -B -c 'import shlex, sys; print(" ".join(shlex.quote(arg) for arg in sys.argv[1:]))' sbatch "${args[@]}"
    exit 0
fi

INTENT_UTC=$(python3 -B -c "$RECORD_PY" "$ROOT" intent "$CAMPAIGN" "$STAGE_LABEL" "$JOB" \
    "{\"ntasks\":$NTASKS,\"queued_before\":$QUEUED,\"free_before\":$FREE}" -- sbatch "${args[@]}") || exit $?

rc=0
sbatch "${args[@]}" >"$ROOT/submissions/$JOB.sbatch.stdout" 2>"$ROOT/submissions/$JOB.sbatch.stderr" || rc=$?
response=$(< "$ROOT/submissions/$JOB.sbatch.stdout")

if (( rc != 0 )); then
    LABEL=SBATCH_REFUSED
    if grep -q 'QOSMaxSubmitJobPerUserLimit' "$ROOT/submissions/$JOB.sbatch.stderr"; then
        LABEL=QOS_SUBMIT_LIMIT
    fi
    python3 -B -c "$RECORD_PY" "$ROOT" refused "$CAMPAIGN" "$STAGE_LABEL" "$JOB" \
        "{\"rc\":$rc,\"label\":\"$LABEL\"}" >/dev/null || exit $?
    cat "$ROOT/submissions/$JOB.sbatch.stderr" >&2
    fail "SBATCH_REFUSED rc=$rc label=$LABEL job=$JOB" 79
fi

if [[ $response =~ ^[0-9]+(\;[A-Za-z0-9_-]+)?$ ]]; then
    JOB_ID=${response%%;*}
    python3 -B -c "$RECORD_PY" "$ROOT" submitted "$CAMPAIGN" "$STAGE_LABEL" "$JOB" \
        "{\"job_id\":\"$JOB_ID\",\"reconciled\":false}" >/dev/null || exit $?
    printf 'SUBMITTED stage=%s job=%s\n' "$STAGE_LABEL" "$JOB_ID"
    exit 0
fi

# Query each source once. Only one distinct numeric id is a reconciliation;
# array elements, malformed output, multiple ids or query failure remain unknown.
SINCE=$(python3 -B -c "$SACCT_BOUND_PY" "$INTENT_UTC") || exit $?
QUERY_OK=1
reconcile_queue=$(squeue -h -u "$USER" --name="$JOB" -o %i) || QUERY_OK=0
reconcile_acct=$(sacct -X -n -P -u "$USER" --name="$JOB" -S "$SINCE" -o JobIDRaw) || QUERY_OK=0
RECONCILED=$(printf '%s\n%s\n' "$reconcile_queue" "$reconcile_acct" |
    awk 'NF {gsub(/^[ \t]+|[ \t]+$/, ""); print}' | sort -u)
if (( QUERY_OK )) && [[ $RECONCILED =~ ^[0-9]+$ ]]; then
    python3 -B -c "$RECORD_PY" "$ROOT" submitted "$CAMPAIGN" "$STAGE_LABEL" "$JOB" \
        "{\"job_id\":\"$RECONCILED\",\"reconciled\":true}" >/dev/null || exit $?
    printf 'SUBMITTED stage=%s job=%s reconciled=1\n' "$STAGE_LABEL" "$RECONCILED"
    exit 0
fi
python3 -B -c "$RECORD_PY" "$ROOT" unknown "$CAMPAIGN" "$STAGE_LABEL" "$JOB" '{}' >/dev/null || exit $?
fail "UNKNOWN_SBATCH_RESPONSE job=$JOB reconciled=${RECONCILED:-none}" 80
