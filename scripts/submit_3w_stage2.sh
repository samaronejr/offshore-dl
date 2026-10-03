#!/usr/bin/env bash
# Stage-2 CPU-lane grant submitter: fixed-config, single-shot, no Optuna study.
# Grant sbatch_lines map each variant to a list holding exactly one shell-quoted
# command template; only {nonce} is substituted. Their digest is SHA-256 of
# UTF-8 JSON(sort_keys=True,separators=(",",":")), without newline.
# --validate-grant parses/validates only; it never queries or submits to Slurm.
# --render-sbatch-lines emits the granted line from the SAME construction the
# submit path uses; it performs no scheduler query, no submission and no write
# under any results root.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
GRANT_LIB="$SCRIPT_DIR/lib/stage2_grant.py"
BATCH_SCRIPT=slurm_3w_stage2_cpu.sh
grant= root= variant= action= validate_only=0 render_only=0 render_script_dir= render_grant_path=
# Slurm renders a plain job as <jobid>, an array TASK as <jobid>_<taskid>, and a
# pending array RANGE as <jobid>_[a-b] (optionally with a %step). The guard below
# stays fail-closed on genuinely unparsable ids, but must accept these forms:
# refusing a foreign array task would make submission hostage to unrelated
# campaigns that merely share the account.
readonly QUEUE_ID_RE='^[0-9]+(_([0-9]+|\[[0-9,%:-]+\]))?$'
refuse() { printf 'REFUSED=%s\n' "$*" >&2; exit 4; }
while (( $# )); do
    case "$1" in
        --grant) grant=${2:?}; shift 2 ;;
        --results-root) root=${2:?}; shift 2 ;;
        --variant) variant=${2:?}; shift 2 ;;
        --action) action=${2:?}; shift 2 ;;
        --validate-grant) validate_only=1; grant=${2:?}; shift 2 ;;
        --render-sbatch-lines) render_only=1; shift ;;
        --render-script-dir) render_script_dir=${2:?}; shift 2 ;;
        --render-grant-path) render_grant_path=${2:?}; shift 2 ;;
        *) refuse "unknown argument: $1" ;;
    esac
done
[[ -f $grant || ( $grant == /dev/stdin && $validate_only == 1 ) ]] || refuse missing_grant

run_gate() {
    # Propagate the grant library's typed refusal code verbatim; any other
    # failure is a defect, not a grant refusal.
    local out rc
    set +e
    out=$(python3 "$GRANT_LIB" "$@")
    rc=$?
    set -e
    if (( rc == 4 )); then refuse "$out"; fi
    (( rc == 0 )) || refuse invalid_grant
    printf '%s' "$out"
}

# The ONE argv construction: the offline renderer and the submit path both
# call this function. Deployment paths are explicit parameters so lines
# rendered for the cluster checkout match what the submitter builds there.
build_args() {
    local script_dir=$1 grant_path=$2 export_vars
    name=s2cpu-$variant-$nonce
    local resource_lines
    resource_lines=$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from stage2_grant import CPU_SBATCH_OPTIONS; print("\n".join(CPU_SBATCH_OPTIONS))' "$SCRIPT_DIR/lib")
    local -a resources
    mapfile -t resources <<< "$resource_lines"
    args=(--parsable "${resources[@]}" --comment="$comment" --job-name="$name"
        --output="$root/logs/slurm-%j.out" --error="$root/logs/slurm-%j.err")
    export_vars="ALL,VARIANT=$variant,FEATURE_VARIANT=${pins[2]},CAMPAIGN_ID=$CAMPAIGN_ID,RESULTS_ROOT=$root,PROJECT=$PROJECT,DATASET=$DATASET,SIF=$SIF,FEATURE_CACHE=$FEATURE_CACHE,EXPECTED_HEAD=${pins[3]},EXPECTED_TREE=${pins[4]},EXPECTED_SIF_SHA256=${pins[5]},EXPECTED_DATASET_FINGERPRINT=${pins[6]},EXPECTED_DATASET_MANIFEST_SHA256=${pins[7]},EXPECTED_BASE_CONFIG_SHA256=${pins[8]},EXPECTED_DATA_CONFIG_SHA256=${pins[9]},EXPECTED_MODEL_CONFIG_SHA256=${pins[10]},EXPECTED_FEATURE_CACHE_KEY=${pins[11]},STAGE2_GRANT=$grant_path"
    args+=(--export="$export_vars" "$script_dir/$BATCH_SCRIPT")
}

if (( render_only )); then
    [[ $validate_only == 0 && -z $action && -n $variant
        && $render_script_dir == /* && $render_grant_path == /* ]] || refuse invalid_render_arguments
    for value in "$render_script_dir" "$render_grant_path"; do
        [[ $value != *','* && $value != *$'\n'* ]] || refuse invalid_export_value
    done
    validated=$(run_gate validate render "$grant")
else
    purpose=submit
    if [[ ${action:-} == status || ${action:-} == cancel-queued ]]; then purpose=query; fi
    validated=$(run_gate validate "$purpose" "$grant")
fi
if (( validate_only )); then
    printf 'GRANT_GATE=passed\n'
    exit 0
fi
[[ -n $variant ]] || refuse missing_campaign
if (( ! render_only )); then
    [[ -n $root && -n $action ]] || refuse missing_campaign
    case "$action" in start|status|cancel-queued) ;; *) refuse invalid_action ;; esac
fi
values=$(run_gate pins "$variant" "${root:--}" <<< "$validated")
mapfile -t pins <<< "$values"
root=${pins[0]} CAMPAIGN_ID=${pins[1]} MAX_JOBS=${pins[12]}
comment=stage2cpu:$CAMPAIGN_ID

if (( render_only )); then
    [[ -n ${PROJECT:-} && -n ${DATASET:-} && -n ${SIF:-} && -n ${FEATURE_CACHE:-} ]] || refuse missing_runtime_paths
    for value in "$root" "$PROJECT" "$DATASET" "$SIF" "$FEATURE_CACHE"; do
        [[ $value != *','* && $value != *$'\n'* ]] || refuse invalid_export_value
    done
    nonce='{nonce}'
    build_args "$render_script_dir" "$render_grant_path"
    rendered=$(python3 -c 'import shlex,sys; print(shlex.join(["sbatch", *sys.argv[1:]]))' "${args[@]}")
    # Self-check through the same schema gate, reduced to this variant. The
    # skeleton's other variants render independently; nothing here queries a
    # scheduler, submits, or writes under a results root.
    python3 - "$validated" "$variant" "$rendered" "$GRANT_LIB" <<'PY' || refuse invalid_render_grant
import hashlib, json, subprocess, sys
g, variant, line, lib = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
lines = {variant: [line]}
g.update(variants=[variant], sbatch_lines=lines,
         sbatch_lines_sha256=hashlib.sha256(json.dumps(lines, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
for key in ("campaign_ids", "results_root", "feature_cache_keys"):
    g[key] = {variant: g[key][variant]}
g["config_sha256"] = {"base": g["config_sha256"]["base"],
                      "data": {variant: g["config_sha256"]["data"][variant]},
                      "model": {variant: g["config_sha256"]["model"][variant]}}
result = subprocess.run([sys.executable, lib, "validate", "submit", "/dev/stdin"],
                        input=json.dumps(g), text=True, capture_output=True, timeout=30)
if result.returncode:
    sys.stderr.write(result.stdout + result.stderr)
    sys.exit(result.returncode)
print(json.dumps(lines, sort_keys=True))
PY
    exit 0
fi

recorded_ids() {
    python3 -c '
import json, pathlib, sys
p=pathlib.Path(sys.argv[1])/"submissions.jsonl"
ids=[]
for line in p.read_text().splitlines() if p.exists() else []:
    d=json.loads(line)
    if d.get("kind") == "submitted":
        if not (d["campaign_id"] == sys.argv[2] and str(d["job_id"]).isdigit()):
            sys.exit("invalid submitted campaign or job id")
        ids.append(str(d["job_id"]))
print(",".join(dict.fromkeys(ids)))
' "$root" "$CAMPAIGN_ID"
}

if [[ $action == status ]]; then
    python3 -c '
import json, pathlib, sys
r=pathlib.Path(sys.argv[1])
print(json.dumps({"STATE": json.loads((r/"STATE.json").read_text()) if (r/"STATE.json").exists() else None,
    "receipt": json.loads((r/"receipt.json").read_text()) if (r/"receipt.json").exists() else None,
    "submissions": [json.loads(line) for line in (r/"submissions.jsonl").read_text().splitlines()]
                   if (r/"submissions.jsonl").exists() else []}, sort_keys=True))
' "$root"
    ids=$(recorded_ids) || refuse invalid_submissions
    if [[ -n $ids ]]; then
        sacct -X -P -j "$ids" -o JobID,State,ExitCode,Comment || refuse UNKNOWN_sacct
    fi
    exit 0
fi

# Serialize admission across this user, not merely across a single variant.
exec 9>"${HOME:?}/.stage2-cpu-submit.lock"
flock -n 9 || refuse another_submitter

if [[ $action == cancel-queued ]]; then
    ids=$(recorded_ids) || refuse invalid_submissions
    queued=$(squeue -u "${USER:?}" -h -o '%i %T %k') || refuse UNKNOWN_squeue
    while read -r id status own_comment extra; do
        [[ -n $id ]] || continue
        [[ -z ${extra:-} && $id =~ $QUEUE_ID_RE ]] || refuse UNKNOWN_queue_format
        if [[ $status == PENDING && $own_comment == "$comment" && ,$ids, == *,$id,* ]]; then
            # Re-query immediately before cancelling; never signal a running job.
            current=$(squeue -j "$id" -h -o '%i %T %k') || refuse UNKNOWN_squeue
            [[ $current == "$id PENDING $comment" ]] || continue
            scancel --state=PENDING "$id" || refuse UNKNOWN_scancel
        fi
    done <<< "$queued"
    exit 0
fi

# start: local evidence first, then the queue, then exact argv authorization.
run_gate journal "$variant" <<< "$validated" >/dev/null
# Slurm's SBATCH_* environment overrides script directives. Such overrides are
# outside the granted argv hash and could change walltime, QOS or requeue policy.
for name in ${!SBATCH_@}; do refuse "ungranted_scheduler_environment:$name"; done
# These values come only from the selected grant. Never inherit an ambient one.
[[ ! -v STAGE2_GRANT ]] || refuse ungranted_grant_environment
queued=$(squeue -u "${USER:?}" -h -o '%i %T %k') || refuse UNKNOWN_squeue
declare -A active=()
while read -r id status own_comment extra; do
    [[ -n $id ]] || continue
    [[ $id =~ $QUEUE_ID_RE && -z ${extra:-} ]] || refuse UNKNOWN_queue_format
    [[ $own_comment != "$comment" ]] || refuse job_already_queued
    if [[ $own_comment == stage2cpu:* ]]; then active[$own_comment]=1; fi
done <<< "$queued"
(( ${#active[@]} < MAX_JOBS )) || refuse concurrent_job_limit
[[ -n ${PROJECT:-} && -n ${DATASET:-} && -n ${SIF:-} && -n ${FEATURE_CACHE:-} ]] || refuse missing_runtime_paths
grant=$(realpath -- "$grant")
for value in "$root" "$PROJECT" "$DATASET" "$SIF" "$FEATURE_CACHE" "$grant"; do
    [[ $value != *','* && $value != *$'\n'* ]] || refuse invalid_export_value
done

record() {
    python3 -c '
import datetime, json, os, pathlib, sys
r, kind, nonce, campaign = sys.argv[1:5]
job = sys.argv[5] if len(sys.argv) > 5 else ""
d={"kind":kind,"nonce":nonce,"campaign_id":campaign,
   "utc":datetime.datetime.now(datetime.timezone.utc).isoformat()}
if job: d["job_id"]=job
with (pathlib.Path(r)/"submissions.jsonl").open("a") as f:
    f.write(json.dumps(d,sort_keys=True)+"\n"); f.flush(); os.fsync(f.fileno())
fd=os.open(r,os.O_RDONLY)
try: os.fsync(fd)
finally: os.close(fd)
' "$root" "$1" "$nonce" "$CAMPAIGN_ID" "${2:-}"
}

read -r nonce < /proc/sys/kernel/random/uuid
build_args "$SCRIPT_DIR" "$grant"
# Exact argv authorization: the constructed command must equal the granted
# line after {nonce} substitution, before any sbatch invocation.
python3 -c '
import json, shlex, sys
g, variant, nonce, *actual = sys.argv[1:]
line = json.loads(g)["sbatch_lines"][variant][0]
expected = shlex.split(line.replace("{nonce}", nonce))
if expected != ["sbatch", *actual]:
    sys.exit("sbatch command differs from granted line")
' "$validated" "$variant" "$nonce" "${args[@]}" || refuse sbatch_line_mismatch

mkdir -p "$root/logs"
record intent
response= rc=0
response=$(sbatch "${args[@]}") || rc=$?
if (( rc != 0 )) || [[ ! $response =~ ^[0-9]+(\;[A-Za-z0-9_-]+)?$ ]]; then
    # One submission attempt ONLY. A query failure or no/ambiguous match is
    # UNKNOWN. Persist the nonce so a later operator can reconcile it.
    q=$(squeue -u "$USER" --name "$name" -h -o '%i') || refuse UNKNOWN_squeue
    a=$(sacct -X -n -P --name "$name" -o JobIDRaw) || refuse UNKNOWN_sacct
    reconciled=$(printf '%s\n%s\n' "$q" "$a" | awk 'NF {gsub(/^[ \t]+|[ \t]+$/, ""); print}' | sort -u)
    if [[ $reconciled =~ ^[0-9]+$ ]]; then record submitted "$reconciled"; fi
    refuse "UNKNOWN_sbatch_response nonce=$nonce reconciled=${reconciled:-none}"
fi
job=${response%%;*}
record submitted "$job"
printf 'JOB_SUBMITTED=%s\n' "$CAMPAIGN_ID:$job"
