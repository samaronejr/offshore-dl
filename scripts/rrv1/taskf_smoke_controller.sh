#!/usr/bin/env bash
set -uo pipefail

PROJECT=plexiform-notch-505916-n0
VM=vps-offshoredl
ZONE=us-central1-a
REPOSITORY=https://github.com/samaronejr/offshore-dl.git
EVID=/home/samarone/Documents/final_msc_prh-rrv1-smoke/.omo/evidence/m4-smoke
LOG="$EVID/t12-taskf.txt"
GATE="$EVID/t11-gate.txt"
REMOTE_ROOT=/home/samarone/rrv1/taskf-smoke
LOCAL_ROOT=/home/samarone/rrv1/taskf-smoke-local

cleanup() {
    local rc=$?
    local status=UNKNOWN
    local describe_rc=1
    trap - EXIT
    set +e
    gcloud compute instances stop "$VM" \
        --project "$PROJECT" \
        --zone "$ZONE" 2>&1 | tee -a "$LOG"
    for _ in $(seq 1 20); do
        status=$(gcloud compute instances describe "$VM" \
            --project "$PROJECT" \
            --zone "$ZONE" \
            --format='value(status)' 2>>"$LOG")
        describe_rc=$?
        if [[ "$describe_rc" -eq 0 && "$status" == TERMINATED ]]; then
            break
        fi
        sleep 30
    done
    printf 'CLEANUP status=%s rc=%s\n' "$status" "$rc" | tee -a "$LOG"
    if [[ "$describe_rc" -ne 0 || "$status" != TERMINATED ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_CLEANUP | tee -a "$LOG"
        if [[ "$rc" -eq 0 ]]; then
            rc=90
        fi
    fi
    exit "$rc"
}

start_vm() {
    local output
    local rc
    for attempt in 1 2 3 4; do
        output=$(gcloud compute instances start "$VM" \
            --project "$PROJECT" \
            --zone "$ZONE" 2>&1)
        rc=$?
        printf '%s\n' "$output" | tee -a "$LOG"
        if [[ "$rc" -eq 0 ]]; then
            return 0
        fi
        if [[ ! "$output" =~ [Rr]esource.*[Ee]xhausted && \
              ! "$output" =~ ZONE_RESOURCE_POOL_EXHAUSTED && \
              ! "$output" =~ [Ss]tockout && \
              ! "$output" =~ [Nn]ot.*enough.*resources ]]; then
            printf '%s\n' M4_SMOKE_TASK_F_FAIL_START | tee -a "$LOG"
            return "$rc"
        fi
        printf 'STOCKOUT attempt=%s\n' "$attempt" | tee -a "$LOG"
        sleep 30
    done
    printf '%s\n' M4_HOLD_GCP_CAPACITY | tee -a "$LOG"
    return 80
}

parse_one() {
    local key=$1
    local -n destination=$2
    local lines
    lines=$(grep -E "^${key}=" "$LOG" || true)
    if [[ $(printf '%s\n' "$lines" | grep -c . || true) -ne 1 ]]; then
        printf 'M4_SMOKE_TASK_F_FAIL_PARSE key=%s\n' "$key" | tee -a "$LOG"
        return 1
    fi
    destination=${lines#*=}
    [[ -n "$destination" ]]
}

transfer() {
    gcloud compute scp "$@" \
        --project "$PROJECT" \
        --zone "$ZONE" 2>&1 | tee -a "$LOG"
    return "${PIPESTATUS[0]}"
}

main() {
    if [[ "$#" -ne 0 ]]; then
        printf '%s\n' 'usage: taskf_smoke_controller.sh' >&2
        return 64
    fi
    mkdir -p "$EVID"
    : >"$LOG"
    if [[ ! -f "$GATE" ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_PUSH1_HEAD | tee -a "$LOG"
        return 1
    fi
    local push_lines
    local push1_head
    push_lines=$(grep -E '^PUSH1_HEAD=' "$GATE" || true)
    if [[ $(printf '%s\n' "$push_lines" | grep -c . || true) -ne 1 ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_PUSH1_HEAD | tee -a "$LOG"
        return 1
    fi
    push1_head=${push_lines#*=}
    if [[ ! "$push1_head" =~ ^[0-9a-f]{40}$ ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_PUSH1_HEAD | tee -a "$LOG"
        return 1
    fi

    local campaign_id="rrv1-smoke_cdf-$(date -u +%Y%m%dT%H%M%SZ)"
    local auth_dir="$REMOTE_ROOT/$campaign_id"
    local checkout="$auth_dir/src"
    trap cleanup EXIT

    start_vm || return $?

    local bootstrap
    bootstrap="mkdir -p '$auth_dir' && git clone --no-checkout '$REPOSITORY' '$checkout' && git -C '$checkout' checkout --detach '$push1_head' && test \"\$(git -C '$checkout' rev-parse HEAD)\" = '$push1_head' && test -z \"\$(git -C '$checkout' status --porcelain=v1)\""
    gcloud compute ssh "$VM" \
        --project "$PROJECT" \
        --zone "$ZONE" \
        --command "$bootstrap" 2>&1 | tee -a "$LOG"
    local ssh_rc=${PIPESTATUS[0]}
    if [[ "$ssh_rc" -ne 0 ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_CHECKOUT | tee -a "$LOG"
        return "$ssh_rc"
    fi

    local remote_command
    remote_command="PYTHONPATH='$checkout/src:$checkout' python3 '$checkout/scripts/rrv1/taskf_smoke_orchestrator.py' --campaign-id '$campaign_id' --checkout '$checkout' --auth-root '$REMOTE_ROOT' --expected-head '$push1_head'"
    gcloud compute ssh "$VM" \
        --project "$PROJECT" \
        --zone "$ZONE" \
        --command "$remote_command" 2>&1 | tee "$LOG"
    ssh_rc=${PIPESTATUS[0]}
    if [[ "$ssh_rc" -ne 0 ]]; then
        printf 'M4_SMOKE_TASK_F_FAIL_REMOTE rc=%s\n' "$ssh_rc" | tee -a "$LOG"
        return "$ssh_rc"
    fi

    local logged_campaign_id
    local logged_auth_dir
    local attempt_root
    parse_one CAMPAIGN_ID logged_campaign_id || return 1
    parse_one AUTH_DIR logged_auth_dir || return 1
    parse_one ATTEMPT_ROOT attempt_root || return 1
    if [[ ! "$logged_campaign_id" =~ ^rrv1-smoke_cdf-[0-9]{8}T[0-9]{6}Z$ || \
          "$logged_campaign_id" != "$campaign_id" ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_CAMPAIGN_ID | tee -a "$LOG"
        return 1
    fi
    if [[ "$logged_auth_dir" != "$REMOTE_ROOT/"* || \
          "$logged_auth_dir" != "$auth_dir" ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_AUTH_DIR | tee -a "$LOG"
        return 1
    fi
    if [[ "$attempt_root" != "$REMOTE_ROOT/"* || \
          "$attempt_root" != "$auth_dir/results/"* ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_ATTEMPT_ROOT | tee -a "$LOG"
        return 1
    fi

    mkdir -p "$LOCAL_ROOT"
    rm -rf "$LOCAL_ROOT/bundle"
    transfer --recurse "$VM:$attempt_root" "$LOCAL_ROOT/bundle" || return $?
    transfer "$VM:$logged_auth_dir/events.jsonl" \
        "$LOCAL_ROOT/authority-events.evidence.jsonl" || return $?

    python3 - "$LOCAL_ROOT/bundle" <<'PY' 2>&1 | tee -a "$LOG"
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
manifests = list(root.rglob("core-hash-manifest.json"))
if len(manifests) != 1:
    raise SystemExit("expected exactly one core hash manifest")
payload = json.loads(manifests[0].read_text(encoding="utf-8"))
for relative, expected in payload["files"].items():
    content = (manifests[0].parent / relative).read_bytes()
    actual = "sha256:" + hashlib.sha256(content).hexdigest()
    if actual != expected["sha256"] or len(content) != expected["byte_count"]:
        raise SystemExit(f"core mismatch: {relative}")
print("LOCAL_CORE_HASHES=PASS")
PY
    local verify_rc=${PIPESTATUS[0]}
    if [[ "$verify_rc" -ne 0 ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_EXFILTRATION | tee -a "$LOG"
        return "$verify_rc"
    fi
    return 0
}

main "$@"
exit $?
