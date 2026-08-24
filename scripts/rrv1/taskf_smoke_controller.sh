#!/usr/bin/env bash
set -uo pipefail

PROJECT=plexiform-notch-505916-n0
VM=vps-offshoredl
ZONE=us-central1-a
REPOSITORY=https://github.com/samaronejr/offshore-dl.git
EVID=${TASKF_EVID:-/home/samarone/Documents/final_msc_prh-rrv1-smoke/.omo/evidence/m4-smoke}
LOG=${TASKF_LOG:-$EVID/t12-taskf.txt}
REMOTE_ROOT=/home/samarone/rrv1/taskf-smoke
LOCAL_ROOT=
CAMPAIGN_FAMILY=${TASKF_CAMPAIGN_FAMILY:-}
DATASET=${TASKF_DATASET:-}
DATASET_ROOT=${TASKF_DATASET_ROOT:-}
DATASET_FINGERPRINT=${TASKF_DATASET_FINGERPRINT:-}
EXPECTED_HEAD=${TASKF_EXPECTED_HEAD:-${SMOKE_PIN:-}}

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

usage() {
    printf '%s\n' \
        'usage: taskf_smoke_controller.sh --campaign-family FAMILY --dataset DATASET --dataset-root PATH --dataset-fingerprint HEX --expected-head SHA'
}

main() {
    while [[ "$#" -gt 0 ]]; do
        case "$1" in
            --campaign-family)
                [[ "$#" -ge 2 ]] || { usage >&2; return 64; }
                CAMPAIGN_FAMILY=$2
                shift 2
                ;;
            --dataset)
                [[ "$#" -ge 2 ]] || { usage >&2; return 64; }
                DATASET=$2
                shift 2
                ;;
            --dataset-root)
                [[ "$#" -ge 2 ]] || { usage >&2; return 64; }
                DATASET_ROOT=$2
                shift 2
                ;;
            --dataset-fingerprint)
                [[ "$#" -ge 2 ]] || { usage >&2; return 64; }
                DATASET_FINGERPRINT=$2
                shift 2
                ;;
            --expected-head)
                [[ "$#" -ge 2 ]] || { usage >&2; return 64; }
                EXPECTED_HEAD=$2
                shift 2
                ;;
            -h|--help)
                usage
                return 0
                ;;
            *)
                usage >&2
                return 64
                ;;
        esac
    done
    if [[ -z "$CAMPAIGN_FAMILY" || -z "$DATASET" || -z "$DATASET_ROOT" || \
          -z "$DATASET_FINGERPRINT" || -z "$EXPECTED_HEAD" ]]; then
        usage >&2
        return 64
    fi
    local expected_cell_count
    local expected_dataset_fingerprint
    local expected_dataset_root
    case "$CAMPAIGN_FAMILY/$DATASET" in
        smoke_cdf/cdf)
            expected_cell_count=1
            expected_dataset_fingerprint=0cf5841f3a7c2858f4590be856d44a03d0f7968e56509b0db275768878bc448c
            expected_dataset_root=/home/samarone/rrv1/datasets/cdf/247cee06fd67543cbc1f35258409290b0ac7cf4ac7c09a2d73eabe6d5e941136
            LOCAL_ROOT=/home/samarone/rrv1/taskf-smoke-local
            ;;
        smoke_3w/3w)
            expected_cell_count=2
            expected_dataset_fingerprint=ee6062d1bfab678bccb5c4af789096a0376822b7fce3b17717eed5e8bf3e82c3
            expected_dataset_root=/home/samarone/rrv1/datasets/3w/84204f0ca85d3ec305889855119171da9989a69857170ff41005a666f39b0418
            LOCAL_ROOT=/home/samarone/rrv1/m4-smoke-3w-local
            ;;
        *)
            printf '%s\n' M4_SMOKE_TASK_F_FAIL_CAMPAIGN_MAPPING >&2
            return 64
            ;;
    esac
    if [[ "$DATASET_ROOT" != "$expected_dataset_root" || \
          "$DATASET_FINGERPRINT" != "$expected_dataset_fingerprint" || \
          ! "$EXPECTED_HEAD" =~ ^[0-9a-f]{40}$ ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_PARAMETERS >&2
        return 64
    fi
    mkdir -p "$EVID"
    : >"$LOG"

    local campaign_id="rrv1-${CAMPAIGN_FAMILY}-$(date -u +%Y%m%dT%H%M%SZ)"
    local auth_dir="$REMOTE_ROOT/$campaign_id"
    local checkout="$auth_dir/src"
    trap cleanup EXIT

    start_vm || return $?

    local bootstrap
    bootstrap="mkdir -p '$auth_dir' && git clone --no-checkout '$REPOSITORY' '$checkout' && git -C '$checkout' checkout --detach '$EXPECTED_HEAD' && test \"\$(git -C '$checkout' rev-parse HEAD)\" = '$EXPECTED_HEAD' && test -z \"\$(git -C '$checkout' status --porcelain=v1)\""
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
    remote_command="PYTHONPATH='$checkout/src:$checkout' python3 '$checkout/scripts/rrv1/taskf_smoke_orchestrator.py' --campaign-id '$campaign_id' --campaign-family '$CAMPAIGN_FAMILY' --dataset '$DATASET' --dataset-root '$DATASET_ROOT' --dataset-fingerprint '$DATASET_FINGERPRINT' --checkout '$checkout' --auth-root '$REMOTE_ROOT' --expected-head '$EXPECTED_HEAD'"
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
    local -a attempt_roots
    parse_one CAMPAIGN_ID logged_campaign_id || return 1
    parse_one AUTH_DIR logged_auth_dir || return 1
    mapfile -t attempt_roots < <(grep -E '^ATTEMPT_ROOT=' "$LOG" | cut -d= -f2-)
    if [[ "${#attempt_roots[@]}" -ne "$expected_cell_count" ]]; then
        printf 'M4_SMOKE_TASK_F_FAIL_PARSE key=ATTEMPT_ROOT expected=%s actual=%s\n' \
            "$expected_cell_count" "${#attempt_roots[@]}" | tee -a "$LOG"
        return 1
    fi
    local campaign_pattern="^rrv1-${CAMPAIGN_FAMILY}-[0-9]{8}T[0-9]{6}Z$"
    if [[ ! "$logged_campaign_id" =~ $campaign_pattern || \
          "$logged_campaign_id" != "$campaign_id" ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_CAMPAIGN_ID | tee -a "$LOG"
        return 1
    fi
    if [[ "$logged_auth_dir" != "$REMOTE_ROOT/"* || \
          "$logged_auth_dir" != "$auth_dir" ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_AUTH_DIR | tee -a "$LOG"
        return 1
    fi
    local attempt_root
    for attempt_root in "${attempt_roots[@]}"; do
        if [[ "$attempt_root" != "$REMOTE_ROOT/"* || \
              "$attempt_root" != "$auth_dir/results/"* ]]; then
            printf '%s\n' M4_SMOKE_TASK_F_FAIL_ATTEMPT_ROOT | tee -a "$LOG"
            return 1
        fi
    done

    local local_campaign_root="$LOCAL_ROOT/$campaign_id"
    if [[ -e "$local_campaign_root" ]]; then
        printf '%s\n' M4_SMOKE_TASK_F_FAIL_LOCAL_CAMPAIGN_EXISTS | tee -a "$LOG"
        return 1
    fi
    mkdir -p "$local_campaign_root/bundles"
    local index
    for index in "${!attempt_roots[@]}"; do
        transfer --recurse "$VM:${attempt_roots[$index]}" \
            "$local_campaign_root/bundles/cell-$((index + 1))" || return $?
    done
    transfer "$VM:$logged_auth_dir/events.jsonl" \
        "$local_campaign_root/authority-events.evidence.jsonl" || return $?

    python3 - "$local_campaign_root/bundles" "$expected_cell_count" <<'PY' 2>&1 | tee -a "$LOG"
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1]).resolve()
expected_count = int(sys.argv[2])
manifests = list(root.rglob("core-hash-manifest.json"))
if len(manifests) != expected_count:
    raise SystemExit(
        f"expected {expected_count} core hash manifests, found {len(manifests)}"
    )
for manifest in manifests:
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    for relative, expected in payload["files"].items():
        content = (manifest.parent / relative).read_bytes()
        actual = "sha256:" + hashlib.sha256(content).hexdigest()
        if actual != expected["sha256"] or len(content) != expected["byte_count"]:
            raise SystemExit(f"core mismatch: {relative}")
print(f"LOCAL_CORE_HASHES=PASS count={len(manifests)}")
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
