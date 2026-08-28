#!/usr/bin/env bash
# Read-only Santos Dumont capability inventory. Every probe is hard-bounded by
# SD_PROBE_TIMEOUT_SECONDS so a hung scheduler controller, an unresponsive GPU
# driver or a stalled network can never block the inventory. The optional
# transfer probe is bounded to a caller-supplied 90-110 MiB file, is killed
# after SD_TRANSFER_TIMEOUT_SECONDS, and removes its temporary copy.
set -euo pipefail

readonly PROBE_TIMEOUT=${SD_PROBE_TIMEOUT_SECONDS:-20}
readonly TRANSFER_TIMEOUT=${SD_TRANSFER_TIMEOUT_SECONDS:-120}

emit() {
    local field=$1 status=$2 value=$3
    value=${value//$'\t'/ }
    value=${value//$'\n'/; }
    printf 'SD_INVENTORY\t%s\t%s\t%s\n' "$field" "$status" "$value"
}

# Every probe runs under `timeout --kill-after`, so an unresponsive scheduler,
# filesystem or driver yields `unavailable` instead of hanging the inventory.
capture() {
    local field=$1
    shift
    local value status
    if value=$(timeout --kill-after=5s "${PROBE_TIMEOUT}s" "$@" 2>&1); then
        status=0
    else
        status=$?
    fi
    if (( status == 124 || status == 137 )); then
        emit "$field" unavailable "probe timed out after ${PROBE_TIMEOUT}s: $*"
    elif (( status == 0 )) && [[ -n $value ]]; then
        emit "$field" measured "$value"
    else
        emit "$field" unavailable "${value:-command unavailable: $*}"
    fi
}

capture_shell() {
    local field=$1 command=$2 value status
    if value=$(timeout --kill-after=5s "${PROBE_TIMEOUT}s" bash -o pipefail -c "$command" 2>&1); then
        status=0
    else
        status=$?
    fi
    if (( status == 124 || status == 137 )); then
        emit "$field" unavailable "probe timed out after ${PROBE_TIMEOUT}s"
    elif (( status == 0 )) && [[ -n $value ]]; then
        emit "$field" measured "$value"
    else
        emit "$field" unavailable "${value:-probe returned no data}"
    fi
}

capture login_host hostname -f
capture scheduler_version sinfo --version
capture gpu_partitions sinfo -o "%P %G %l %D %T"
capture_shell gpu_node_types 'scontrol show node -o | awk '\''{for(i=1;i<=NF;i++) if($i~/^(NodeName|Partitions|ActiveFeatures)=/) printf "%s ",$i; print ""}'\'''
capture_shell gpu_model 'scontrol show node -o | grep -Eo "(Gres|CfgTRES)=[^ ]+" | sort -u'
capture_shell gpus_per_node 'scontrol show node -o | grep -Eo "gpu(:[^,:=]+)?:[0-9]+" | sort -u'
capture_shell vram 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort -u'
capture_shell host_ram 'scontrol show node -o | grep -Eo "RealMemory=[0-9]+" | sort -u'
capture_shell cpus 'scontrol show node -o | grep -Eo "CPUTot=[0-9]+" | sort -u'
capture_shell wall_time_limits 'scontrol show partition -o | grep -Eo "PartitionName=[^ ]+|MaxTime=[^ ]+"'
capture_shell queue_state 'squeue -u "$USER" -o "%T" --noheader | sort | uniq -c'
capture_shell expected_delay 'squeue --start -u "$USER" -o "%i %S %R" --noheader'
capture account_project_allocation sacctmgr -n -P show assoc "user=${USER}" format=Account,Cluster,Partition,GrpTRES,MaxJobs,MaxSubmitJobs
if command -v apptainer >/dev/null 2>&1; then
    capture container_runtime_version apptainer version
elif command -v singularity >/dev/null 2>&1; then
    capture container_runtime_version singularity version
else
    emit container_runtime_version unavailable "apptainer and singularity absent"
fi
capture_shell cuda 'command -v nvcc >/dev/null && nvcc --version | tail -1 || nvidia-smi | grep -Eo "CUDA Version: [0-9.]+" | head -1'
capture_shell nvidia_driver 'nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u'

for specification in \
    "scratch_fs:${SD_SCRATCH_PATH:-}" \
    "persistent_project_fs:${SD_PROJECT_PATH:-}" \
    "local_nvme:${SD_LOCAL_NVME_PATH:-}"; do
    field=${specification%%:*}
    path=${specification#*:}
    if [[ -n $path && -d $path ]]; then
        capture "$field" df -PT "$path"
    else
        emit "$field" unavailable "set the corresponding SD_*_PATH to a measured filesystem"
    fi
done
if [[ -n ${SD_SHARED_DATA_PATH:-} && -r ${SD_SHARED_DATA_PATH} ]]; then
    emit shared_data_visibility measured "${SD_SHARED_DATA_PATH} readable"
else
    emit shared_data_visibility unavailable "SD_SHARED_DATA_PATH is unset or unreadable"
fi
capture outbound_connectivity curl --head --silent --show-error --max-time 10 "${SD_OUTBOUND_PROBE_URL:-https://pypi.org/simple/}"

transfer_probe() {
    local source=${SD_TRANSFER_PROBE_SOURCE:-} destination=${SD_TRANSFER_PROBE_DESTINATION:-}
    if [[ ${SD_ENABLE_TRANSFER_PROBE:-0} != 1 ]]; then
        emit transfer_speed unavailable "bounded transfer probe disabled"
        return
    fi
    if [[ ! -f $source || ! -d $destination ]]; then
        emit transfer_speed unavailable "transfer source or destination is invalid"
        return
    fi
    local bytes target start end elapsed
    bytes=$(stat -c %s "$source")
    if (( bytes < 94371840 || bytes > 115343360 )); then
        emit transfer_speed unavailable "source must be 90-110 MiB; found ${bytes} bytes"
        return
    fi
    target=$(mktemp "${destination%/}/sd-transfer-probe.XXXXXX")
    cleanup_transfer() { rm -f -- "$target"; }
    trap cleanup_transfer EXIT
    start=$(date +%s%N)
    if timeout --kill-after=5s "${TRANSFER_TIMEOUT}s" rsync --inplace -- "$source" "$target" >/dev/null 2>&1; then
        end=$(date +%s%N)
        elapsed=$((end - start))
        emit transfer_speed measured "${bytes} bytes in ${elapsed} ns"
    else
        emit transfer_speed unavailable "bounded rsync failed or exceeded ${TRANSFER_TIMEOUT}s"
    fi
    cleanup_transfer
    trap - EXIT
}
transfer_probe
capture_shell max_job_array_size 'scontrol show config | grep -E "^[[:space:]]*MaxArraySize[[:space:]]*="'
capture_shell max_concurrent_jobs 'sacctmgr -n -P show assoc "user=$USER" format=MaxJobs,MaxSubmitJobs | sort -u'
