#!/usr/bin/env bash
# watch_campaign.sh <array_job_id>
#
# Local bounded reconnecting watcher for one Slurm array job, designed to run
# under tool.monitor. Polls `sacct -X -n -P --array -j <id> -o JobID,State`
# over ssh every ${FSD2_WATCH_INTERVAL:-300} s. Prints
#   FSD2_STATE job=<id> pending=<n> running=<n> terminal=<n>
# only when the counts change; prints FSD2_TERMINAL job=<id> and exits 0 once
# every row is in a terminal state; prints FSD2_WATCH_UNAVAILABLE on an ssh
# failure and keeps polling; prints FSD2_STALLED job=<id> hours=<n> once per
# 24 h without a count change (informational - never cancels anything).
set -u

JOBID=${1:?usage: watch_campaign.sh <array_job_id>}
SSH=${FSD2_SSH:-"ssh -T -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 sdumont"}
INTERVAL=${FSD2_WATCH_INTERVAL:-300}
STALL_S=${FSD2_STALL_SECONDS:-86400}

last_counts=''
last_change=$(date -u +%s)
last_stall=0

while true; do
  rc=0
  out=$($SSH "sacct -X -n -P --array -j $JOBID -o JobID,State" 2>/dev/null) || rc=$?
  if ((rc != 0)); then
    printf 'FSD2_WATCH_UNAVAILABLE job=%s rc=%s\n' "$JOBID" "$rc"
    sleep "$INTERVAL"
    continue
  fi

  pending=0
  running=0
  terminal=0
  while IFS='|' read -r _jobid state; do
    [[ -n ${state//[[:space:]]/} ]] || continue
    case $state in
      RUNNING) running=$((running + 1)) ;;
      PENDING | COMPLETING | SUSPENDED | REQUEUED | CONFIGURING | RESIZING)
        pending=$((pending + 1)) ;;
      *) terminal=$((terminal + 1)) ;;
    esac
  done <<<"$out"
  total=$((pending + running + terminal))

  now=$(date -u +%s)
  if ((total > 0 && terminal == total)); then
    printf 'FSD2_TERMINAL job=%s\n' "$JOBID"
    exit 0
  fi

  counts="pending=$pending running=$running terminal=$terminal"
  if [[ $counts != "$last_counts" ]]; then
    printf 'FSD2_STATE job=%s %s\n' "$JOBID" "$counts"
    last_counts=$counts
    last_change=$now
  elif ((now - last_change >= STALL_S && now - last_stall >= STALL_S)); then
    printf 'FSD2_STALLED job=%s hours=%s\n' "$JOBID" "$(((now - last_change) / 3600))"
    last_stall=$now
  fi

  sleep "$INTERVAL"
done
