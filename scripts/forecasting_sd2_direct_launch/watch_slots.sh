#!/usr/bin/env bash
# watch_slots.sh <need>
#
# Local slot watcher for tool.monitor. Every ${FSD2_WATCH_INTERVAL:-300} s it
# counts the user's queued jobs remotely
# (`squeue -r -h -u samarone.lima -o %i | wc -l`), prints
#   FSD2_SLOTS free=<30-n>
# each poll, and once free >= <need> prints
#   FSD2_SLOTS_READY need=<need> free=<n>
# and exits 0. An ssh failure prints FSD2_WATCH_UNAVAILABLE and keeps polling.
set -u

NEED=${1:?usage: watch_slots.sh <need>}
SSH=${FSD2_SSH:-"ssh -T -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 sdumont"}
INTERVAL=${FSD2_WATCH_INTERVAL:-300}
MAX_SUBMIT=30

while true; do
  rc=0
  out=$($SSH "squeue -r -h -u samarone.lima -o %i" 2>/dev/null) || rc=$?
  if ((rc != 0)); then
    printf 'FSD2_WATCH_UNAVAILABLE rc=%s\n' "$rc"
    sleep "$INTERVAL"
    continue
  fi
  queued=$(printf '%s\n' "$out" | grep -c . || true)
  free=$((MAX_SUBMIT - queued))
  if ((free >= NEED)); then
    printf 'FSD2_SLOTS_READY need=%s free=%s\n' "$NEED" "$free"
    exit 0
  fi
  printf 'FSD2_SLOTS free=%s\n' "$free"
  sleep "$INTERVAL"
done
