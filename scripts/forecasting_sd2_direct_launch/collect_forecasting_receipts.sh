#!/usr/bin/env bash
# collect_forecasting_receipts.sh <EVID> <ROOT> <stage> <array_job_id>
#
# Local collector, read-only on the remote. Fetches the sacct accounting for
# one array job, then rsyncs the campaign directories (receipts/, submissions/,
# logs/ in full; results/ restricted to *.json) and the top-level single files
# (GO-*.json, staging-receipt.json, campaign.json, manifest.json,
# submissions.jsonl) into $EVID. A remote source that does not exist is logged
# ABSENT:<name> and tolerated (first-fetch semantics); every other rsync
# failure and any ssh transport failure propagates non-zero. Finally writes
# $EVID/fetch-<utc>.sha256 listing every file new since the previous fetch and
# touches $EVID/.last-fetch. $EVID/journal-local.jsonl is a local-only file:
# this script never writes it, so repeated collections leave it byte-identical.
set -euo pipefail

fail() { printf 'fsd2: %s\n' "$*" >&2; exit "${2:-64}"; }

EVID=${1:?usage: collect_forecasting_receipts.sh <EVID> <ROOT> <stage> <array_job_id>}
ROOT=${2:?usage: collect_forecasting_receipts.sh <EVID> <ROOT> <stage> <array_job_id>}
STAGE=${3:?usage: collect_forecasting_receipts.sh <EVID> <ROOT> <stage> <array_job_id>}
JOBID=${4:?usage: collect_forecasting_receipts.sh <EVID> <ROOT> <stage> <array_job_id>}

SSH=${FSD2_SSH:-"ssh -T -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 sdumont"}
RPREFIX=${FSD2_RSYNC_PREFIX:-sdumont:}

mkdir -p "$EVID/accounting"

# remote_present <remote-path>: 0 present (a glob may match several files),
# 1 absent, 255 transport failure. `test -e` returns 2 when an unquoted glob
# expands to more than one file on the remote, which still means present.
remote_present() {
  local present=0
  $SSH "test -e $1" || present=$?
  case $present in
    0 | 2) return 0 ;;
    1) return 1 ;;
    *) return 255 ;;
  esac
}

# sync_dir <name> [extra rsync args...]: directory sync $ROOT/<name>/ ->
# $EVID/<name>/. An absent remote directory is created empty locally and
# logged ABSENT:<name>.
sync_dir() {
  local name=$1
  shift
  local src="$RPREFIX$ROOT/$name/"
  local dst="$EVID/$name/"
  local rc=0
  rsync -a "$@" "$src" "$dst" || rc=$?
  if ((rc == 0)); then
    return 0
  fi
  if ((rc == 23 || rc == 24)); then
    local present=0
    remote_present "$ROOT/$name" || present=$?
    if ((present == 1)); then
      mkdir -p "$dst"
      printf 'ABSENT:%s\n' "$name"
      return 0
    elif ((present == 255)); then
      return 255
    fi
  fi
  return "$rc"
}

# sync_file <name>: single-file (or glob, e.g. 'GO-*.json') fetch into $EVID/.
# The source is left unquoted so a local FSD2_RSYNC_PREFIX expands the glob;
# with a remote prefix the glob is expanded by the remote shell.
sync_file() {
  local name=$1
  local src="$RPREFIX$ROOT/$name"
  local rc=0
  # shellcheck disable=SC2086
  rsync -a $src "$EVID/" || rc=$?
  if ((rc == 0)); then
    return 0
  fi
  if ((rc == 23 || rc == 24)); then
    local present=0
    remote_present "$ROOT/$name" || present=$?
    if ((present == 1)); then
      printf 'ABSENT:%s\n' "$name"
      return 0
    elif ((present == 255)); then
      return 255
    fi
  fi
  return "$rc"
}

# 1. Bounded sacct accounting for this array job (atomic: tmp + mv).
sacct_out="$EVID/accounting/$STAGE.sacct.txt"
sacct_tmp="$sacct_out.tmp.$$"
rc=0
$SSH "sacct -X -n -P --array -j $JOBID -o JobIDRaw,JobID,JobName,State,ExitCode,ElapsedRaw,Start,End,NodeList,MaxRSS,AllocTRES" >"$sacct_tmp" || rc=$?
if ((rc != 0)); then
  rm -f "$sacct_tmp"
  fail "sacct fetch failed rc=$rc" "$rc"
fi
mv -- "$sacct_tmp" "$sacct_out"
{
  date -u
  printf '# command: sacct -X -n -P --array -j %s -o JobIDRaw,JobID,JobName,State,ExitCode,ElapsedRaw,Start,End,NodeList,MaxRSS,AllocTRES\n' "$JOBID"
} >"$EVID/accounting/$STAGE.sacct.meta"

# 2. Directory syncs; results/ is restricted to JSON artifacts.
sync_dir receipts
sync_dir submissions
sync_dir logs
sync_dir results --include='*/' --include='*.json' --exclude='*'

# 3. Single files / globs, each individually tolerated as ABSENT.
sync_file 'GO-*.json'
sync_file staging-receipt.json
sync_file campaign.json
sync_file manifest.json
sync_file submissions.jsonl

# 4. Hash everything fetched since the previous collection.
utc=$(date -u +%Y%m%dT%H%M%SZ)
list=$(mktemp)
if [[ -e $EVID/.last-fetch ]]; then
  find "$EVID" -type f -newer "$EVID/.last-fetch"
else
  find "$EVID" -type f
fi | grep -v -e '/fetch-.*\.sha256$' -e '/\.last-fetch$' >"$list" || true
if [[ -s $list ]]; then
  xargs -r sha256sum <"$list" >"$EVID/fetch-$utc.sha256"
else
  : >"$EVID/fetch-$utc.sha256"
fi
rm -f "$list"
touch "$EVID/.last-fetch"
printf 'COLLECT=passed stage=%s job=%s\n' "$STAGE" "$JOBID"
