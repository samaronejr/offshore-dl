#!/usr/bin/env bash
# stage_campaign_root.sh - stage a fresh fsd2 campaign root on the SDumont2nd login node.
#
# Usage: stage_campaign_root.sh <ROOT>
#
# Everything needed is already under <ROOT> when called (placed by the local-side
# transfer): campaign.json, manifest.json, immutable-identities.json,
# source/hotpath-v1.bundle, data/processed/{ganymede,volve}/*, bin/*.
# Fail-closed: every guard prints 'fsd2: <REASON>' to stderr before exiting.
set -euo pipefail
umask 077
export GIT_OPTIONAL_LOCKS=0

fail() { printf 'fsd2: %s\n' "$1" >&2; exit "${2:-64}"; }

[ $# -eq 1 ] || fail "usage: stage_campaign_root.sh <ROOT>" 64
ROOT="$1"
case "$ROOT" in "" | /) fail "ROOT_INVALID" 64 ;; esac
[ -d "$ROOT" ] || fail "ROOT_MISSING=$ROOT" 64

# A completed staging is never re-run or partially overwritten.
[ -f "$ROOT/staging-receipt.json" ] && fail "ALREADY_STAGED" 11

CAMPAIGN_JSON="$ROOT/campaign.json"
MANIFEST_JSON="$ROOT/manifest.json"
BUNDLE_FILE="$ROOT/source/hotpath-v1.bundle"
for f in "$CAMPAIGN_JSON" "$MANIFEST_JSON" "$BUNDLE_FILE" "$ROOT/bin"; do
  [ -e "$f" ] || fail "MISSING_INPUT=$(basename "$f")" 64
done

campaign_vars="$(python3 - "$CAMPAIGN_JSON" <<'PY'
import json
import sys

c = json.load(open(sys.argv[1]))
cs = c["compute_source"]
print(
    " ".join(
        [
            c["manifest"]["sha256"],
            cs["bundle_sha256"],
            cs["bundle_ref"],
            cs["commit"],
            cs["tree"],
            c["sif"]["sha256"],
        ]
    )
)
PY
)" || fail "CAMPAIGN_UNREADABLE" 64
read -r MANIFEST_SHA_EXP BUNDLE_SHA_EXP BUNDLE_REF PIN TREE SIF_SHA <<<"$campaign_vars"
[ -n "$SIF_SHA" ] || fail "CAMPAIGN_UNREADABLE" 64

CAMPAIGN_SHA="$(sha256sum "$CAMPAIGN_JSON" | awk '{print $1}')" || fail "HASH_FAILED=campaign.json" 65
MANIFEST_SHA="$(sha256sum "$MANIFEST_JSON" | awk '{print $1}')" || fail "HASH_FAILED=manifest.json" 65
[ "$MANIFEST_SHA" = "$MANIFEST_SHA_EXP" ] || fail "MANIFEST_MISMATCH" 65
BUNDLE_SHA="$(sha256sum "$BUNDLE_FILE" | awk '{print $1}')" || fail "HASH_FAILED=bundle" 65
[ "$BUNDLE_SHA" = "$BUNDLE_SHA_EXP" ] || fail "BUNDLE_SHA_MISMATCH" 65

# --- compute source: clone from the bundle, verify inside the clone, detach at PIN ---
checkout_ok() {
  [ -d "$ROOT/checkout/.git" ] || return 1
  [ "$(git -C "$ROOT/checkout" rev-parse HEAD 2>/dev/null)" = "$PIN" ] || return 1
  [ "$(git -C "$ROOT/checkout" rev-parse 'HEAD^{tree}' 2>/dev/null)" = "$TREE" ] || return 1
  [ -z "$(git -C "$ROOT/checkout" status --porcelain=v1 --untracked-files=all 2>/dev/null)" ] || return 1
  return 0
}

if checkout_ok; then
  : # resume path: a previous run already cloned and verified; do not re-clone
else
  if [ -e "$ROOT/checkout" ]; then
    chmod -R u+w "$ROOT/checkout" 2>/dev/null || true
    rm -rf "$ROOT/checkout"
  fi
  clone_err="$(
    git init --quiet "$ROOT/checkout" 2>&1 &&
      git -C "$ROOT/checkout" fetch --quiet "$BUNDLE_FILE" '+refs/*:refs/*' 2>&1
  )" \
    || fail "BUNDLE_INVALID clone_failed${clone_err:+: $clone_err}" 65
  # git bundle verify requires repository context; run it inside the fresh clone.
  verify_out="$(git -C "$ROOT/checkout" bundle verify "$BUNDLE_FILE" 2>&1)" \
    || fail "BUNDLE_INVALID verify_failed" 65
  grep -qF "$BUNDLE_REF" <<<"$verify_out" || fail "BUNDLE_INVALID missing_ref" 65
  grep -qF "$PIN $BUNDLE_REF" <<<"$verify_out" || fail "BUNDLE_INVALID wrong_commit" 65
  git -C "$ROOT/checkout" checkout --detach --quiet "$PIN" 2>/dev/null \
    || fail "BUNDLE_INVALID checkout_failed" 65
  checkout_ok || fail "CHECKOUT_MISMATCH" 67
fi
# Bind target for the container; git-ignored so the checkout stays clean.
mkdir -p "$ROOT/checkout/data/processed" || fail "CHECKOUT_DATA_DIR" 73
[ -z "$(git -C "$ROOT/checkout" status --porcelain=v1 --untracked-files=all 2>/dev/null)" ] \
  || fail "CHECKOUT_DIRTY" 67
chmod -R a-w "$ROOT/checkout" || fail "CHECKOUT_CHMOD" 73

# --- data: every listed file must hash to its governed identity ---
data_tsv="$(python3 - "$CAMPAIGN_JSON" <<'PY'
import json
import sys

for f in json.load(open(sys.argv[1]))["data"]["files"]:
    print(f["path"] + "\t" + f["sha256"])
PY
)" || fail "CAMPAIGN_UNREADABLE" 64

count=0
while IFS=$'\t' read -r rel sha; do
  [ -n "$rel" ] || continue
  target="$ROOT/data/processed/${rel#data/processed/}"
  [ -f "$target" ] || fail "DATA_MISSING=$rel" 69
  actual="$(sha256sum "$target" | awk '{print $1}')" || fail "HASH_FAILED=$rel" 69
  [ "$actual" = "$sha" ] || fail "DATA_MISMATCH=$rel" 69
  count=$((count + 1))
done <<<"$data_tsv"
[ "$count" -eq 13 ] || fail "DATA_COUNT=$count" 69

# --- output layout BEFORE SIF resolution: a SIF_REBUILD_REQUIRED exit leaves ---
# --- the rebuild job its log directory and the submission journal.           ---
mkdir -p "$ROOT/logs" "$ROOT/results" "$ROOT/receipts" "$ROOT/accounting" \
  "$ROOT/submissions" "$ROOT/sif" || fail "MKDIR_FAILED" 73
[ -f "$ROOT/submissions.jsonl" ] || : >"$ROOT/submissions.jsonl"

# --- SIF: reuse a governed copy by hash, or accept the rebuilt destination ---
SIF_DEST="$ROOT/sif/offshore-dl_train.sif"
SIF_SOURCE=""
if [ -f "$SIF_DEST" ]; then
  sif_actual="$(sha256sum "$SIF_DEST" | awk '{print $1}')" || fail "HASH_FAILED=sif" 66
  [ "$sif_actual" = "$SIF_SHA" ] || fail "SIF_MISMATCH" 66
  SIF_SOURCE="rebuilt"
else
  cand_text="$(python3 - "$CAMPAIGN_JSON" <<'PY'
import json
import sys

for p in json.load(open(sys.argv[1]))["sif"]["candidate_remote_paths"]:
    print(p)
PY
  )" || fail "CAMPAIGN_UNREADABLE" 64
  SEARCH_ROOT="${FSD2_SIF_SEARCH_ROOT:-/scratch/hubdigital_coppe/samarone.lima}"
  candidates=()
  while IFS= read -r p; do
    [ -n "$p" ] && candidates+=("$p")
  done <<<"$cand_text"
  while IFS= read -r p; do
    [ -n "$p" ] && candidates+=("$p")
  done < <(find "$SEARCH_ROOT" -maxdepth 4 -type f -name '*.sif' -size +5G 2>/dev/null | head -5)
  for cand in "${candidates[@]}"; do
    [ -f "$cand" ] || continue
    cand_sha="$(sha256sum "$cand" | awk '{print $1}')" || continue
    if [ "$cand_sha" = "$SIF_SHA" ]; then
      cp -- "$cand" "$SIF_DEST" || fail "SIF_COPY_FAILED" 73
      chmod 0444 "$SIF_DEST" || fail "SIF_CHMOD" 73
      recheck="$(sha256sum "$SIF_DEST" | awk '{print $1}')" || fail "HASH_FAILED=sif" 66
      [ "$recheck" = "$SIF_SHA" ] || fail "SIF_MISMATCH" 66
      SIF_SOURCE="$cand"
      break
    fi
  done
fi

if [ -z "$SIF_SOURCE" ]; then
  python3 - "$ROOT" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone

root = sys.argv[1]
status = {
    "schema": "fsd2-staging-status-v1",
    "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "root": root,
    "step": "sif_resolution",
    "detail": "SIF_REBUILD_REQUIRED",
}
tmp = os.path.join(root, ".staging-status.json.tmp")
with open(tmp, "w") as fh:
    json.dump(status, fh, indent=2, sort_keys=True)
    fh.write("\n")
os.replace(tmp, os.path.join(root, "staging-status.json"))
PY
  echo "SIF_REBUILD_REQUIRED"
  exit 10
fi

# --- staging receipt (atomic) ---
UTC_NOW="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
HOSTNAME_F="$(hostname -f 2>/dev/null || hostname)"
HEAD_NOW="$(git -C "$ROOT/checkout" rev-parse HEAD)"
TREE_NOW="$(git -C "$ROOT/checkout" rev-parse 'HEAD^{tree}')"

ROOT="$ROOT" UTC="$UTC_NOW" HOSTNAME_F="$HOSTNAME_F" HEAD_NOW="$HEAD_NOW" \
  TREE_NOW="$TREE_NOW" SIF_DEST="$SIF_DEST" SIF_SHA="$SIF_SHA" \
  SIF_SOURCE="$SIF_SOURCE" MANIFEST_SHA="$MANIFEST_SHA" \
  CAMPAIGN_SHA="$CAMPAIGN_SHA" DATA_COUNT="$count" \
  python3 - <<'PY'
import hashlib
import json
import os

root = os.environ["ROOT"]
bins = {}
for name in sorted(os.listdir(os.path.join(root, "bin"))):
    p = os.path.join(root, "bin", name)
    if os.path.isfile(p):
        with open(p, "rb") as fh:
            bins[name] = hashlib.sha256(fh.read()).hexdigest()
receipt = {
    "schema": "fsd2-staging-v1",
    "utc": os.environ["UTC"],
    "hostname": os.environ["HOSTNAME_F"],
    "root": root,
    "checkout_head": os.environ["HEAD_NOW"],
    "checkout_tree": os.environ["TREE_NOW"],
    "porcelain_empty": True,
    "data_files_verified": int(os.environ["DATA_COUNT"]),
    "sif_path": os.environ["SIF_DEST"],
    "sif_sha256": os.environ["SIF_SHA"],
    "sif_source": os.environ["SIF_SOURCE"],
    "manifest_sha256": os.environ["MANIFEST_SHA"],
    "campaign_sha256": os.environ["CAMPAIGN_SHA"],
    "bin": bins,
}
tmp = os.path.join(root, ".staging-receipt.json.tmp")
with open(tmp, "w") as fh:
    json.dump(receipt, fh, indent=2, sort_keys=True)
    fh.write("\n")
os.replace(tmp, os.path.join(root, "staging-receipt.json"))
PY

echo "STAGING=passed"
