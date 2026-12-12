#!/usr/bin/env bash
# Install the single locked CPU environment shared by every blocking CPU lane.
#
# Resolving dependencies per job from pyproject.toml lets lanes drift apart and
# lets a lane install a different environment from the one the hosted baseline
# was measured in. Every blocking CPU job must therefore install from
# the historical CPU lock plus the approved verification-only extension through
# this script. Neither lock is a production dependency declaration.
#
# The CPU wheel index is mandatory: the lock pins torch==2.5.1+cpu, which the
# default index and the CUDA index do not publish.
set -euo pipefail

LOCKFILE="requirements/cpu.lock.txt"
CPU_WHEEL_INDEX="https://download.pytorch.org/whl/cpu"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=""

if [[ ! -f "$LOCKFILE" ]]; then
  echo "::error::$LOCKFILE is missing; the locked CPU environment cannot be installed"
  exit 1
fi

lock_sha256="$(python -c "
import hashlib, pathlib, sys
print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())
" "$LOCKFILE")"

echo "cpu_lock_sha256=$lock_sha256"
verification_lock_sha256="$(python -c 'from scripts.ci.verification_environment import verify_locks; print(verify_locks()["verification_lock_sha256"])')"
echo "verification_lock_sha256=$verification_lock_sha256"

python -m pip install --no-deps \
  --extra-index-url "$CPU_WHEEL_INDEX" \
  -r "$LOCKFILE"
python -m pip install --no-deps -e .
python scripts/ci/verification_environment.py --install

# Record the digest so every lane's environment identity is auditable from the
# run page alone, and so divergence between lanes is visible without artifacts.
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
  {
    echo "### locked CPU environment"
    echo
    echo "- cpu_lock_sha256: \`$lock_sha256\`"
    echo "- verification_lock_sha256: \`$verification_lock_sha256\`"
    echo "- extra_index_url: \`$CPU_WHEEL_INDEX\`"
  } >> "$GITHUB_STEP_SUMMARY"
fi

if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
  echo "cpu_lock_sha256=$lock_sha256" >> "$GITHUB_OUTPUT"
  echo "verification_lock_sha256=$verification_lock_sha256" >> "$GITHUB_OUTPUT"
fi
