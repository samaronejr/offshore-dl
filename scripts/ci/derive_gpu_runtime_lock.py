#!/usr/bin/env python3
"""Derive the installable GPU runtime lock from the measured GPU snapshot.

The runtime image has no CUDA toolchain, so the two compiled extensions cannot
be installed by the resolver there. They are removed here and installed from
locally built wheels instead; their pinned versions are still enforced against
the full snapshot at build time.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

ROOT: Final = Path(__file__).resolve().parents[2]
SOURCE: Final = ROOT / "requirements" / "gpu.lock.txt"
DERIVED: Final = ROOT / "requirements" / "gpu-runtime.lock.txt"
EXCLUDED_PREFIXES: Final = (
    "causal_conv1d==",
    "causal-conv1d==",
    "mamba_ssm==",
    "mamba-ssm==",
)
HEADER: Final = (
    "# DERIVED from requirements/gpu.lock.txt -- do not hand-edit.\n"
    "# Regenerate with: python scripts/ci/derive_gpu_runtime_lock.py\n"
    "#\n"
    "# Identical to the measured GPU snapshot except that the two CUDA extensions\n"
    "# are removed: they are compiled in the wheelbuilder stage and installed from\n"
    "# local wheels, because the toolchain-free runtime image cannot build them.\n"
    "# Their pinned versions are still enforced against requirements/gpu.lock.txt\n"
    "# by scripts/ci/verify_gpu_runtime_environment.py at build time.\n"
    "#\n"
)


def render() -> str:
    kept = [
        line
        for line in SOURCE.read_text(encoding="utf-8").splitlines(keepends=True)
        if not line.strip().startswith(EXCLUDED_PREFIXES)
    ]
    return HEADER + "".join(kept)


def main() -> int:
    expected = render()
    if "--check" in sys.argv:
        actual = DERIVED.read_text(encoding="utf-8") if DERIVED.is_file() else ""
        if actual != expected:
            print("::error::gpu-runtime.lock.txt is stale; regenerate it")
            return 1
        print("gpu-runtime.lock.txt matches gpu.lock.txt")
        return 0
    DERIVED.write_text(expected, encoding="utf-8")
    print(f"wrote {DERIVED}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
