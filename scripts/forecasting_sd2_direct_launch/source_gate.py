"""Verify the checkout in the container's --pwd /compute working directory."""

from __future__ import annotations

import os
import subprocess
import sys


def main() -> int:
    if len(sys.argv) != 3:
        print("fsd2: SOURCE_GATE_EXPECTED_HEAD_TREE_REQUIRED", file=sys.stderr)
        return 67
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    try:
        # The launcher sets --pwd /compute for both this gate and science.
        head, tree, status = (
            subprocess.run(
                ["git", *args], env=env, check=True, capture_output=True, text=True
            ).stdout.strip()
            for args in (
                ["rev-parse", "HEAD"],
                ["rev-parse", "HEAD^{tree}"],
                ["status", "--porcelain=v1", "--untracked-files=all"],
            )
        )
        if head != sys.argv[1] or tree != sys.argv[2] or status:
            raise RuntimeError(f"SOURCE_MISMATCH head={head} tree={tree} status={status!r}")
        print(f"SOURCE_GATE=passed {head} {tree}", flush=True)
    except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        print(f"fsd2: SOURCE_GATE_FAILED {exc}", file=sys.stderr)
        return 67
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
