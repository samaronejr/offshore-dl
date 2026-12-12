"""Host-only Slurm endpoint resolution, using only the Python standard library."""
from __future__ import annotations

import math
import os
import subprocess
import sys
from datetime import datetime


def allocation_endpoints() -> tuple[float, float]:
    start = os.environ.get("SLURM_JOB_START_TIME")
    end = os.environ.get("SLURM_JOB_END_TIME")
    if start is None or end is None:
        try:
            result = subprocess.run(
                ["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]],
                capture_output=True, text=True, check=True, timeout=10,
            )
            fields = dict(token.split("=", 1) for token in result.stdout.split() if "=" in token)
            # Offset-free Slurm timestamps use the HOST's cluster timezone.
            if start is None:
                start = str(datetime.fromisoformat(fields["StartTime"]).timestamp())
            if end is None:
                end = str(datetime.fromisoformat(fields["EndTime"]).timestamp())
        except (OSError, subprocess.SubprocessError, KeyError, ValueError) as error:
            raise ValueError("Cannot resolve allocation start/end from host scontrol") from error
    try:
        endpoints = float(start), float(end)
    except ValueError as error:
        raise ValueError("Invalid allocation timestamps") from error
    if not all(math.isfinite(value) for value in endpoints):
        raise ValueError("Invalid allocation timestamps")
    return endpoints


if __name__ == "__main__":
    try:
        print(*(format(value, ".17g") for value in allocation_endpoints()))
    except ValueError as error:
        print(f"ALLOCATION_TIMESTAMPS=refused: {error}", file=sys.stderr)
        sys.exit(4)
