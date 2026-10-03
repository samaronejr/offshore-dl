"""Executable responders for the Stage-2 CPU-lane tests; never remote."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> int:
    tool, *args = sys.argv[1:]
    log = Path(os.environ["FAKE_ARGV_LOG"])
    with log.open("a") as stream:
        stream.write(json.dumps({"tool": tool, "argv": args}) + "\n")
    if os.environ.get("FAKE_QUERY_FAIL") in (tool, "all"):
        print("scripted query failure", file=sys.stderr)
        return 1
    if tool == "sbatch":
        if os.environ.get("FAKE_SBATCH_LOST") == "1":
            return 0
        print(os.environ.get("FAKE_SBATCH_ID", "4242") + ";localfake")
        return 0
    if tool == "squeue":
        queue = os.environ.get("FAKE_QUEUE", "")
        if "--name" in args:
            print(os.environ.get("FAKE_RECONCILE_ID", ""), end="")
        elif "-j" in args:
            job = args[args.index("-j") + 1]
            print(
                "\n".join(
                    row for row in queue.splitlines() if row.split()[:1] == [job]
                ),
                end="",
            )
        else:
            print(queue, end="")
        return 0
    if tool == "sacct":
        if "--name" in args:
            print(os.environ.get("FAKE_RECONCILE_ID", ""), end="")
        else:
            print("JobID|State|ExitCode|Comment")
        return 0
    if tool == "scancel":
        return 0
    raise AssertionError("unexpected fake tool: " + tool)


if __name__ == "__main__":
    raise SystemExit(main())
