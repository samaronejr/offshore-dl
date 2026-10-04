#!/usr/bin/env python3
"""Synchronous offline cell: fail chunk 1 attempt 1, succeed on attempt 2.

Only the submitter scheduler fixture executes this; no training or cluster I/O.
The receipt is a minimal simulation, not a claim-grade campaign artifact.
"""
import json
import os
from pathlib import Path

root = Path(os.environ["FHPO_ROOT"])
attempt = int(os.environ["FHPO_ATTEMPT"])
chunk = int(os.environ["FHPO_CHUNK"])
assert os.environ["FHPO_STAGE"] == "s1" and chunk == 1
exit_code = 72 if attempt == 1 else 0
receipts = root / "receipts"
receipts.mkdir(exist_ok=True)
with (receipts / f"cell-03.chunk-{chunk:02d}.attempt-{attempt}.json").open("x") as handle:
    json.dump({"stage": "s1", "chunk_index": chunk, "attempt": attempt,
               "disposition": "failed_execution" if exit_code else "artifact_ready",
               "exit_code": exit_code}, handle)
raise SystemExit(exit_code)
