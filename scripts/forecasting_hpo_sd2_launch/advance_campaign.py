#!/usr/bin/env python3
"""Idempotent chunk-chain driver for one fhpo stage (task-r15).

``advance`` decides, from durable evidence only, whether a stage needs another
submission right now, which identity (chunk, attempt) it is and which cells it
covers, records that decision durably, and then invokes the PRODUCTION
submitter (``bin/submit_hpo_cells.sh``) at most once. It never calls
``sbatch`` itself: the submitter stays the only scheduler-mutating path and
keeps its own replay guards (intent file, squeue/sacct identity, capacity).
It never cancels, requeues, or inspects sibling jobs: the only scheduler
queries are ``squeue``/``sacct`` scoped to the invoking user AND the stage's
own job names.

Running it twice cannot resubmit a study's outstanding identity. In grouped
mode an outstanding task makes the stage WAIT; in opt-in cell mode a second
tick may submit a different idle study.

Decision per cell (pure function ``classify_cell``):
    unstarted  no receipts and an empty/absent study      -> chunk 1, attempt 1
    advance    artifact_ready (non-final) or chunk_exhausted -> chunk C+1, attempt 1
    retry      failed_execution/killed_* on attempt 1      -> chunk C, attempt 2
    done       artifact_ready with chunk_role=finalize, or an oracle-validated cell
    stop       finalize_blocked, STUDY_STATE_LOST, gate/setup/unknown exits,
               attempts exhausted, chunk ceiling, deterministic refusal
               (NO_TRIAL_FITS / FINALIZE_NO_WALLTIME that no fresh chunk can
               satisfy), a COMPLETE or attempted count that regressed, an
               unreadable or unexpectedly missing study DB, a submitted task
               that ended without a receipt, or an identity already used for
               a subset that excluded the cell (IDENTITY_TAKEN)

Grouped default: WAIT while any task is outstanding; otherwise submit one
stage/chunk/attempt identity, retries before the next chunk (lockstep).
Opt-in --cell-mode: submit one idle cell per tick while siblings keep running;
receipt plus terminal scheduler evidence releases the latest writer. The
submitter reconciles all older writers under its own lock and preserves
legacy grouped reservations. A durable cell-mode latch prevents old grouped
controllers from submitting after the transition. Neither mode bypasses
stage-level blockers (gate missing, unresolved/invisible submission, query
failure). DONE only when no cell can advance and none is in flight.

Records: ``advance/<stage>.decisions.jsonl`` (append, fsync) and
``advance/<stage>.latest.json`` under the evidence root.

Exit codes: 0 SUBMIT/WAIT/DONE, 2 evidence/contract error, 6 STOP (a human
is needed), 7 the submitter refused (its own exit code is in the record).
"""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import importlib.util
import json
import os
import re
import sqlite3
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Optional
from urllib.parse import quote as _uri_quote

LAUNCH_DIR: Final = Path(__file__).resolve().parent


def _load_tools():
    """Import the sibling fhpo_tools module (bundle loading, constants)."""
    if "fhpo_tools" in sys.modules:
        return sys.modules["fhpo_tools"]
    spec = importlib.util.spec_from_file_location(
        "fhpo_tools", LAUNCH_DIR / "fhpo_tools.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("fhpo_tools.py not found next to advance_campaign.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["fhpo_tools"] = module
    spec.loader.exec_module(module)
    return module


tools = _load_tools()
if str(LAUNCH_DIR) not in sys.path:
    sys.path.insert(0, str(LAUNCH_DIR))
import amend_campaign as amend

ToolError = tools.ToolError
EXIT_EVIDENCE: Final = tools.EXIT_EVIDENCE
EXIT_STOP: Final = 6
EXIT_SUBMIT_FAILED: Final = 7
ADVANCE_SCHEMA: Final = "fhpo-advance-v1"
MARGIN_S: Final = tools.MARGIN_S
TERMINAL_ACCOUNTING_STATES: Final = frozenset({
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
})
# A `submitted` journal row whose job neither squeue nor sacct can see for
# longer than this is an anomaly, not accounting lag (MinJobAge is 300 s).
SUBMISSION_VISIBILITY_GRACE_S: Final = 3600
ADVANCING_STATES: Final = ("unstarted", "advance", "retry")


# ------------------------------------------------------------------ helpers


def _utc_now() -> str:
    # datetime.UTC is unavailable on the supported Python 3.9 hosts.
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: UP017


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        # Preserve path/exception conversion order in the public refusal.
        raise ToolError(EXIT_EVIDENCE, "UNREADABLE %s: %s" % (path, error)) from error  # noqa: UP031
    except json.JSONDecodeError as error:
        # Preserve path/exception conversion order in the public refusal.
        raise ToolError(EXIT_EVIDENCE, "INVALID_JSON %s: %s" % (path, error)) from error  # noqa: UP031
    if not isinstance(value, dict):
        # Keep tuple-sensitive percent conversion of the supplied path.
        raise ToolError(EXIT_EVIDENCE, "NOT_A_JSON_OBJECT %s" % path)  # noqa: UP031
    return value


def _write_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


# Retain a real Optional use so the existing imported binding stays intentional.
def _opt_str(obj: Mapping, key: str) -> Optional[str]:  # noqa: UP045
    value = obj.get(key)
    return value if isinstance(value, str) else None


def _opt_int(obj: Mapping, key: str) -> int | None:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _finite(value: object) -> bool:
    import math
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(float(value)))


def _parse_walltime(text: str) -> int:
    match = re.fullmatch(r"([0-9]+):([0-5][0-9]):([0-5][0-9])", text)
    if match is None:
        # Keep tuple-sensitive repr conversion of invalid public walltime input.
        raise ToolError(EXIT_EVIDENCE, "WALLTIME_SHAPE %r" % text)  # noqa: UP031
    hours, minutes, seconds = (int(group) for group in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def expand_array_spec(spec: str) -> list:
    """Expand a Slurm array spec (`0-3`, `1,3`, `0-3%8`, `[1-3]`) to indices."""
    text = spec.strip().strip("[]").split("%")[0]
    indices: list = []
    for part in text.split(","):
        if not part:
            continue
        part = part.split(":")[0]
        ends = [int(value) for value in part.split("-")]
        indices.extend(range(ends[0], ends[-1] + 1))
    return indices


def array_spec(indices: Sequence[int]) -> str:
    """Compact spec (`0-3`, `1,3`, `0,2-3`) for an index set."""
    ordered = sorted({int(index) for index in indices})
    if not ordered:
        raise ToolError(EXIT_EVIDENCE, "EMPTY_ARRAY")
    runs: list = []
    start = previous = ordered[0]
    for index in ordered[1:]:
        if index == previous + 1:
            previous = index
            continue
        runs.append((start, previous))
        start = previous = index
    runs.append((start, previous))
    return ",".join(str(low) if low == high else f"{low:d}-{high:d}"
                    for low, high in runs)


def study_counts_ro(db_path: Path, study_name: str) -> tuple[dict | None, str | None]:
    """Five-state trial counts read-only (`mode=ro`): (None, None) when the DB
    is absent, (None, error) when it cannot be trusted."""
    if not db_path.is_file():
        return None, None
    try:
        connection = sqlite3.connect(
            f"file:{_uri_quote(str(db_path))!s}?mode=ro", uri=True)
    except sqlite3.Error as error:
        # Preserve the sqlite exception's percent-string protocol.
        return None, "OPEN_FAILED %s" % error  # noqa: UP031
    try:
        integrity = connection.execute("PRAGMA integrity_check").fetchall()
        if integrity != [("ok",)]:
            return None, "INTEGRITY_CHECK_FAILED"
        rows = connection.execute(
            "SELECT t.state, COUNT(*) FROM trials t JOIN studies s "
            "ON t.study_id = s.study_id WHERE s.study_name = ? GROUP BY t.state",
            (study_name,)).fetchall()
    except sqlite3.Error as error:
        # Preserve the sqlite exception's percent-string protocol.
        return None, "QUERY_FAILED %s" % error  # noqa: UP031
    finally:
        connection.close()
    names = {"COMPLETE": "complete", "PRUNED": "pruned", "FAIL": "failed",
             "RUNNING": "running", "WAITING": "waiting"}
    counts = {"total": 0, "complete": 0, "pruned": 0, "failed": 0,
              "running": 0, "waiting": 0}
    for state, number in rows:
        key = names.get(state)
        if key is not None:
            counts[key] += int(number)
            counts["total"] += int(number)
    return counts, None


def measured_cost_entry(measured_cost: object, cell_id: str) -> dict | None:
    """The planner's per-cell cost (per_trial_s, final_eval_s, overhead_s) or
    None; lenient mirror of the cell script's measured_cost_for."""
    if not isinstance(measured_cost, dict):
        return None
    cells = measured_cost.get("cells")
    entry = cells.get(cell_id) if isinstance(cells, dict) else None
    if entry is None and "per_trial_s" in measured_cost:
        entry = measured_cost
    if not isinstance(entry, dict):
        return None
    cost: dict = {}
    for key in ("per_trial_s", "final_eval_s", "overhead_s"):
        value = entry.get(key)
        if value is None and key == "overhead_s":
            value = 0.0
        if value is None or not _finite(value):
            return None
        cost[key] = float(value)
    return cost


def refusal_is_deterministic(reason: str | None, cost: dict | None,
                             walltime_s: int) -> bool:
    """True when a chunk_exhausted refusal recurs on EVERY fresh chunk.

    The planner refuses NO_TRIAL_FITS when remaining_walltime_s <
    per_trial_s + overhead_s + MARGIN_S and FINALIZE_NO_WALLTIME when it is
    below final_eval_s + overhead_s + MARGIN_S; remaining walltime never
    exceeds the stage walltime, so a need above the walltime can never be
    met and resubmission is a proven no-op (cell 0's expected refusal).
    """
    if cost is None:
        return False
    if reason == "NO_TRIAL_FITS":
        return cost["per_trial_s"] + cost["overhead_s"] + MARGIN_S > walltime_s
    if reason == "FINALIZE_NO_WALLTIME":
        return cost["final_eval_s"] + cost["overhead_s"] + MARGIN_S > walltime_s
    return False


def receipt_summary(chunk: int, attempt: int, path: Path) -> dict:
    row = _read_json(path)
    tools.check_batch_receipt(row, path.parent.parent)
    final_eval = row.get("final_eval")
    return {
        "chunk": chunk,
        "attempt": attempt,
        "path": str(path),
        "disposition": _opt_str(row, "disposition"),
        "chunk_role": _opt_str(row, "chunk_role"),
        "final_eval": final_eval if isinstance(final_eval, bool) else None,
        "plan_reason": _opt_str(row, "plan_reason"),
        "attempted_cumulative": _opt_int(row, "attempted_cumulative"),
        "n_trials_complete": _opt_int(row, "n_trials_complete"),
        "n_trials_pruned": _opt_int(row, "n_trials_pruned"),
        "n_trials_target": _opt_int(row, "n_trials_target"),
        "worker_exit_warnings": row.get("worker_exit_warnings", []),
    }


# ------------------------------------------------------------ pure decision


def classify_cell(
    *,
    index: int,
    receipts: Sequence[dict],
    counts: dict | None,
    db_error: str | None,
    validated_status: str | None,
    target: int,
    evaluated_floor: int,
    ceiling: int,
    walltime_s: int,
    cost: dict | None,
    retry_dispositions: frozenset,
    resubmit_dispositions: frozenset,
    max_attempts: int,
) -> dict:
    """Pure per-cell decision from durable evidence (see module docstring).

    Returns {"index", "state": unstarted|advance|retry|done|stop, "reason",
    "next_chunk", "next_attempt", "predicted_role", "predicted_plan",
    "latest", "counts"}. Nothing here predicts a planner verdict that only a
    receipt can establish: a target-met study is submitted as its FINALIZE
    chunk and the cell runner writes the canonical finalize/finalize_blocked
    receipt; the driver only refuses to repeat what a receipt already proved.
    """
    ordered = sorted(receipts, key=lambda row: (row["chunk"], row["attempt"]))
    latest = ordered[-1] if ordered else None
    result: dict = {
        "index": index, "state": "stop", "reason": None,
        "next_chunk": None, "next_attempt": None,
        "predicted_role": None, "predicted_plan": None,
        "latest": latest, "counts": counts,
    }

    def stop(reason: str) -> dict:
        result.update(state="stop", reason=reason)
        return result

    def done(reason: str) -> dict:
        result.update(state="done", reason=reason)
        return result

    if validated_status == "validated":
        return done("VALIDATED")
    if validated_status == "failed_execution":
        return stop("ORACLE_REJECTED")
    if db_error is not None:
        # Preserve tuple-sensitive conversion of the supplied database error.
        return stop("STUDY_DB_UNREADABLE:%s" % db_error)  # noqa: UP031
    # Monotonicity across receipts, then the live DB against the latest one.
    # itertools.pairwise is unavailable on the supported Python 3.9 hosts.
    for previous, current in zip(ordered, ordered[1:]):  # noqa: RUF007
        for key in ("n_trials_complete", "attempted_cumulative"):
            before, after = previous.get(key), current.get(key)
            if before is not None and after is not None and after < before:
                # Keep percent integer coercion of unnormalized receipt counters.
                return stop("NON_MONOTONIC_TRIALS:%s:chunk-%02d.attempt-%d:%d<%d"  # noqa: UP031
                            % (key, current["chunk"], current["attempt"], after, before))
    if latest is not None and counts is not None:
        for key, live in (("n_trials_complete", counts["complete"]),
                          ("attempted_cumulative", counts["total"])):
            recorded = latest.get(key)
            if recorded is not None and live < recorded:
                # Keep integer coercion of caller-supplied live and recorded counters.
                return stop("NON_MONOTONIC_TRIALS:%s:db:%d<%d" % (key, live, recorded))  # noqa: UP031
    if latest is not None and counts is None and (latest.get("attempted_cumulative") or 0) > 0:
        return stop("STUDY_DB_MISSING")
    if counts is not None and counts["total"] >= target:
        evaluated = counts["complete"] + counts["pruned"]
        result["predicted_role"] = "finalize"
        result["predicted_plan"] = ("finalize_blocked"
                                    if counts["complete"] < 1 or evaluated < evaluated_floor
                                    else "finalize")
    else:
        result["predicted_role"] = "trial"
        result["predicted_plan"] = "run"

    if latest is None:
        if counts is not None and counts["total"] > 0:
            # A first chunk must start from an empty study; the cell runner
            # would refuse this as STUDY_STATE_LOST UNEXPECTED_STUDY_DB.
            # Preserve percent integer truncation of the public counts mapping.
            return stop("UNEXPECTED_STUDY_DB:%d" % counts["total"])  # noqa: UP031
        result.update(state="unstarted", reason="NO_RECEIPTS",
                      next_chunk=1, next_attempt=1)
        return result

    disposition = latest["disposition"]
    chunk, attempt = latest["chunk"], latest["attempt"]
    if disposition == "artifact_ready":
        role = latest.get("chunk_role")
        finalized = role == "finalize" or (
            role is None and latest.get("final_eval") is True
            and (latest.get("attempted_cumulative") or 0) >= target)
        if finalized:
            return done("FINALIZED")
        next_chunk, next_attempt, state, reason = chunk + 1, 1, "advance", "artifact_ready"
    elif disposition in resubmit_dispositions:
        code = latest.get("plan_reason")
        if refusal_is_deterministic(code, cost, walltime_s):
            # Retain tuple-sensitive percent conversion of the raw refusal code.
            return stop("REFUSAL_DETERMINISTIC:%s" % code)  # noqa: UP031
        next_chunk, next_attempt, state, reason = (
            chunk + 1, 1, "advance", "resubmit:%s" % (code or disposition))
    elif disposition in retry_dispositions:
        if attempt >= max_attempts:
            # Preserve the raw disposition's percent-string protocol.
            return stop("ATTEMPTS_EXHAUSTED:%s" % disposition)  # noqa: UP031
        next_chunk, next_attempt, state, reason = (
            # Preserve the same raw disposition conversion in the retry record.
            chunk, attempt + 1, "retry", "retry:%s" % disposition)  # noqa: UP031
    elif disposition == "finalize_blocked":
        return stop("FINALIZE_BLOCKED:%s" % (latest.get("plan_reason") or ""))
    elif disposition == "STUDY_STATE_LOST":
        return stop("STUDY_STATE_LOST:%s" % (latest.get("plan_reason") or ""))
    else:
        return stop("UNEXPECTED_DISPOSITION:%s" % (disposition or "none"))
    if next_chunk > ceiling:
        # Keep percent integer truncation of public chunk and ceiling values.
        return stop("CHUNK_CEILING:%d>%d" % (next_chunk, ceiling))  # noqa: UP031
    result.update(state=state, reason=reason, next_chunk=next_chunk,
                  next_attempt=next_attempt)
    return result


def choose_identity(classified: Mapping) -> tuple[tuple[int, int], list] | None:
    """Lockstep aggregation: the single identity this run may submit.

    Retries (attempt 2) precede any next chunk; among candidates the lowest
    (chunk, attempt) wins and every other advancing cell waits. None when no
    cell can advance.
    """
    active = {index: entry for index, entry in classified.items()
              if entry["state"] in ADVANCING_STATES}
    if not active:
        return None
    retries = {index: entry for index, entry in active.items()
               if entry["state"] == "retry"}
    pool = retries if retries else active
    identity = min((entry["next_chunk"], entry["next_attempt"]) for entry in pool.values())
    chosen = sorted(index for index, entry in pool.items()
                    if (entry["next_chunk"], entry["next_attempt"]) == identity)
    return identity, chosen


# ------------------------------------------------------------- journal/probe


def _journal_rows(path: Path) -> list:
    if not path.is_file():
        return []
    rows: list = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            # Preserve path/exception conversion order in the journal refusal.
            raise ToolError(EXIT_EVIDENCE, "INVALID_JSON %s:%d: %s" % (path, number, error)) from error  # noqa: UP031
        if not isinstance(value, dict):
            # Keep public path conversion before the journal line-number formatting.
            raise ToolError(EXIT_EVIDENCE, "NOT_A_JSON_OBJECT %s:%d" % (path, number))  # noqa: UP031
        rows.append(value)
    return rows


def journal_jobs(evid: Path, stage_label: str) -> dict:
    """Non-dry-run submission identities of one stage from submissions.jsonl:
    job_name -> {chunk, attempt, indices, intent_utc, job_id, label}."""
    jobs: dict = {}
    for row in _journal_rows(evid / "submissions.jsonl"):
        if row.get("stage") != stage_label or row.get("dry_run") is not False:
            continue
        name = _opt_str(row, "job_name")
        if name is None:
            continue
        kind = row.get("kind")
        if kind == "intent":
            argv = row.get("argv") if isinstance(row.get("argv"), list) else []
            spec = next((token[len("--array="):] for token in argv
                         if isinstance(token, str) and token.startswith("--array=")), None)
            if spec is None:
                # Preserve tuple-sensitive conversion of the unnormalized intent name.
                raise ToolError(EXIT_EVIDENCE, "INTENT_WITHOUT_ARRAY %s" % name)  # noqa: UP031
            chunk, attempt = _opt_int(row, "chunk_index"), _opt_int(row, "attempt")
            if chunk is None or attempt is None:
                # Preserve the same raw intent-name conversion on invalid identity.
                raise ToolError(EXIT_EVIDENCE, "INTENT_IDENTITY_INVALID %s" % name)  # noqa: UP031
            jobs[name] = {"job_name": name, "chunk": chunk, "attempt": attempt,
                          "indices": expand_array_spec(spec),
                          "intent_utc": _opt_str(row, "utc"),
                          "job_id": None, "label": None}
        elif name in jobs:
            if kind == "submitted":
                jobs[name]["job_id"] = str(row.get("job_id"))
            elif kind in ("refused", "unknown"):
                jobs[name]["label"] = _opt_str(row, "label") or kind
    return jobs


def parse_scheduler_rows(text: str) -> dict:
    """`JOBID[_IDX|_[spec]]|STATE` lines -> {array_index: base_state}; a
    non-array job maps to index None."""
    states: dict = {}
    for line in text.splitlines():
        value = line.strip().rstrip("|")
        if not value:
            continue
        match = re.fullmatch(
            r"([1-9][0-9]*)(?:_([0-9]+|\[[0-9,:%-]+\]))?\|([A-Za-z_]+\+?)(?:\s.*)?", value)
        if match is None:
            # Preserve tuple-sensitive repr conversion of the malformed scheduler row.
            raise ToolError(EXIT_STOP, "UNRECOGNIZED_SCHEDULER_ROW %r" % value)  # noqa: UP031
        state = match.group(3).rstrip("+")
        suffix = match.group(2)
        if suffix is None:
            states[None] = state
        elif suffix.startswith("["):
            for index in expand_array_spec(suffix):
                states[index] = state
        else:
            states[int(suffix)] = state
    return states


def probe_job(user: str, job_name: str, since: str) -> dict:
    """Own-user, own-job-name scheduler view: {"queue": {idx: state},
    "acct": {idx: state}}; any query failure raises (closed world)."""
    view: dict = {"queue": {}, "acct": {}}
    commands = {
        "queue": ["squeue", "-r", "-h", "-u", user, "--name=" + job_name, "-o", "%i|%T"],
        "acct": ["sacct", "-X", "-n", "-P", "-u", user, "--name=" + job_name,
                 "-S", since, "-o", "JobID,State"],
    }
    for key, argv in commands.items():
        try:
            result = subprocess.run(argv, text=True, capture_output=True, timeout=60,
                                    check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            # Keep command/exception conversion order in the scheduler refusal.
            raise ToolError(EXIT_STOP, "SCHEDULER_QUERY_FAILED %s: %s" % (argv[0], error))  # noqa: UP031
        if result.returncode != 0:
            # Keep return-code coercion and stderr conversion in the failure message.
            raise ToolError(EXIT_STOP, "SCHEDULER_QUERY_FAILED %s rc=%d %s"  # noqa: UP031
                            % (argv[0], result.returncode, result.stderr.strip()))
        view[key] = parse_scheduler_rows(result.stdout)
    return view


# ----------------------------------------------------------------- command


def cmd_advance(evid: Path, stage_label: str, *, dry_run: bool,
                submitter: Path | None, cell_mode: bool = False,
                batch_mode: bool = False) -> int:
    cell_mode = cell_mode or batch_mode
    bundle = tools.load_bundle(evid)
    stage = bundle.stage(stage_label)
    # One driver at a time per root: an overlapping tick (timer + manual run)
    # answers WAIT instead of racing the submitter's own flock/intent guards.
    lock_dir = bundle.evid / "advance"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock = (lock_dir / ".lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        # Preserve the public stage label's percent-string conversion on lock refusal.
        print("ADVANCE stage=%s decision=WAIT reason=ADVANCE_LOCKED chunk=- attempt=- array=-"  # noqa: UP031
              % stage_label)
        return 0
    try:
        return _advance_locked(bundle, stage, stage_label, dry_run=dry_run,
                               submitter=submitter, cell_mode=cell_mode, batch_mode=batch_mode)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def _advance_locked(bundle, stage, stage_label: str, *, dry_run: bool,
                    submitter: Path | None, cell_mode: bool = False,
                    batch_mode: bool = False) -> int:
    preflight = stage_label == "s0"
    batch = None
    if batch_mode:
        import importlib
        if str(LAUNCH_DIR) not in sys.path:
            sys.path.insert(0, str(LAUNCH_DIR))
        batch = importlib.import_module("hpo_batch")
    raw = _read_json(bundle.evid / "campaign.json")
    remote = raw.get("remote")
    if not isinstance(remote, dict):
        remote = {}
    user = _opt_str(remote, "user") or os.environ.get("USER") or ""
    if not user:
        raise ToolError(EXIT_EVIDENCE, "SUBMISSION_USER_UNKNOWN")
    try:
        chain, amendment_head = amend.load_chain(bundle.evid)
    except (ValueError, OSError, KeyError, TypeError) as error:  # AmendmentError is a ValueError
        # Preserve the amendment exception's percent-string conversion.
        raise ToolError(EXIT_EVIDENCE, "AMENDMENT_INVALID %s" % error) from error  # noqa: UP031
    budget = raw.get("budget")
    if not isinstance(budget, dict):
        budget = {}
    measured_cost = budget.get("measured_cost")
    target = bundle.campaign.preflight_trials if preflight else bundle.campaign.n_trials
    evaluated_floor = (tools.MIN_EVALUATED_PREFLIGHT if preflight
                       else tools.science_trial_floor(target))
    per_trial_s = tools._assumed_per_trial_s(measured_cost)

    def walltime_for(indices) -> int:
        """Effective walltime of a new submission of ``indices`` (amendment-aware)."""
        return _parse_walltime(amend.effective_walltime(raw, chain, stage_label, indices)[0])

    def ceiling_for(walltime: int) -> int:
        # The submitter derives the same ceiling from the same walltime.
        return min(tools.derive_max_chunk(target=target, per_trial_s=per_trial_s,
                                          walltime_s=walltime), tools.CHUNK_HARD_MAX)

    walltime_s = walltime_for(stage.indices)
    ceiling = ceiling_for(walltime_s)
    record: dict = {
        "schema": ADVANCE_SCHEMA, "campaign": bundle.campaign.name,
        "stage": stage_label, "utc": _utc_now(), "dry_run": dry_run,
        "submission_mode": "batch" if batch_mode else ("cell" if cell_mode else "grouped"),
        "target": target, "evaluated_floor": evaluated_floor,
        "chunk_ceiling": ceiling, "walltime_s": walltime_s,
        "amendment_head": amendment_head,
        "decision": None, "reason": None, "phase": "decided",
        "chunk": None, "attempt": None, "array": None,
        "in_flight": {}, "cells": {}, "submitter": None,
    }
    log_path = bundle.evid / "advance" / (stage_label + ".decisions.jsonl")
    latest_path = bundle.evid / "advance" / (stage_label + ".latest.json")

    def finish(decision: str, reason: str, code: int) -> int:
        record["decision"], record["reason"] = decision, reason
        _append_jsonl(log_path, record)
        _write_json(latest_path, record)
        # Preserve action conversion order relative to the optional warning text.
        summary = ["cell=%02d %s%s" % (int(index), entry["action"],  # noqa: UP031
                   (f" WARN_WORKER_EXITS={len(entry['worker_exit_warnings']):d}")
                   if entry.get("worker_exit_warnings") else "")
                   for index, entry in sorted(record["cells"].items(),
                                              key=lambda item: int(item[0]))]
        # Preserve raw decision-field conversion and its supported-runtime order.
        print("ADVANCE stage=%s decision=%s reason=%s chunk=%s attempt=%s array=%s%s" % (  # noqa: UP031
            stage_label, decision, reason,
            record["chunk"] if record["chunk"] is not None else "-",
            record["attempt"] if record["attempt"] is not None else "-",
            record["array"] or "-",
            (" " + " ".join(summary)) if summary else ""))
        return code

    # 1. Stage gate: the submitter re-verifies; this spares a doomed
    #    invocation and yields a clean decision record.
    # Preserve tuple-sensitive conversion of the public stage-label slice.
    gate_path = bundle.evid / (stage.gate or ("GO-stage-%s.json" % stage_label[1:]))  # noqa: UP031
    if not gate_path.is_file():
        # Preserve the supplied gate path's name-conversion protocol.
        return finish("STOP", "GATE_MISSING:%s" % gate_path.name, EXIT_STOP)  # noqa: UP031
    if _read_json(gate_path).get("decision") != "GO":
        # Preserve the supplied gate path's name-conversion protocol.
        return finish("STOP", "GATE_NOT_GO:%s" % gate_path.name, EXIT_STOP)  # noqa: UP031
    # Preserve percent conversion of the public stage-label slice in gate lookup.
    if (bundle.evid / ("NO_GO-stage-%s.json" % stage_label[1:])).is_file():  # noqa: UP031
        # Preserve the matching stage-label conversion in the gate conflict refusal.
        return finish("STOP", "GATE_CONFLICT:NO_GO-stage-%s.json" % stage_label[1:], EXIT_STOP)  # noqa: UP031

    if batch_mode and (stage_label != "s1" or raw.get("batch", {}).get("qualification") is True):
        return finish("STOP", "SCIENCE_BATCH_STAGE_REQUIRED", EXIT_STOP)
    # Preserve tuple-sensitive percent conversion in the public stage's marker path.
    if not batch_mode and (bundle.evid / "submissions" / (".%s.batch-mode.json" % stage_label)).exists():  # noqa: UP031
        return finish("STOP", "BATCH_MODE_REQUIRED", EXIT_STOP)
    # Preserve the same public stage-label conversion in the cell-mode marker path.
    if not cell_mode and (bundle.evid / "submissions" / (".%s.cell-mode.json" % stage_label)).exists():  # noqa: UP031
        return finish("STOP", "CELL_MODE_REQUIRED", EXIT_STOP)

    # 2. Outstanding identities: every non-dry-run intent covering a cell
    #    without a receipt for that identity is in flight, lost, or unresolved.
    staging = bundle.evid / "staging-receipt.json"
    if not staging.is_file():
        # Preserve the staging path's percent-string conversion on missing evidence.
        raise ToolError(EXIT_EVIDENCE, "STAGING_RECEIPT_MISSING %s" % staging)  # noqa: UP031
    staged_text = _opt_str(_read_json(staging), "utc")
    if staged_text is None:
        raise ToolError(EXIT_EVIDENCE, "STAGING_UTC_MISSING")
    # Global replacement preserves fromisoformat's exact malformed-input error text.
    staged_utc = dt.datetime.fromisoformat(staged_text.replace("Z", "+00:00"))  # noqa: FURB162
    if staged_utc.tzinfo is None:
        raise ToolError(EXIT_EVIDENCE, "STAGING_UTC_NAIVE")
    since = staged_utc.astimezone().strftime("%Y-%m-%dT%H:%M:%S")
    jobs = journal_jobs(bundle.evid, stage_label)
    if cell_mode:
        # Preserve public campaign/stage conversion order for intent matching.
        prefix = "%s-%s-chunk-" % (bundle.campaign.name, stage_label)  # noqa: UP031
        recorded_intents = {row.get("job_name"): row
                            for row in _journal_rows(bundle.evid / "submissions.jsonl")
                            if row.get("kind") == "intent" and row.get("dry_run") is False}
        for path in sorted((bundle.evid / "submissions").glob(prefix + "*.intent.json")):
            intent = _read_json(path)
            if intent.get("dry_run") is True:
                continue
            name = path.name[:-len(".intent.json")]
            if name not in jobs:
                # Preserve the unresolved journal name's percent-string conversion.
                return finish("STOP", "SUBMISSION_UNRESOLVED:%s:file-only-intent" % name,  # noqa: UP031
                              EXIT_STOP)
            if recorded_intents.get(name) != intent:
                # Preserve the conflicting journal name's percent-string conversion.
                return finish("STOP", "INTENT_CONFLICT:%s" % name, EXIT_STOP)  # noqa: UP031
        for job in jobs.values():
            if job["job_id"] is None:
                # Keep raw job-name/label conversion order in the unresolved refusal.
                return finish("STOP", "SUBMISSION_UNRESOLVED:%s:%s"  # noqa: UP031
                              % (job["job_name"], job["label"] or "no-response"), EXIT_STOP)
    receipt_of = bundle.preflight_receipt if preflight else bundle.receipt
    probes: dict = {}
    in_flight: dict = {}
    lost: dict = {}
    # datetime.UTC is unavailable on the supported Python 3.9 hosts.
    now = dt.datetime.now(dt.timezone.utc)  # noqa: UP017
    for index in stage.indices:
        covering = [job for job in jobs.values() if index in job["indices"]]
        if not covering:
            continue
        selected = covering if cell_mode else [max(covering, key=lambda job: (job["chunk"], job["attempt"]))]
        for top in selected:
            receipted = receipt_of(index, top["chunk"], top["attempt"]).is_file()
            if receipted and not cell_mode:
                continue
            if top["job_id"] is None:
                # Keep raw latest-job name/label conversion order in this refusal.
                return finish("STOP", "SUBMISSION_UNRESOLVED:%s:%s"  # noqa: UP031
                              % (top["job_name"], top["label"] or "no-response"), EXIT_STOP)
            if top["job_name"] not in probes:
                probes[top["job_name"]] = probe_job(user, top["job_name"], since)
            view = probes[top["job_name"]]
            queue_state = view["queue"].get(index, view["queue"].get(None))
            acct_state = view["acct"].get(index, view["acct"].get(None))
            entry = {"job_name": top["job_name"], "job_id": top["job_id"],
                     "chunk": top["chunk"], "attempt": top["attempt"]}
            if queue_state is not None or (
                    acct_state is not None and acct_state not in TERMINAL_ACCOUNTING_STATES):
                in_flight[str(index)] = dict(entry, state=queue_state or acct_state)
            elif acct_state is not None:
                if receipted:
                    continue
                # Preserve job identity integer coercions and accounting-state conversion.
                lost[index] = "RECEIPT_MISSING:%s:chunk-%02d.attempt-%d:%s" % (  # noqa: UP031
                    top["job_name"], top["chunk"], top["attempt"], acct_state)
            else:
                age_s = None
                if top["intent_utc"]:
                    try:
                        age_s = (now - dt.datetime.fromisoformat(
                            # Retain global UTC-marker replacement and malformed-input handling.
                            top["intent_utc"].replace("Z", "+00:00"))).total_seconds()  # noqa: FURB162
                    except ValueError:
                        age_s = None
                if age_s is not None and age_s > SUBMISSION_VISIBILITY_GRACE_S:
                    # Preserve raw job-field conversion order before age formatting.
                    return finish("STOP", "SUBMISSION_INVISIBLE:%s:job=%s:age_s=%d"  # noqa: UP031
                                  % (top["job_name"], top["job_id"], int(age_s)), EXIT_STOP)
                in_flight[str(index)] = dict(entry, state="SUBMITTED_NOT_VISIBLE")
    record["in_flight"] = in_flight
    if in_flight:
        for index, entry in in_flight.items():
            # Preserve raw state conversion and percent integer identity coercions.
            record["cells"][index] = {"action": "WAIT:%s:chunk-%02d.attempt-%d" % (  # noqa: UP031
                entry["state"], entry["chunk"], entry["attempt"])}
        if not cell_mode:
            return finish("WAIT", f"IN_FLIGHT:{','.join(sorted(in_flight))!s}", 0)

    # 3. Classify only idle cells. In cell mode the submitter also reconciles
    #    every older writer under its lock before admitting this study again.
    classified: dict = {}
    for index in stage.indices:
        if str(index) in in_flight:
            continue
        cell = bundle.cell(index)
        if index in lost:
            classified[index] = {"index": index, "state": "stop", "reason": lost[index],
                                 "next_chunk": None, "next_attempt": None,
                                 "predicted_role": None, "predicted_plan": None,
                                 "latest": None, "counts": None}
            continue
        try:
            receipts = [receipt_summary(chunk, attempt, path)
                        for chunk, attempt, path in bundle.receipts_for(index, preflight=preflight)]
        except ToolError as error:
            if not batch_mode:
                raise
            classified[index] = {"index": index, "state": "stop", "reason": error.message,
                                 "next_chunk": None, "next_attempt": None,
                                 "predicted_role": None, "predicted_plan": None,
                                 "latest": None, "counts": None}
            continue
        db_path = bundle.preflight_study_db(cell) if preflight else bundle.study_db(cell)
        study_name = cell.study_name.replace("<campaign-id>",
                                             bundle.campaign.name or "<campaign-id>")
        counts, db_error = study_counts_ro(db_path, study_name)
        validated_path = (bundle.preflight_validated(index) if preflight
                          else bundle.validated(index))
        validated_status = (_opt_str(_read_json(validated_path), "status")
                            if validated_path.is_file() else None)
        cost = measured_cost_entry(measured_cost, cell.cell_id)
        if batch is not None and cost is not None and index != 0 and (counts or {}).get("total", 0) < target:
            cost = dict(cost, overhead_s=cost["overhead_s"] + batch.BATCH_TAIL_RESERVE_S)
        cell_walltime = walltime_for([index])
        classified[index] = classify_cell(
            index=index, receipts=receipts, counts=counts, db_error=db_error,
            validated_status=validated_status, target=target,
            evaluated_floor=evaluated_floor, ceiling=ceiling_for(cell_walltime),
            walltime_s=cell_walltime,
            cost=cost,
            retry_dispositions=bundle.campaign.retry_dispositions,
            resubmit_dispositions=bundle.campaign.resubmit_dispositions,
            max_attempts=bundle.campaign.max_attempts)
    # Identity guard: a cell whose next identity already has an intent that
    # excluded it can never be submitted through the production submitter.
    for index, entry in classified.items():
        if entry["state"] not in ADVANCING_STATES:
            continue
        for job in jobs.values():
            # Legacy grouped identities remain reserved for the whole stage.
            # Only cell-scoped jobs leave the same chunk available to siblings.
            if cell_mode and re.search(r"-cell-[0-9]+$", job["job_name"]):
                continue
            if ((job["chunk"], job["attempt"]) == (entry["next_chunk"], entry["next_attempt"])
                    and index not in job["indices"]):
                # Preserve tuple-sensitive conversion of the existing job name.
                entry.update(state="stop", reason="IDENTITY_TAKEN:%s" % job["job_name"])  # noqa: UP031
                break

    def describe(entry: dict) -> str:
        if entry["state"] in ADVANCING_STATES:
            # Keep raw predicted-plan conversion and integer identity coercions.
            return "%s:chunk-%02d.attempt-%d:%s" % (  # noqa: UP031
                "RETRY" if entry["state"] == "retry" else "SUBMIT",
                entry["next_chunk"], entry["next_attempt"],
                entry["predicted_plan"] or entry["predicted_role"] or "")
        # Preserve raw reason conversion order after the state method call.
        return "%s:%s" % (entry["state"].upper(), entry["reason"])  # noqa: UP031

    for index, entry in classified.items():
        latest = entry.get("latest") or {}
        record["cells"][str(index)] = {
            "action": describe(entry), "state": entry["state"], "reason": entry["reason"],
            "next_chunk": entry["next_chunk"], "next_attempt": entry["next_attempt"],
            "predicted_role": entry["predicted_role"],
            "predicted_plan": entry["predicted_plan"],
            "latest_receipt": latest.get("path"),
            "latest_disposition": latest.get("disposition"),
            "counts": entry["counts"],
            "walltime_s": walltime_for([index]),
            "worker_exit_warnings": latest.get("worker_exit_warnings", []),
        }

    # 4. One submission per tick, retries first. Cell mode never couples the
    #    readiness of different studies, even at the same chunk index.
    choice = choose_identity(classified)
    if batch_mode:
        candidates = [entry for entry in classified.values() if entry["state"] in ADVANCING_STATES]
        if candidates:
            # Finalize/refusal first; trial waves prioritize the most remaining
            # work, yielding 3/3/2 initially and rotating the third GPU later.
            entry = min(candidates, key=lambda e: (
                e["index"] != 0 and e["predicted_role"] != "finalize",
                (e["counts"] or {}).get("total", 0), e["index"]))
            choice = ((entry["next_chunk"], entry["next_attempt"]), [entry["index"]])
    if choice is None:
        if in_flight:
            return finish("WAIT", f"IN_FLIGHT:{','.join(sorted(in_flight))!s}", 0)
        stopped = sorted(index for index, entry in classified.items()
                         if entry["state"] == "stop")
        reason = ("STAGE_COMPLETE" if not stopped
                  else f"STAGE_TERMINAL:stopped={','.join(str(i) for i in stopped)!s}")
        return finish("DONE", reason, 0)
    (chunk, attempt), chosen = choice
    if cell_mode:
        chosen = chosen[:1]
    batch_gpus = 1
    if batch is not None:
        result = subprocess.run(["squeue", "-r", "-h", "-u", user,
                                 "-t", "PENDING,RUNNING,COMPLETING,SUSPENDED,CONFIGURING,RESIZING,REQUEUED",
                                 "-O", batch.GPU_QUEUE_FORMAT], text=True, capture_output=True, timeout=60, check=False)
        if result.returncode:
            return finish("STOP", "GPU_QUERY_FAILED:" + result.stderr.strip(), EXIT_STOP)
        try:
            held = batch.gpu_count(result.stdout)
        except ValueError as error:
            return finish("STOP", str(error), EXIT_STOP)
        entry = classified[chosen[0]]
        attempted = (entry["counts"] or {}).get("total", 0)
        cap = batch.gpu_cap(json.loads((bundle.evid / "campaign.json").read_text()))
        batch_gpus = (batch.batch_size(attempted, held, target, cap) if chosen[0] != 0 and entry["predicted_role"] == "trial"
                      else min(1, max(0, 8 - held)))
        record.update(gpus_held=held, batch_gpus=batch_gpus)
        if batch_gpus == 0:
            return finish("WAIT", "GPU_CAPACITY", 0)
    for index, entry in classified.items():
        if entry["state"] in ADVANCING_STATES and index not in chosen:
            # Preserve action-description conversion order in the emitted record.
            record["cells"][str(index)]["action"] = "%s:%s" % (  # noqa: UP031
                "READY_WAIT" if cell_mode else "LOCKSTEP_WAIT", describe(entry))
    record["chunk"], record["attempt"], record["array"] = chunk, attempt, array_spec(chosen)

    # 5. Exactly one submitter invocation; the decision is durable first.
    script = submitter if submitter is not None else bundle.evid / "bin" / "submit_hpo_cells.sh"
    if not script.is_file():
        # Preserve the missing script path's percent-string conversion.
        return finish("STOP", "SUBMITTER_MISSING:%s" % script, EXIT_STOP)  # noqa: UP031
    argv = ["bash", str(script), str(bundle.evid), stage_label,
            "--chunk", str(chunk), "--attempt", str(attempt), "--array", record["array"]]
    if cell_mode:
        argv.append("--cell-mode")
    if batch_mode:
        argv.extend(["--batch-mode", "--batch-gpus", str(batch_gpus)])
    if dry_run:
        argv.append("--dry-run")
    submitter_record: dict = {"argv": argv, "rc": None, "stdout": None, "stderr": None}
    record["submitter"] = submitter_record
    record["decision"], record["reason"] = "SUBMIT", "DECIDED"
    _append_jsonl(log_path, record)
    try:
        result = subprocess.run(argv, text=True, capture_output=True, timeout=600,
                                check=False)
        rc, stdout, stderr = result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired as error:
        rc = None
        stdout = (error.stdout.decode("utf-8", "replace") if isinstance(error.stdout, bytes)
                  else (error.stdout or ""))
        stderr = (error.stderr.decode("utf-8", "replace") if isinstance(error.stderr, bytes)
                  else (error.stderr or "")) + "\nsubmitter timeout"
    except OSError as error:
        rc, stdout, stderr = None, "", str(error)
    submitter_record.update(rc=rc, stdout=stdout, stderr=stderr)
    record["phase"] = "executed"
    if rc == 0:
        return finish("SUBMIT", "DRY_RUN" if dry_run else "SUBMITTED", 0)
    # Preserve tuple-sensitive percent conversion of the supplied return code.
    return finish("SUBMIT", "SUBMIT_FAILED:rc=%s" % rc, EXIT_SUBMIT_FAILED)  # noqa: UP031


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="advance_campaign.py",
        description="Idempotent chunk-chain driver: decide and (at most once) submit "
                    "the next chunk of one fhpo stage.")
    parser.add_argument("--evid", required=True, type=Path,
                        help="campaign root (remote scratch root or its local mirror)")
    parser.add_argument("--stage", required=True, choices=("s0", "s1", "s2", "s3"))
    parser.add_argument("--dry-run", action="store_true",
                        help="pass --dry-run to the submitter (prints the exact sbatch "
                             "argv, journals a uuid-suffixed dry-run intent, never calls sbatch)")
    parser.add_argument("--cell-mode", action="store_true",
                        help="advance one ready cell independently; retain legacy grouped defaults")
    parser.add_argument("--batch-mode", action="store_true",
                        help="opt-in one-node waves, up to three GPUs per study and eight per user")
    parser.add_argument("--submitter", type=Path, default=None,
                        help="override <evid>/bin/submit_hpo_cells.sh")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(None if argv is None else list(argv))
    try:
        return cmd_advance(args.evid, args.stage, dry_run=args.dry_run,
                           submitter=args.submitter, cell_mode=args.cell_mode, batch_mode=args.batch_mode)
    except ToolError as error:
        # Preserve tuple-sensitive conversion of the original ToolError message.
        print("fhpo: %s" % error.message, file=sys.stderr)  # noqa: UP031
        return error.code
    except (OSError, UnicodeError) as error:
        # Preserve the caught exception's percent-string protocol and refusal text.
        print("fhpo: EVIDENCE_UNREADABLE %s" % error, file=sys.stderr)  # noqa: UP031
        return EXIT_EVIDENCE


if __name__ == "__main__":
    raise SystemExit(main())
