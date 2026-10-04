#!/usr/bin/env python3
"""Audited amendments of an already staged fhpo campaign root.

A staged root cannot be re-staged once it has trials, so post-staging operator
decisions are appended to ``ROOT/amendments/`` as immutable, numbered files
(``0001-bin.json``, ``0002-walltime.json``, ...). Each file records the sha256
of campaign.json, of staging-receipt.json and of the previous amendment file,
so editing, removing or reordering an earlier amendment breaks the chain and
every reader (submitter, driver, this tool) fails closed.

walltime  sets one stage's per-job walltime for NEW submissions only
          (above the staged time, <= 48:00:00; lowering an earlier amendment
          is allowed). Submitted jobs keep the limit recorded in their intent,
          capped by their actual Slurm limit; the cell planner reads those,
          never an amendment.
          Declared ``scope.expected_refusals`` cells keep the campaign time so
          their documented refusal is not converted into trial work.
bin       installs an updated launcher into ROOT/bin (every file atomically
          replaced, never edited in place), keeps the previous files in
          ROOT/bin.prev-N/ and records both hash maps. checkout/, sif/, data/,
          optuna/ and receipts/ are never touched.

Host-side, stdlib-only, Python 3.9. Exit codes: 0 amended, 2 usage,
65 refused (no amendment written).
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "fhpo-amendment-v1"
MAX_WALLTIME_S = 48 * 3600
# Files a RUNNING allocation opens by path after it started (post-pass worker
# and receipt oracle). Changing them under a live job would mix versions.
LATE_LOADED = ("hpo_batch.py", "hpo_batch_worker.py", "hpo_batch_worker.sh")
TOOL = "amend_campaign.py"
FILE_NAME = re.compile(r"([0-9]{4})-(walltime|bin)\.json")
BIN_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:py|sh)")


class AmendmentError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AmendmentError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def walltime_seconds(text):
    match = re.fullmatch(r"([0-9]+):([0-5][0-9]):([0-5][0-9])", text) if isinstance(text, str) else None
    # Keep the one-element tuple and repr protocol for invalid public input.
    require(match is not None, "WALLTIME_INVALID=%r" % (text,))  # noqa: UP031
    hours, minutes, seconds = (int(group) for group in match.groups())
    total = hours * 3600 + minutes * 60 + seconds
    # Retain the same repr conversion even on this eagerly evaluated refusal.
    require(total > 0, "WALLTIME_INVALID=%r" % (text,))  # noqa: UP031
    return total


def stage_row(campaign, stage):
    rows = [row for row in campaign["stages"] if row.get("label") == stage]
    # Preserve tuple-sensitive percent conversion of the public stage argument.
    require(len(rows) == 1, "UNKNOWN_STAGE=%s" % stage)  # noqa: UP031
    return rows[0]


def base_walltime(campaign, stage):
    """The staged campaign's own time: stage time, else the Slurm default."""
    return stage_row(campaign, stage).get("time", campaign["slurm"]["time"])


def amendable_cells(campaign, stage):
    """Stage array minus declared expected refusals (their refusal is science)."""
    indices = []
    for part in stage_row(campaign, stage)["array"].split(","):
        ends = [int(value) for value in part.split("-")]
        indices.extend(range(ends[0], ends[-1] + 1))
    scope = campaign.get("scope") if isinstance(campaign.get("scope"), dict) else {}
    refusals = scope.get("expected_refusals") if isinstance(scope.get("expected_refusals"), dict) else {}
    return [index for index in indices if str(index) not in refusals]


def bin_files(directory):
    """Top-level launcher files; caches and dot-prefixed temporaries are ignored."""
    return {path.name: sha256(path) for path in sorted(Path(directory).iterdir())
            if not path.name.startswith(".") and path.is_file()}


def load_chain(root):
    """Validate the whole chain; return (rows, head). No directory: ([], None)."""
    root = Path(root)
    directory = root / "amendments"
    if not directory.exists() and not directory.is_symlink():
        return [], None
    require(directory.is_dir() and not directory.is_symlink(), "AMENDMENT_DIRECTORY_INVALID")
    campaign_bytes = (root / "campaign.json").read_bytes()
    campaign = json.loads(campaign_bytes)
    campaign_sha = hashlib.sha256(campaign_bytes).hexdigest()
    staging_sha = sha256(root / "staging-receipt.json")
    accepted = json.loads((root / "staging-receipt.json").read_text())["bin"]
    times = {}
    rows = []
    previous = None
    names = sorted(path.name for path in directory.iterdir() if not path.name.startswith("."))
    for position, name in enumerate(names, 1):
        match = FILE_NAME.fullmatch(name)
        require(match is not None and int(match.group(1)) == position, "AMENDMENT_CHAIN_BROKEN:" + name)
        path = directory / name
        require(path.is_file() and not path.is_symlink(), "AMENDMENT_CHAIN_BROKEN:" + name)
        data = path.read_bytes()
        try:
            row = json.loads(data)
        except ValueError as error:
            # Preserve exception conversion and evaluation order on Python 3.9/3.11.
            raise AmendmentError("AMENDMENT_INVALID:%s:%s" % (name, error))  # noqa: UP031
        require(isinstance(row, dict) and row.get("schema") == SCHEMA and row.get("sequence") == position
                and row.get("kind") == match.group(2) and row.get("campaign") == campaign.get("campaign"),
                "AMENDMENT_INVALID:" + name)
        require(row.get("previous_sha256") == previous, "AMENDMENT_CHAIN_BROKEN:" + name)
        require(row.get("campaign_sha256") == campaign_sha, "AMENDMENT_CAMPAIGN_CHANGED:" + name)
        require(row.get("staging_sha256") == staging_sha, "AMENDMENT_STAGING_CHANGED:" + name)
        require(isinstance(row.get("reason"), str) and bool(row["reason"].strip())
                and isinstance(row.get("utc"), str), "AMENDMENT_INVALID:" + name)
        try:
            if row["kind"] == "walltime":
                stage = row.get("stage")
                prior = times.get(stage) or base_walltime(campaign, stage)
                require(row.get("previous_time") == prior, "PREVIOUS_TIME")
                check_walltime(base_walltime(campaign, stage), prior, row.get("time"))
                cells = row.get("cells")
                require(isinstance(cells, list) and bool(cells) and cells == sorted(set(cells))
                        and set(cells) <= set(amendable_cells(campaign, stage)), "CELLS")
                times[stage] = row["time"]
            else:
                new = row.get("bin")
                require(row.get("previous_bin") == accepted, "PREVIOUS_BIN")
                require(isinstance(new, dict) and set(new) >= set(accepted) and TOOL in new
                        and all(isinstance(key, str) and BIN_NAME.fullmatch(key) and isinstance(value, str)
                                and re.fullmatch("[0-9a-f]{64}", value) for key, value in new.items()), "BIN")
                require(isinstance(row.get("commit"), str) and re.fullmatch("[0-9a-f]{40}", row["commit"]), "COMMIT")
                bins = sum(1 for earlier in rows if earlier["kind"] == "bin")
                require(row.get("previous_dir") == f"bin.prev-{bins + 1:d}", "PREVIOUS_DIR")
                accepted = new
        except (AmendmentError, KeyError, TypeError, ValueError) as error:
            # Preserve exception conversion and evaluation order on Python 3.9/3.11.
            raise AmendmentError("AMENDMENT_INVALID:%s:%s" % (name, error))  # noqa: UP031
        previous = hashlib.sha256(data).hexdigest()
        rows.append(row)
    return rows, ({"sequence": len(rows), "sha256": previous} if rows else None)


def check_walltime(base, previous, time):
    """Above the staged time, a real change, and within the cap.

    Lowering is allowed (an association MaxWall can be below an earlier
    amendment); going to or below the staged time is not, which keeps the
    planner's no-intent fallback from exceeding any job's real limit.
    """
    seconds = walltime_seconds(time)
    # Retain conversion order for public string subclasses in the refusal message.
    require(seconds > walltime_seconds(base), "WALLTIME_NOT_ABOVE_STAGED=%s<=%s" % (time, base))  # noqa: UP031
    # Preserve tuple-sensitive percent conversion of the supplied walltime.
    require(seconds != walltime_seconds(previous), "WALLTIME_UNCHANGED=%s" % time)  # noqa: UP031
    # Preserve the same public walltime conversion in the cap refusal.
    require(seconds <= MAX_WALLTIME_S, "WALLTIME_ABOVE_CAP=%s>48:00:00" % time)  # noqa: UP031


def effective_walltime(campaign, chain, stage, indices):
    """(time, amendment sequence or None) for a submission of ``indices``."""
    latest = next((row for row in reversed(chain)
                   if row["kind"] == "walltime" and row["stage"] == stage), None)
    if latest is None or not set(indices) <= set(latest["cells"]):
        return base_walltime(campaign, stage), None
    return latest["time"], latest["sequence"]


def accepted_bin(chain, staging):
    """The bin hash map in force: the latest bin amendment, else staging."""
    latest = next((row for row in reversed(chain) if row["kind"] == "bin"), None)
    return staging["bin"] if latest is None else latest["bin"]


def verify_bin(root, accepted):
    actual = bin_files(Path(root) / "bin")
    drift = sorted(name for name in set(actual) | set(accepted) if actual.get(name) != accepted.get(name))
    require(not drift, "BIN_HASH_MISMATCH:" + ",".join(drift))


def campaign_jobs(user, name):
    """This campaign's queued (pending/running/completing) job names; fails closed."""
    try:
        result = subprocess.run(["squeue", "-h", "-u", user, "-o", "%j"],
                                capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        # Keep percent conversion of the original scheduler exception.
        raise AmendmentError("SCHEDULER_QUERY_FAILED:%s" % error)  # noqa: UP031
    require(result.returncode == 0, "SCHEDULER_QUERY_FAILED:" + result.stderr.strip())
    return sorted(line.strip() for line in result.stdout.splitlines() if line.strip().startswith(name + "-"))


def fsync_directory(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def copy_file(source, target, expected):
    """Write a new inode beside target, verify it, then atomically replace."""
    # Preserve path/name conversion order before the UUID temporary-name suffix.
    temporary = target.with_name(".%s.tmp-%s" % (target.name, uuid.uuid4().hex))  # noqa: UP031
    try:
        with Path(source).open("rb") as stream, temporary.open("xb") as output:
            shutil.copyfileobj(stream, output, 1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        shutil.copymode(str(source), str(temporary))
        require(sha256(temporary) == expected, "COPY_HASH_MISMATCH:" + target.name)
        os.replace(str(temporary), str(target))
    finally:
        if temporary.exists():
            temporary.unlink()


def publish(root, chain, head, kind, body):
    campaign = json.loads((root / "campaign.json").read_text())
    directory = root / "amendments"
    directory.mkdir(mode=0o700, exist_ok=True)
    sequence = len(chain) + 1
    row = dict(body, schema=SCHEMA, sequence=sequence, kind=kind, campaign=campaign["campaign"],
               # datetime.UTC is unavailable on the supported Python 3.9 hosts.
               utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017
               campaign_sha256=sha256(root / "campaign.json"),
               staging_sha256=sha256(root / "staging-receipt.json"),
               previous_sha256=head["sha256"] if head else None)
    # Keep percent integer coercion and kind conversion in amendment filenames.
    target = directory / ("%04d-%s.json" % (sequence, kind))  # noqa: UP031
    # Preserve path/name conversion order before the UUID temporary-name suffix.
    temporary = directory / (".%s.tmp-%s" % (target.name, uuid.uuid4().hex))  # noqa: UP031
    try:
        with temporary.open("x") as stream:
            json.dump(row, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(0o444)
        try:
            os.link(str(temporary), str(target))  # exclusive: never replaces
        except FileExistsError:
            raise AmendmentError("AMENDMENT_EXISTS:" + target.name)
    finally:
        if temporary.exists():
            temporary.unlink()
    fsync_directory(directory)
    load_chain(root)
    return target


def amend_walltime(root, args):
    campaign = json.loads((root / "campaign.json").read_text())
    staging = json.loads((root / "staging-receipt.json").read_text())
    chain, head = load_chain(root)
    accepted = accepted_bin(chain, staging)
    # An old submitter ignores amendments; require the tool in the verified bin.
    require(TOOL in accepted, "BIN_AMENDMENT_REQUIRED: install the amendment-aware launcher first")
    verify_bin(root, accepted)
    previous = next((row["time"] for row in reversed(chain)
                     if row["kind"] == "walltime" and row["stage"] == args.stage),
                    None) or base_walltime(campaign, args.stage)
    check_walltime(base_walltime(campaign, args.stage), previous, args.time)
    cells = amendable_cells(campaign, args.stage)
    require(bool(cells), "NO_AMENDABLE_CELLS")
    return publish(root, chain, head, "walltime", {
        "stage": args.stage, "previous_time": previous, "time": args.time, "cells": cells,
        "reason": args.reason, "applies_to": "new submissions only"})


def amend_bin(root, args):
    campaign = json.loads((root / "campaign.json").read_text())
    staging = json.loads((root / "staging-receipt.json").read_text())
    source = args.source.resolve()
    require(source.is_dir(), "SOURCE_NOT_A_DIRECTORY")
    require(re.fullmatch("[0-9a-f]{40}", args.commit) is not None, "COMMIT_INVALID")
    files = sorted(path for path in source.iterdir() if path.suffix in (".py", ".sh")
                   and path.is_file() and not path.is_symlink() and BIN_NAME.fullmatch(path.name))
    new = {path.name: sha256(path) for path in files}
    require(TOOL in new, "SOURCE_WITHOUT_" + TOOL)
    chain, head = load_chain(root)
    accepted = accepted_bin(chain, staging)
    require(set(new) >= set(accepted), "BIN_FILE_REMOVED:" + ",".join(sorted(set(accepted) - set(new))))
    changed = sorted(name for name in new if new[name] != accepted.get(name))
    require(bool(changed), "BIN_UNCHANGED")
    late = sorted(set(changed) & set(LATE_LOADED))
    if late:
        active = campaign_jobs(campaign["remote"].get("user") or os.environ["USER"], campaign["campaign"])
        # Preserve the refusal's percent-conversion order across supported Pythons.
        require(not active, "CAMPAIGN_JOBS_ACTIVE: %s changes %s; wait for %s"  # noqa: UP031
                % (TOOL, ",".join(late), ",".join(active)))
    bins = root / "bin"
    previous = root / (f"bin.prev-{sum(1 for row in chain if row['kind'] == 'bin') + 1:d}")
    if previous.exists():
        # Resume after an interrupted install: the kept copy must be exact and
        # every live file must be either its accepted or its new version.
        require(bin_files(previous) == accepted, "BIN_PREVIOUS_MISMATCH:" + previous.name)
        actual = bin_files(bins)
        require(set(actual) <= set(new) and all(actual[name] in (accepted.get(name), new[name]) for name in actual),
                "BIN_HASH_MISMATCH:resume")
    else:
        verify_bin(root, accepted)
        previous.mkdir(mode=0o700)
        for name, expected in sorted(accepted.items()):
            copy_file(bins / name, previous / name, expected)
        fsync_directory(previous)
    for path in files:
        copy_file(path, bins / path.name, new[path.name])
    fsync_directory(bins)
    verify_bin(root, new)
    return publish(root, chain, head, "bin", {
        "commit": args.commit, "source_dir": str(source), "previous_dir": previous.name,
        "previous_bin": accepted, "bin": new, "changed": changed, "reason": args.reason})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    walltime = commands.add_parser("walltime", help="raise a stage walltime for new submissions")
    walltime.add_argument("--stage", required=True, choices=("s0", "s1"))
    walltime.add_argument("--time", required=True,
                          help="HH:MM:SS, above the staged time, different from the current value, <= 48:00:00")
    bins = commands.add_parser("bin", help="install updated launcher files into ROOT/bin")
    bins.add_argument("--from", dest="source", required=True, type=Path, help="uploaded launcher directory")
    bins.add_argument("--commit", required=True, help="40-hex commit the uploaded launcher was taken from")
    for command in (walltime, bins):
        command.add_argument("--root", required=True, type=Path)
        command.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    if not args.reason.strip():
        parser.error("--reason must not be empty")
    root = args.root.resolve()
    try:
        require((root / "campaign.json").is_file() and (root / "staging-receipt.json").is_file(),
                "STAGED_ROOT_REQUIRED")
        # Serialize with submissions: the submitter holds this lock around
        # its scheduler interaction and re-reads the chain inside it.
        with (root / ".submit.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise AmendmentError("SUBMISSION_IN_PROGRESS")
            target = (amend_walltime if args.command == "walltime" else amend_bin)(root, args)
    except (AmendmentError, OSError, ValueError, KeyError, TypeError) as error:
        # Keep the caught exception's percent-string protocol and refusal text.
        print("fhpo: AMENDMENT_REFUSED %s" % error, file=sys.stderr)  # noqa: UP031
        return 65
    print("AMENDMENT=" + str(target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
