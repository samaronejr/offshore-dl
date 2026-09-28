#!/usr/bin/env bash
# Login-node submission only; trial accounting belongs to the cell runner.
# Usage: submit_hpo_cells.sh <ROOT> <s0|s1> [--array SPEC] [--chunk N] [--attempt {1,2}] [--cell-mode] [--dry-run]
# --attempt 2 retries the same chunk; --chunk N advances a chunk_exhausted cell.
# Exit codes: 64 usage, 76 INFRA_DEFECT, 79 QOS_SUBMIT_LIMIT,
#             80 UNKNOWN_SBATCH_RESPONSE, 81 GATE_MISSING, 82 ATTEMPT_LIMIT.
set -euo pipefail
umask 077
exec python3 -B - "$@" <<'PY'
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid

CODES = {"INFRA_DEFECT": 76, "QOS_SUBMIT_LIMIT": 79,
         "UNKNOWN_SBATCH_RESPONSE": 80, "GATE_MISSING": 81, "ATTEMPT_LIMIT": 82}

# Chunk-ceiling derivation (D9), shared with the cell planner and the oracle.
MARGIN_S = 1020  # 900 s USR1 grace + 120 s slack
CHUNK_HARD_MAX = 64  # runaway-resubmission bound
ZERO_PROGRESS_SLACK = 8
# Documented assumption, NOT measured: volve trial mean 54030.517 s from the
# three completed trials of fhpo-20260916T193836Z (task-r8-budget.md).
ASSUMED_TRIAL_S = 54031.0


def assumed_per_trial_s(measured_cost):
    """Largest usable per-trial cost across the measured-cost model, else the
    documented volve assumption. Lenient by design: the ceiling derivation
    tolerates a partial cost model."""
    values = []
    if isinstance(measured_cost, dict):
        cells = measured_cost.get("cells")
        entries = cells.values() if isinstance(cells, dict) else []
        for entry in entries:
            if isinstance(entry, dict):
                value = entry.get("per_trial_s")
                if (isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value) and value > 0):
                    values.append(float(value))
        flat = measured_cost.get("per_trial_s")
        if (isinstance(flat, (int, float)) and not isinstance(flat, bool)
                and math.isfinite(flat) and flat > 0):
            values.append(float(flat))
    return max(values) if values else ASSUMED_TRIAL_S


def derive_max_chunk(*, target, per_trial_s, walltime_s):
    """Derived chunk ceiling (D9): the largest legal chunk index.

    A chunk always adds at least one attempted trial once it starts (a
    walltime kill leaves a stale RUNNING row that still counts), so the
    worst case is one attempted trial per chunk: `target` chunks. The
    healthy-path estimate ceil(target * per_trial_s / usable) is larger only
    when a single trial cannot fit one chunk, in which case it correctly
    prices the one-trial-per-chunk crawl. One extra chunk index covers the
    finalize invocation and ZERO_PROGRESS_SLACK covers chunks consumed
    without progress. The result is bounded by CHUNK_HARD_MAX.
    """
    usable_s = walltime_s - MARGIN_S
    require(usable_s > 0, "stage walltime below margin: %d" % walltime_s)
    healthy = math.ceil(target * per_trial_s / usable_s)
    return max(healthy, target) + 1 + ZERO_PROGRESS_SLACK


def fail(label, detail):
    print("fhpo: " + label + " " + str(detail), file=sys.stderr)
    raise SystemExit(CODES[label])


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(64, message + "\n")


def load(path, label="INFRA_DEFECT"):
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        fail(label, str(path) + ": " + str(error))
    if not isinstance(value, dict):
        fail(label, str(path) + " must contain an object")
    return value


def require(condition, detail, label="INFRA_DEFECT"):
    if not condition:
        fail(label, detail)


def sha(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def query(argv):
    result = subprocess.run(argv, text=True, capture_output=True, timeout=60)
    require(result.returncode == 0, shlex.join(argv) + ": " + result.stderr)
    return result.stdout


def expand_array(spec):
    require(isinstance(spec, str) and re.fullmatch(
        r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", spec),
        "invalid array: " + repr(spec))
    indices = []
    for part in spec.split(","):
        ends = [int(value) for value in part.split("-")]
        low, high = ends[0], ends[-1]
        require(low <= high, "reversed array range: " + part)
        require(len(indices) + high - low + 1 <= 30, "array exceeds MaxSubmitPU")
        indices.extend(range(low, high + 1))
    require(len(indices) == len(set(indices)), "duplicate array indices")
    return indices


def identities(text):
    ids = set()
    for line in text.splitlines():
        value = line.strip().rstrip("|")
        # JobID (not JobIDRaw) keeps array task ids linked to their parent.
        match = re.fullmatch(r"([1-9][0-9]*)(?:_(?:[0-9]+|\[[0-9,:%-]+\]))?", value)
        if not match:
            raise ValueError("unrecognized scheduler identity: " + value)
        ids.add(match.group(1))
    return ids


def sync_directory(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main():
    parser = Parser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("s0", "s1"))
    parser.add_argument("--array", help="submission-only subset of the stage array (e.g. 0,4 or 0-4)")
    parser.add_argument("--chunk", type=int, default=1)
    parser.add_argument("--attempt", type=int, default=1, metavar="{1,2}",
                        help="chunk attempt (default: 1); use 2 for an authorized retry")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cell-mode", action="store_true",
                        help="independent study writer; requires a single-cell --array")
    parser.add_argument("--batch-mode", action="store_true")
    parser.add_argument("--batch-gpus", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--qualify", action="store_true")
    args = parser.parse_args()
    if args.batch_mode:
        args.cell_mode = True
    if args.qualify and not args.batch_mode:
        parser.error("--qualify requires --batch-mode")
    if args.chunk < 1:
        parser.error("chunk must be >= 1")
    if args.attempt < 1:
        parser.error("attempt must be in 1..2")
    require(args.attempt <= 2, "at most two attempts per chunk", "ATTEMPT_LIMIT")
    root = args.root.resolve()
    require(root.is_dir() and not any(c in str(root) for c in ",\n\r"), "invalid ROOT")
    campaign = load(root / "campaign.json")
    require(campaign.get("schema") == "fhpo-campaign-v1", "campaign schema")
    name = campaign.get("campaign")
    require(isinstance(name, str) and re.fullmatch(r"fhpo-[A-Za-z0-9-]+", name), "bound campaign id required")
    require(Path(campaign["remote"]["root"]).resolve() == root, "campaign remote.root mismatch")
    slurm = campaign["slurm"]
    expected = {"account": "hubdigital_coppe", "partition": "lncc-h100_shared",
                "qos": "normal_h100", "cpus_per_task": 8, "gres": "gpu:1",
                "mem": "40G", "time": "20:00:00", "exclude": "sdumont2nd2038",
                "signal": "B:USR1@900", "max_submit_pu": 30, "gpu_cap_pu": 8}
    for key, value in expected.items():
        require(type(slurm.get(key)) is type(value) and slurm[key] == value,
                "Slurm contract mismatch: " + key)
    stages = campaign["stages"]
    require(isinstance(stages, list) and len(stages) == 2, "two stages required")
    by_stage = {row["label"]: row for row in stages}
    require(set(by_stage) == {"s0", "s1"}, "stage labels")
    # Volve-only scope (campaign.json scope block): s0 pre-flights the three
    # completable cells, s1 runs science on cells 0-3; cell 0 stays in the
    # array so its NO_TRIAL_FITS refusal is a documented receipt. Cells 4-7
    # are excluded (D8) and must never appear in a stage array.
    for label, array in {"s0": "1-3", "s1": "0-3"}.items():
        row = by_stage[label]
        require(row["array"] == array, "array mismatch: " + label)
        require(type(row["limit"]) is int and row["limit"] in (6, 8),
                "stage limit: " + label)
        require(row["gate"] == "GO-stage-" + label[1:] + ".json", "stage gate: " + label)
        walltime = row.get("time", slurm["time"])
        require(isinstance(walltime, str) and
                re.fullmatch(r"[0-9]+:[0-5][0-9]:[0-5][0-9]", walltime),
                "stage time format: " + label)
        hours, minutes, seconds = map(int, walltime.split(":"))
        require(0 < hours * 3600 + minutes * 60 + seconds <= 86400,
                "stage time must be positive and <= 24:00:00: " + label)
    stage = by_stage[args.stage]
    array = stage["array"] if args.array is None else args.array
    indices = expand_array(array)
    require(set(indices) <= set(expand_array(stage["array"])),
            "array must be a subset of stage " + args.stage)
    tasks = len(indices)
    if args.cell_mode:
        if args.array is None or tasks != 1:
            parser.error("cell mode requires a single-cell --array")
        array = str(indices[0])
    limit = stage["limit"] if args.array is None else min(tasks, stage["limit"])
    science = campaign["science"]
    expected_target = campaign.get("batch", {}).get("n_trials_target") if args.batch_mode else 30
    require(type(expected_target) is int and expected_target > 0, "BATCH_TARGET_REQUIRED")
    for key, value in {"n_trials": expected_target, "seed": 42, "trial_folds": 3,
                       "claim_grade": True, "promotion_allowed": False,
                       "screening_only": False}.items():
        require(type(science.get(key)) is type(value) and science[key] == value, "science: " + key)
    # preflight.n_trials is the single source of truth for the pre-flight
    # target (D7); the argv contract's 2+1+0 row split pins it to 3.
    preflight_block = campaign.get("preflight")
    preflight_trials = preflight_block.get("n_trials") if isinstance(
        preflight_block, dict) else None
    require(type(preflight_trials) is int and preflight_trials == 3,
            "preflight.n_trials: " + repr(preflight_trials))
    # Effective walltime: the latest audited amendment covering this selection
    # (amend_campaign.py), else the staged stage time. Without an amendments
    # directory nothing is imported and legacy roots are unchanged.
    walltime = stage.get("time", slurm["time"])
    amend, chain, amendment_head, walltime_amendment = None, [], None, None
    if (root / "amendments").exists():
        sys.path.insert(0, str(root / "bin"))
        import amend_campaign as amend
        chain, amendment_head = amend.load_chain(root)
        walltime, walltime_amendment = amend.effective_walltime(campaign, chain, args.stage, indices)
    # D9: the chunk ceiling is derived per stage from the campaign's trial
    # target and per-trial cost (measured when present, else the documented
    # assumption), never a bare constant.
    hours, minutes, seconds = map(int, walltime.split(":"))
    walltime_s = hours * 3600 + minutes * 60 + seconds
    target = preflight_trials if args.stage == "s0" else science["n_trials"]
    max_chunk = derive_max_chunk(
        target=target,
        per_trial_s=assumed_per_trial_s(campaign["budget"].get("measured_cost")),
        walltime_s=walltime_s)
    require(max_chunk <= CHUNK_HARD_MAX,
            "derived chunk ceiling %d exceeds hard max %d"
            % (max_chunk, CHUNK_HARD_MAX))
    if args.chunk > max_chunk:
        parser.error("chunk must be in 1..%d for stage %s"
                     % (max_chunk, args.stage))
    require(campaign["budget"]["gate_hours"] == 170, "budget gate")
    require(type(campaign["retry"]["max_attempts"]) is int and
            campaign["retry"]["max_attempts"] == 2, "retry max_attempts")

    receipt = load(root / "staging-receipt.json")
    require(receipt.get("schema") == "fhpo-staging-v1", "staging schema")
    require(Path(receipt["root"]).resolve() == root, "staging root mismatch")
    require(receipt.get("optuna_dir_writable") is True, "staging Optuna write gate")
    for key in ("commit", "tree", "bundle_sha256"):
        require(receipt.get(key) == campaign["compute_source"][key], "staging source: " + key)
    require(receipt.get("sif_sha256") == campaign["sif"]["sha256"] ==
            "c6b936c6a3ec5b826f10118e370e85b353777ebf8c1fc0fe91824b931c14786b",
            "staging SIF mismatch")
    require(receipt.get("data_hashes") == {row["path"]: row["sha256"] for row in campaign["data"]["files"]},
            "staging data identity mismatch")
    # Launcher hashes: the latest bin amendment, else the staging receipt;
    # either way they are checked against the actual files below.
    accepted_bin = receipt["bin"] if amend is None else amend.accepted_bin(chain, receipt)
    if amend is not None:
        require(sha(root / "bin" / "amend_campaign.py") == accepted_bin.get("amend_campaign.py"),
                "staging batch dependency mismatch: amend_campaign.py")
    manifest_sha = sha(root / "manifest.json")
    require(manifest_sha == receipt.get("manifest_sha256") == campaign["manifest"]["sha256"],
            "staging manifest mismatch")
    batch = root / "bin" / "slurm_hpo_cell.sh"
    batch_trial = False
    batch_gpus = 1
    if args.batch_mode:
        sys.path.insert(0, str(root / "bin"))
        from hpo_batch import GPU_QUEUE_FORMAT, gpu_cap, gpu_count, manifest_path, validate_receipt
        contract = campaign.get("batch", {})
        require(args.stage == "s1" and contract.get("schema") == "fhpo-batch-v1"
                and contract.get("fresh_studies") is True, "NEW_BATCH_CAMPAIGN_REQUIRED")
        require(args.qualify == (contract.get("qualification") is True), "QUALIFICATION_FLAG_REQUIRED")
        require(args.batch_gpus <= gpu_cap(campaign), "BATCH_GPU_CAP")
        require(not args.qualify or (root.name.startswith("fhpo-qualify-") and args.chunk == 1
                and args.attempt == 1 and indices[0] in (1, 2, 3)), "QUALIFICATION_ROOT_REQUIRED")
        for filename in ("slurm_hpo_cell.sh", "slurm_hpo_batch.sh", "hpo_batch.py",
                         "hpo_batch_worker.sh", "hpo_batch_worker.py", "fhpo_tools.py"):
            require(sha(root / "bin" / filename) == accepted_bin.get(filename),
                    "staging batch dependency mismatch: " + filename)
        cell = load(root / "manifest.json")["cells"][indices[0]]
        db = Path(cell["expected_study_db_path"].replace("${ROOT}", str(root)).replace("<campaign-id>", name))
        attempted = 0
        if db.exists():
            import sqlite3
            from contextlib import closing
            with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=60)) as connection:
                require(connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "STUDY_INTEGRITY")
                attempted = connection.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
            require(manifest_path(db).exists(), "NEW_BATCH_STUDY_REQUIRED")
        batch_trial = indices[0] != 0 and attempted < expected_target
        batch_gpus = min(args.batch_gpus, expected_target - attempted) if batch_trial else 1
        if batch_trial:
            batch = root / "bin/slurm_hpo_batch.sh"
    require(sha(batch) == accepted_bin.get(batch.name), "staging batch hash mismatch")
    staged_utc = dt.datetime.fromisoformat(receipt["utc"].replace("Z", "+00:00"))
    require(staged_utc.tzinfo is not None, "staging UTC must include timezone")
    gate_path = root / stage["gate"]
    gate = load(gate_path, "GATE_MISSING")
    require(gate.get("decision") == "GO", str(gate_path), "GATE_MISSING")
    require("campaign" not in gate or gate["campaign"] == name, "GO campaign identity", "GATE_MISSING")
    require("stage" not in gate or (type(gate["stage"]) in (int, str) and
            gate["stage"] in (args.stage, int(args.stage[1:]))), "GO stage identity", "GATE_MISSING")
    require(not (root / ("NO_GO-stage-" + args.stage[1:] + ".json")).exists(),
            "conflicting NO_GO gate", "GATE_MISSING")
    if any(row["limit"] == 8 for row in stages):
        inventory = load(root / "inventory.json")
        require(type(inventory.get("gpus_in_use_by_user")) is int and
                inventory["gpus_in_use_by_user"] == 0, "limit 8 requires recorded zero GPU usage")
        require(inventory["qos"]["normal_h100"]["MaxSubmitPU"] == slurm["max_submit_pu"],
                "inventory submit cap mismatch")
    require(not any(key.startswith("SBATCH_") for key in os.environ), "ambient SBATCH environment")
    user = os.environ.get("USER")
    require(bool(user) and user == campaign["remote"]["user"], "submission user mismatch")
    for directory in ("submissions", "logs"):
        require((root / directory).is_dir(), "missing directory: " + directory)

    # No filesystem writes or scheduler queries precede validation above.
    with (root / ".submit.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fail("INFRA_DEFECT", "submission locked")
        # amend_campaign.py takes this lock too; refuse if the chain moved
        # between validation and here.
        require((amend is not None) == (root / "amendments").exists() and
                (None if amend is None else amend.load_chain(root)[1]) == amendment_head,
                "AMENDMENT_CHANGED_DURING_SUBMISSION")
        batch_latch = root / "submissions" / (".%s.batch-mode.json" % args.stage)
        require(args.batch_mode or not batch_latch.exists(), "BATCH_MODE_REQUIRED", "UNKNOWN_SBATCH_RESPONSE")
        # Keep attempt 1's legacy identity so pre-fix intents/jobs still block replay.
        # Attempt 2 has its own immutable intent and scheduler reconciliation scope.
        job = "%s-%s-chunk-%02d" % (name, args.stage, args.chunk)
        if args.attempt == 2:
            job += "-attempt-2"
        legacy_job = job
        if args.cell_mode:
            job += "-cell-%02d" % indices[0]
        journal = root / "submissions"
        mode_path = journal / (".%s.cell-mode.json" % args.stage)
        # A durable opt-in is one-way: an old grouped controller must not
        # introduce writers into a stage whose cells now advance separately.
        require(args.cell_mode or not mode_path.exists(),
                "CELL_MODE_REQUIRED stage=" + args.stage, "UNKNOWN_SBATCH_RESPONSE")
        require(not (journal / (job + ".intent.json")).exists(),
                "existing live intent: " + job, "UNKNOWN_SBATCH_RESPONSE")
        since = staged_utc.astimezone().strftime("%Y-%m-%dT%H:%M:%S")
        queue_argv = ["squeue", "-h", "-u", user, "--name=" + job, "-o", "%i"]
        acct_argv = ["sacct", "-X", "-n", "-P", "-u", user, "--name=" + job,
                     "-S", since, "-o", "JobID"]
        require(not identities(query(queue_argv)) and not identities(query(acct_argv)),
                "job already observed: " + job, "UNKNOWN_SBATCH_RESPONSE")
        if args.cell_mode:
            require(not (journal / (legacy_job + ".intent.json")).exists(),
                    "legacy identity already used: " + legacy_job, "UNKNOWN_SBATCH_RESPONSE")
            # Inventory both durable surfaces. A crash between intent-file
            # publication and the JSONL append must never disappear here.
            intents = {}
            submitted = {}
            ledger = root / "submissions.jsonl"
            rows = [json.loads(line) for line in ledger.read_text().splitlines()
                    if line.strip()] if ledger.is_file() else []
            prefix = "%s-%s-chunk-" % (name, args.stage)
            for path in sorted(journal.glob(prefix + "*.intent.json")):
                if ".dry-run-" not in path.name:
                    intent = load(path, "UNKNOWN_SBATCH_RESPONSE")
                    require(intent.get("job_name") == path.name[:-len(".intent.json")]
                            and intent.get("kind") == "intent" and intent.get("dry_run") is not True,
                            "invalid durable intent: " + str(path), "UNKNOWN_SBATCH_RESPONSE")
                    rows.append(intent)
            for row in rows:
                require(isinstance(row, dict), "invalid submission inventory")
                prior = row.get("job_name", "")
                if row.get("dry_run") is True or not prior.startswith(prefix):
                    continue
                if row.get("kind") == "intent":
                    require(prior not in intents or intents[prior] == row,
                            "conflicting intent: " + prior, "UNKNOWN_SBATCH_RESPONSE")
                    intents[prior] = row
                if row.get("kind") == "submitted":
                    prior_id = str(row.get("job_id"))
                    require(re.fullmatch(r"[1-9][0-9]*", prior_id),
                            "invalid submitted id: " + prior, "UNKNOWN_SBATCH_RESPONSE")
                    require(prior not in submitted or submitted[prior] == prior_id,
                            "conflicting submitted ids: " + prior, "UNKNOWN_SBATCH_RESPONSE")
                    submitted[prior] = prior_id
            # Uncertainty anywhere in this stage remains a stage-level stop.
            for prior in intents:
                require(prior in submitted, "SUBMISSION_UNRESOLVED:" + prior,
                        "UNKNOWN_SBATCH_RESPONSE")
            require(legacy_job not in intents, "legacy identity already used: " + legacy_job,
                    "UNKNOWN_SBATCH_RESPONSE")
            require(job not in intents, "existing live intent: " + job,
                    "UNKNOWN_SBATCH_RESPONSE")

            # Exact, own-stage names only, including legacy jobs with no local
            # intent. One bulk query per authority avoids O(chunks) RPCs. Include
            # the hard ceiling so anomalous older writers cannot be overlooked.
            scopes = {}
            for chunk in range(1, CHUNK_HARD_MAX + 1):
                for attempt in (1, 2):
                    base = "%s%02d%s" % (prefix, chunk, "-attempt-2" if attempt == 2 else "")
                    scopes[base] = (chunk, attempt)
                    scopes[base + "-cell-%02d" % indices[0]] = (chunk, attempt)
            for prior in intents:
                base = re.sub(r"-cell-[0-9]+$", "", prior)
                require(base in scopes, "invalid intent identity: " + prior,
                        "UNKNOWN_SBATCH_RESPONSE")
                scopes[prior] = scopes[base]
            scope = "--name=" + ",".join(scopes)
            settled = set()
            visible = set()
            commands = {
                "queue": ["squeue", "-r", "-h", "-u", user, scope, "-o", "%i|%j|%T"],
                "acct": ["sacct", "-X", "-n", "-P", "-u", user, scope,
                         "-S", since, "-o", "JobID,JobName%128,State"],
            }
            terminal = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
                        "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}
            for authority, command in commands.items():
                for line in query(command).splitlines():
                    if not line.strip():
                        continue
                    fields = line.strip().rstrip("|").split("|")
                    require(len(fields) == 3 and fields[1] in scopes,
                            "unrecognized scoped scheduler row: " + line)
                    identity, prior, state = fields
                    match = re.fullmatch(r"([1-9][0-9]*)(?:_([0-9]+|\[[0-9,%\-]+\]))?", identity)
                    require(match is not None and bool(state.strip()),
                            "unrecognized scheduler identity/state: " + line)
                    require(prior not in (job, legacy_job), "job already observed: " + prior,
                            "UNKNOWN_SBATCH_RESPONSE")
                    require(prior in intents and submitted.get(prior) == match.group(1),
                            "UNINVENTORIED_WRITER:" + prior, "UNKNOWN_SBATCH_RESPONSE")
                    suffix = match.group(2)
                    observed_indices = (expand_array(suffix.strip("[]").split("%")[0])
                                        if suffix is not None else [])
                    visible.update((prior, index) for index in observed_indices)
                    if indices[0] not in observed_indices:
                        continue
                    require(authority == "acct" and state.split()[0].rstrip("+") in terminal,
                            "STUDY_IN_FLIGHT:" + prior, "UNKNOWN_SBATCH_RESPONSE")
                    # A terminal parent alone is not terminal task evidence.
                    if suffix is not None:
                        settled.add(prior)
            receipts = root / "receipts" / ("preflight" if args.stage == "s0" else "")
            for prior, intent in intents.items():
                spec = next((token[len("--array="):].split("%")[0]
                             for token in intent.get("argv", [])
                             if isinstance(token, str) and token.startswith("--array=")), None)
                require(spec is not None, "INTENT_WITHOUT_ARRAY:" + prior,
                        "UNKNOWN_SBATCH_RESPONSE")
                submitted_indices = expand_array(spec)
                if any((prior, index) not in visible for index in submitted_indices):
                    stamp = intent.get("utc")
                    require(isinstance(stamp, str), "INTENT_UTC_MISSING:" + prior,
                            "UNKNOWN_SBATCH_RESPONSE")
                    try:
                        submitted_at = dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                    except ValueError:
                        fail("UNKNOWN_SBATCH_RESPONSE", "INTENT_UTC_INVALID:" + prior)
                    require(submitted_at.tzinfo is not None, "INTENT_UTC_NAIVE:" + prior,
                            "UNKNOWN_SBATCH_RESPONSE")
                    age = (dt.datetime.now(dt.timezone.utc) - submitted_at).total_seconds()
                    require(age <= 3600, "SUBMISSION_INVISIBLE:" + prior,
                            "UNKNOWN_SBATCH_RESPONSE")
                if indices[0] not in submitted_indices:
                    continue
                require(prior in scopes, "invalid intent identity: " + prior,
                        "UNKNOWN_SBATCH_RESPONSE")
                chunk, attempt = scopes[prior]
                receipt_path = receipts / ("cell-%02d.chunk-%02d.attempt-%d.json" %
                                           (indices[0], chunk, attempt))
                require(prior in settled and receipt_path.is_file(),
                        "STUDY_NOT_SETTLED:" + prior, "UNKNOWN_SBATCH_RESPONSE")
                if args.batch_mode:
                    prior_receipt = load(receipt_path)
                    if prior_receipt.get("schema") == "fhpo-batch-receipt-v2":
                        validate_receipt(prior_receipt, root)
            receipt_path = receipts / ("cell-%02d.chunk-%02d.attempt-%d.json" %
                                       (indices[0], args.chunk, args.attempt))
            require(not receipt_path.exists() and not receipt_path.with_suffix(".d").exists(),
                    "RECEIPT_EXISTS:" + str(receipt_path), "UNKNOWN_SBATCH_RESPONSE")

        # Aggregate-only probes: no names, ids, or state details of other jobs.
        slots = query(["squeue", "-r", "-h", "-u", user, "-o", "%q"])
        queued = len([line for line in slots.splitlines() if line.strip()])
        states = ("PENDING,RUNNING,COMPLETING,SUSPENDED,CONFIGURING,RESIZING,REQUEUED"
                  if args.batch_mode else "RUNNING,COMPLETING,SUSPENDED")
        gres = query(["squeue", "-r", "-h", "-u", user, "-t", states,
                      "-O" if args.batch_mode else "-o",
                      GPU_QUEUE_FORMAT if args.batch_mode else "%b"])
        gpus = gpu_count(gres) if args.batch_mode else 0
        for line in ([] if args.batch_mode else gres.splitlines()):
            text = line.strip()
            if text in ("N/A", "(null)", "None", "none"):
                continue
            require(bool(text), "empty GPU capacity row")
            for resource in text.split(","):
                # squeue %b may spell a gres allocation with a literal
                # "gres/" prefix (observed: gres/gpu:1); strip it once, then
                # apply the strict allocation grammar unchanged. Anything
                # else - including gpu-shaped rows without a numeric count -
                # still fails closed instead of silently counting 0 GPUs.
                if resource.startswith("gres/"):
                    resource = resource[5:]
                match = re.fullmatch(r"gpu(?::[A-Za-z0-9_.-]+)?:([0-9]+)(?:\(.*\))?", resource)
                if match:
                    gpus += int(match.group(1))
                else:
                    require(not resource.startswith("gpu") and
                            re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*(?::[A-Za-z0-9_.-]+)?:[0-9]+", resource),
                            "unrecognized resource allocation: " + resource)
        free = slurm["max_submit_pu"] - queued
        require(free >= tasks, "free_slots=%d need=%d" % (free, tasks), "QOS_SUBMIT_LIMIT")
        gpu_need = batch_gpus if args.batch_mode else min(tasks, limit)
        require(8 - gpus >= gpu_need, "free_gpus=%d need=%d" % (8 - gpus, gpu_need), "QOS_SUBMIT_LIMIT")
        argv = ["sbatch", "--parsable"]
        for key in ("account", "partition", "qos", "cpus_per_task", "gres", "mem", "time", "exclude", "signal"):
            value = walltime if key == "time" else slurm[key]
            if batch_trial:
                value = {"gres": "gpu:%d" % batch_gpus, "mem": "%dG" % (40 * batch_gpus)}.get(key, value)
            argv.append("--" + key.replace("_", "-") + "=" + str(value))
        argv += ["--nodes=1", "--ntasks=%d" % (batch_gpus if batch_trial else 1), "--no-requeue", "--open-mode=append",
                 "--job-name=" + job, "--comment=" + name,
                 "--array=" + array + "%" + str(limit),
                 "--output=" + str(root / "logs/%x-%A_%a.out"),
                 "--error=" + str(root / "logs/%x-%A_%a.err"),
                 "--export=ALL,FHPO_ROOT=%s,FHPO_STAGE=%s,FHPO_CHUNK=%d,FHPO_ATTEMPT=%d" %
                 (root, args.stage, args.chunk, args.attempt) +
                 ((",FHPO_BATCH_GPUS=%s,FHPO_QUALIFY=%d" %
                   (batch_gpus if batch_trial else "", int(args.qualify))) if args.batch_mode else ""), str(batch)]
        record_name = job + (".dry-run-" + uuid.uuid4().hex if args.dry_run else "")

        def record(kind, **extra):
            row = dict(schema="fhpo-submission-v1", kind=kind, campaign=name, stage=args.stage,
                       chunk_index=args.chunk, attempt=args.attempt, job_name=job, dry_run=args.dry_run,
                       utc=dt.datetime.now(dt.timezone.utc).isoformat(), **extra)
            line = json.dumps(row, sort_keys=True) + "\n"
            target = journal / (record_name + "." + kind + ".json")
            with target.open("x") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
            sync_directory(journal)
            with (root / "submissions.jsonl").open("a") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
            sync_directory(root)
            return row

        if args.cell_mode and not args.dry_run and not mode_path.exists():
            with mode_path.open("x") as handle:
                handle.write(json.dumps({"stage": args.stage, "campaign": name,
                                         "submission_mode": "cell"}) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            sync_directory(journal)
        if args.batch_mode and not args.dry_run and not batch_latch.exists():
            with batch_latch.open("x") as handle:
                json.dump({"schema": "fhpo-batch-v1", "campaign": name}, handle)
                handle.flush()
                os.fsync(handle.fileno())
            sync_directory(journal)
        record("intent", argv=argv, ntasks=tasks, queued_before=queued, free_before=free,
                        submission_mode="batch" if args.batch_mode else ("cell" if args.cell_mode else "grouped"),
                        array_indices=indices,
                        gpus_in_use_before=gpus, gpu_need=gpu_need,
                        campaign_sha256=sha(root / "campaign.json"),
                        staging_sha256=sha(root / "staging-receipt.json"),
                        gate_sha256=sha(gate_path), batch_sha256=sha(batch),
                        walltime=walltime, walltime_amendment=walltime_amendment,
                        amendment_head=amendment_head)
        print("INTENT=" + str(journal / (record_name + ".intent.json")), flush=True)
        if args.dry_run:
            print("DRY_RUN=1")
            print(shlex.join(argv))
            return
        # Exactly one submission, including after a transport timeout or nonzero rc.
        try:
            result = subprocess.run(argv, text=True, capture_output=True, timeout=120)
            rc, stdout, stderr = result.returncode, result.stdout, result.stderr
        except subprocess.TimeoutExpired as error:
            rc = None
            stdout = (error.stdout or b"").decode("utf-8", "replace")
            stderr = (error.stderr or b"").decode("utf-8", "replace") + "\nsbatch timeout"
        except OSError as error:
            rc, stdout, stderr = None, "", str(error)
        record("response", rc=rc, stdout=stdout, stderr=stderr)
        direct = re.fullmatch(r"([1-9][0-9]*)(?:;[A-Za-z0-9_-]+)?\n?", stdout)
        if rc == 0 and direct:
            job_id, reconciled = direct.group(1), False
        else:
            # Query BOTH authorities once; any failure or contradictory identity is unknown.
            observed, errors = set(), []
            for command in (queue_argv, acct_argv):
                try:
                    result = subprocess.run(command, text=True, capture_output=True, timeout=60)
                    if result.returncode:
                        errors.append(shlex.join(command) + ": " + result.stderr)
                    else:
                        observed.update(identities(result.stdout))
                except (OSError, ValueError, subprocess.TimeoutExpired) as error:
                    errors.append(str(error))
            record("reconciliation", job_ids=sorted(observed), errors=errors)
            if not errors and len(observed) == 1:
                job_id, reconciled = observed.pop(), True
            else:
                label = "UNKNOWN_SBATCH_RESPONSE"
                if not errors and not observed and rc not in (None, 0):
                    if re.search(r"QOSMaxSubmitJobPerUserLimit|MaxSubmitPU", stderr, re.I):
                        label = "QOS_SUBMIT_LIMIT"
                    elif re.search(r"invalid (?:account|partition|qos)|invalid generic resource|"
                                   r"unable to open file|batch script.*(?:invalid|not found)", stderr, re.I):
                        label = "INFRA_DEFECT"
                record("refused" if label != "UNKNOWN_SBATCH_RESPONSE" else "unknown", label=label)
                fail(label, "job=" + job + " rc=" + str(rc) + " stderr=" + stderr.strip())
        record("submitted", job_id=job_id, reconciled=reconciled)
        print("SUBMITTED stage=%s job=%s reconciled=%d" % (args.stage, job_id, reconciled))


try:
    main()
except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.TimeoutExpired) as error:
    fail("INFRA_DEFECT", error)
PY
