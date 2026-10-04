#!/usr/bin/env python3
"""Single durable owner for a one-node, one-wave SQLite HPO batch.

The manifest is the restore commit point. Readers of receipts use immutable
numbered generations, not a canonical DB which a later allocation may replace.
A missing receipt never authorizes automatic recovery/admission.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from asyncio.exceptions import TimeoutError as AdmissionTimeout
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import TypedDict


class Generation(TypedDict):
    schema: str
    generation: int
    path: str
    sha256: str
    phase: str


class ReceiptGeneration(Generation):
    relative_path: str


SCHEMA = "fhpo-batch-receipt-v2"
BATCH_TAIL_RESERVE_S = 1800  # container startup, settle/post-pass and durable publication
GPU_QUEUE_FORMAT = ("tres-alloc:512|,tres-per-job:512|,tres-per-node:512|,"
                    "tres-per-task:512|,numtasks:32|,numnodes:32")


class BatchStop:
    """Signal ownership spans init, the worker wave, and durable finalization."""
    def __init__(self):
        # Python 3.9 binds Event eagerly. Construction must happen inside the
        # running coordinator loop, not before asyncio.run creates that loop.
        self.loop = asyncio.get_running_loop()
        self.event = asyncio.Event()
        self.reason = None
        self.previous = {}

    def handle(self, signum):
        self.reason = self.reason or "BATCH_INTERRUPTED:" + signal.Signals(signum).name
        self.event.set()

    def check(self):
        if self.reason:
            raise RuntimeError(self.reason)

    def __enter__(self):
        self.previous = {sig: signal.getsignal(sig) for sig in (signal.SIGUSR1, signal.SIGTERM)}
        for sig in self.previous:
            # Installs the loop's wakeup fd: external signals wake an idle
            # selector immediately, rather than waiting for a child/timer.
            self.loop.add_signal_handler(sig, self.handle, sig)
        return self

    def __exit__(self, *exc):
        for sig, handler in self.previous.items():
            self.loop.remove_signal_handler(sig)
            signal.signal(sig, handler)


def study_trial_count(db, study_name):
    if not db.exists():
        return 0
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=60)) as con:
        return con.execute("SELECT COUNT(*) FROM trials t JOIN studies s ON t.study_id=s.study_id WHERE s.study_name=?",
                           (study_name,)).fetchone()[0]


def settle_owned_trials(db, study_name, start, count):
    """Only after reaping: fail this allocation's storage-admitted trial range.

    Restore/start count was checked exactly and init forbids prior nonterminal
    trials. This node-local DB has one owner and one wave of count workers, so
    [start, start+count) is this job's allocation range, even if a worker died
    before parameter admission. No older or out-of-wave row is ever changed.
    """
    with closing(sqlite3.connect(db, timeout=60)) as con, con:
        con.execute("UPDATE trials SET state='FAIL', datetime_complete=? "
                    "WHERE study_id=(SELECT study_id FROM studies WHERE study_name=?) "
                    "AND number>=? AND number<? AND state IN ('RUNNING','WAITING')",
                    (datetime.now().astimezone().replace(tzinfo=None).isoformat(" "),
                     study_name, start, start + count))


def worker_exit_warnings(workers):
    return [{key: row.get(key) for key in ("worker_index", "trial_number", "exit_code")}
            for row in workers if row.get("exit_code") not in (None, 0)]


async def reap_processes(processes, waiters, *, slurm_steps=(), grace_s=60):
    for process in processes:
        if process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass  # Already exited; its registered waiter still reaps it.
    if waiters:
        _, pending = await asyncio.wait(waiters, timeout=grace_s)
        for process in processes:
            if process.returncode is None:
                try:
                    # Slurm 24.05.3 _srun_signal_mgr handles TERM by calling
                    # launch_g_fwd_signal(SIGKILL) -> step_launch_abort. Keep
                    # srun alive to terminate/reap the actual step, even after
                    # our grace interval; SIGKILL of just the client is unsafe.
                    sig = signal.SIGTERM if process.pid in slurm_steps else signal.SIGKILL
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass  # Exit raced the watchdog.
        if pending:
            await asyncio.gather(*pending)


async def run_step(command, stop):
    stop.check()
    process = await asyncio.create_subprocess_exec(*command, start_new_session=True)
    exited = asyncio.create_task(process.wait())
    interrupted = asyncio.create_task(stop.event.wait())
    try:
        await asyncio.wait([exited, interrupted], return_when=asyncio.FIRST_COMPLETED)
        stop.check()
        rc = await exited
        if rc:
            raise subprocess.CalledProcessError(rc, command)
    finally:
        interrupted.cancel()
        slurm_steps = {process.pid} if Path(command[0]).name == "srun" else set()
        await reap_processes([process], [exited], slurm_steps=slurm_steps)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(temporary, path)
        fsync_dir(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def copy_durable(source, target):
    """Only closed snapshots/immutable generations may be passed as source."""
    target = Path(target)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
        temporary = Path(output.name)
        with Path(source).open("rb") as stream:
            shutil.copyfileobj(stream, output, 1024 * 1024)
        output.flush()
        os.fsync(output.fileno())
    try:
        if sha256(temporary) != sha256(source):
            raise ValueError("SHA256_COPY_MISMATCH")
        os.replace(temporary, target)
        fsync_dir(target.parent)
    finally:
        temporary.unlink(missing_ok=True)


def integrity(path):
    with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True, timeout=60)) as connection:
        if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("SQLITE_INTEGRITY_FAILED: " + str(path))


def manifest_path(canonical):
    return canonical.with_suffix(".generations.json")


def publish(live, canonical, *, phase: str) -> Generation:
    live, canonical = Path(live), Path(canonical)
    canonical.parent.mkdir(parents=True, exist_ok=True)
    generations = canonical.with_suffix(".generations")
    generations.mkdir(exist_ok=True)
    number = max([int(p.stem) for p in generations.glob("*.db")] or [0]) + 1
    destination = generations / f"{number:06d}.db"
    # The backup API includes committed WAL contents and never copies live bytes.
    with tempfile.TemporaryDirectory(dir=live.parent) as temporary:
        snapshot = Path(temporary) / "snapshot.db"
        with closing(sqlite3.connect(live, timeout=60)) as source, closing(sqlite3.connect(snapshot, timeout=60)) as target:
            source.backup(target)
            target.execute("PRAGMA journal_mode=DELETE")
        integrity(snapshot)
        copy_durable(snapshot, destination)
    row: Generation = {"schema": "fhpo-db-generation-v1", "generation": number,
           "path": str(destination), "sha256": sha256(destination), "phase": phase}
    copy_durable(destination, canonical)
    # An interruption before this replace leaves the old committed generation
    # available. The canonical mirror may be ahead; it is never restore authority.
    atomic_json(manifest_path(canonical), row)
    return row


def restore(canonical, local):
    canonical, local = Path(canonical), Path(local)
    manifest = manifest_path(canonical)
    if not manifest.exists():
        if canonical.exists():
            raise ValueError("UNCOMMITTED_OR_LEGACY_DB")
        return None
    row = json.loads(manifest.read_text())
    source = canonical.with_suffix(".generations") / f"{row['generation']:06d}.db"
    if row.get("schema") != "fhpo-db-generation-v1" or sha256(source) != row["sha256"]:
        raise ValueError("GENERATION_SHA256_MISMATCH")
    integrity(source)
    copy_durable(source, local)
    return row


def local_directory(base):
    base = Path(base).resolve(strict=True)
    kind = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", str(base)], text=True).strip()
    # Whitelist, not merely a blacklist of known network filesystems.
    if kind not in {"ext4", "xfs", "tmpfs", "btrfs"}:
        raise ValueError("NODE_LOCAL_FILESYSTEM_REQUIRED: " + kind)
    if shutil.disk_usage(base).free < 10_000_000_000:
        raise ValueError("NODE_LOCAL_SPACE_INSUFFICIENT")
    return Path(tempfile.mkdtemp(prefix="fhpo-", dir=base))


def gpu_count(text):
    def resources(field):
        if field.strip() in {"", "N/A", "(null)", "None", "none"}:
            return 0
        generic, typed = None, 0
        for resource in field.strip().split(","):
            resource = resource.removeprefix("gres/")
            match = re.fullmatch(r"gpu(?::([A-Za-z0-9_.-]+))?[:=]([0-9]+)(?:\(.*\))?", resource)
            if match:
                if match[1] is None:
                    generic = int(match[2])
                else:
                    typed += int(match[2])
            elif resource.startswith("gpu") or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_./-]*(?::[A-Za-z0-9_.-]+)?[:=][0-9]+[A-Za-z]*", resource):
                raise ValueError("UNRECOGNIZED_GPU_ALLOCATION: " + resource)
        return max(generic or 0, typed)

    total = 0
    for line in text.splitlines():
        fields = [field.strip() for field in line.split("|")]
        if len(fields) == 1:  # legacy GRES parser API
            total += resources(fields[0])
            continue
        if len(fields) != 6:
            raise ValueError("INVALID_GPU_QUEUE_ROW: " + line)
        allocated, job, node, task = map(resources, fields[:4])
        tasks = int(fields[4]) if task else 0
        nodes = int(fields[5]) if node else 0
        if (task and tasks < 1) or (node and nodes < 1):
            raise ValueError("GPU_REQUEST_MULTIPLIER_MISSING: " + line)
        total += max(allocated, job, node * nodes, task * tasks)
    return total


def campaign_target(campaign):
    target = campaign["batch"]["n_trials_target"]
    if type(target) is not int or target < 1 or campaign["science"]["n_trials"] != target:
        raise ValueError("BATCH_TARGET_MISMATCH")
    return target


def gpu_cap(campaign):
    """Per-job GPU cap; lncc-h100_shared (QoS sh_h100) allows 2 GPUs per node."""
    cap = campaign["batch"].get("max_gpus_per_job", 3)
    if type(cap) is not int or not 1 <= cap <= 3:
        raise ValueError("BATCH_GPU_CAP_INVALID")
    return cap


def batch_size(attempted, held, target, cap=3):
    return max(0, min(cap, target - attempted, 8 - held))


def validate_receipt(row, root=None):
    """Strict operational receipt oracle, separate from science finalization."""
    def require(ok, label):
        if not ok:
            raise ValueError("BATCH_RECEIPT_INVALID:" + label)
    require(row.get("schema") == SCHEMA, "schema")
    workers = row.get("workers")
    require(isinstance(workers, list) and 1 <= len(workers) <= 3, "workers")
    numbers, uuids = set(), set()
    for worker in workers:
        require(isinstance(worker, dict), "worker")
        number = worker.get("trial_number")
        require(type(number) is int and number >= 0 and number not in numbers, "trial_number")
        numbers.add(number)
        require(type(worker.get("seed")) is int and worker["seed"] == (42 + number) % 2**32, "seed")
        uuid = worker.get("gpu_uuid")
        require(isinstance(uuid, str) and bool(re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid)) and uuid not in uuids, "gpu_uuid")
        uuids.add(uuid)
        require(type(worker.get("exit_code")) is int and -255 <= worker["exit_code"] <= 255, "exit_code")
        require(isinstance(worker.get("params"), dict) and bool(worker["params"]), "params")
        require(isinstance(worker.get("invocation_id"), str) and bool(worker["invocation_id"]), "invocation_id")
    if "worker_exit_warnings" in row:
        require(row["worker_exit_warnings"] == worker_exit_warnings(workers), "worker_exit_warnings")
    generation = row.get("db_generation")
    require(isinstance(generation, dict), "generation")
    require(type(generation.get("generation")) is int and generation["generation"] > 0, "generation_number")
    require(isinstance(generation.get("sha256"), str) and bool(re.fullmatch("[0-9a-f]{64}", generation["sha256"])), "sha256")
    require(generation.get("phase") == "final", "phase")
    require(row.get("study_db_sha256") == generation["sha256"], "canonical_sha256")
    start, end = row.get("trials_at_chunk_start"), row.get("n_trials_total")
    require(type(start) is int and type(end) is int and end - start == len(workers), "count_delta")
    target = row.get("n_trials_target")
    require(type(target) is int and 0 <= start < end <= target, "target")
    require(numbers == set(range(start, end)), "trial_range")
    require(row.get("attempted_cumulative") == end, "attempted")
    require(row.get("chunk_role") == "trial" and row.get("final_eval") is False, "role")
    require(type(row.get("qualification")) is bool, "qualification")
    if row["qualification"]:
        require(len({json.dumps(w["params"], sort_keys=True) for w in workers}) == len(workers), "qualification_duplicate_params")
        require(all(w["exit_code"] == 0 for w in workers), "qualification_worker_exit")
    require(row.get("disposition") == "artifact_ready", "disposition")
    if root is not None:
        root = Path(root).resolve()
        if (root / "campaign.json").is_file():
            campaign = json.loads((root / "campaign.json").read_text())
            require(campaign_target(campaign) == target and campaign["campaign"] == row.get("campaign"), "campaign")
            require(campaign["batch"]["qualification"] == row["qualification"], "campaign_qualification")
        path = root / generation["relative_path"]
        require(path.resolve().is_relative_to(root), "path_escape")
        require(sha256(path) == generation["sha256"], "generation_hash")
        integrity(path)
        artifact_path = root / row["artifact_relative_path"]
        require(artifact_path.resolve().is_relative_to(root), "artifact_path_escape")
        require(sha256(artifact_path) == row["artifact_sha256"], "artifact_hash")
        artifact = json.loads(artifact_path.read_text())
        hpo = artifact["hpo"]
        require(artifact.get("artifact_kind") == "hpo_model_result" and artifact.get("final_eval") is False
                and artifact.get("validation_status") == "incomplete", "artifact_kind")
        require(hpo.get("n_trials_requested") == 0 and hpo.get("n_trials_foreign_started_during_run") == 0
                and hpo.get("n_trials_existing_before_run") == hpo.get("n_trials_total") == end, "post_pass")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=60)) as con:
            rows = con.execute("SELECT t.number, t.state FROM trials t JOIN studies s ON s.study_id=t.study_id WHERE s.study_name=?", (row["study_name"],)).fetchall()
            require(len(rows) == end, "database_count")
            require(all(state not in {"RUNNING", "WAITING"} for _, state in rows), "unsettled")
            for state, field in (("COMPLETE", "complete"), ("PRUNED", "pruned"), ("FAIL", "failed"), ("RUNNING", "running"), ("WAITING", "waiting")):
                count = sum(value == state for _, value in rows)
                require(row.get("n_trials_" + field) == hpo.get("n_trials_" + field) == count, "database_states")
            fits = [json.loads(value) for (value,) in con.execute("SELECT a.value_json FROM trial_user_attributes a JOIN trials t ON a.trial_id=t.trial_id JOIN studies s ON s.study_id=t.study_id WHERE s.study_name=? AND a.key='imputer_fit_calls'", (row["study_name"],))]
            require(all(type(value) is int and value >= 0 for value in fits), "imputer_count_type")
            require(hpo.get("imputer_fit_calls_cumulative") == row.get("imputer_fit_calls_cumulative") == sum(fits), "imputer_count")
            for worker in workers:
                attrs = dict(con.execute("SELECT a.key,a.value_json FROM trial_user_attributes a JOIN trials t ON a.trial_id=t.trial_id JOIN studies s ON s.study_id=t.study_id WHERE s.study_name=? AND t.number=?", (row["study_name"], worker["trial_number"])))
                require(json.loads(attrs["sampler_provenance"])["seed"] == worker["seed"], "database_seed")
                require(json.loads(attrs["batch_gpu_uuid"]) == worker["gpu_uuid"], "database_gpu")
                require(json.loads(attrs["invocation_id"]) == worker["invocation_id"], "database_invocation")
                params = {}
                for name, value, distribution in con.execute("SELECT p.param_name,p.param_value,p.distribution_json FROM trial_params p JOIN trials t ON p.trial_id=t.trial_id JOIN studies s ON s.study_id=t.study_id WHERE s.study_name=? AND t.number=?", (row["study_name"], worker["trial_number"])):
                    spec = json.loads(distribution)
                    params[name] = spec["attributes"]["choices"][int(value)] if spec["name"] == "CategoricalDistribution" else value
                require(params == worker["params"], "database_params")
                require(("qualification" in attrs) == row["qualification"], "database_qualification")
    return row


async def run_wave(commands, socket_path, snapshot, *, interval=300, admission_timeout=900,
                   stop=None, deadline=None, worker_results=None):
    """Subscribe before launch; release training only after admitted DB is durable."""
    if stop is None:
        with BatchStop() as owned_stop:
            return await run_wave(commands, socket_path, snapshot, interval=interval,
                                  admission_timeout=admission_timeout, stop=owned_stop,
                                  deadline=deadline, worker_results=worker_results)
    stop.check()
    admitted = {}
    connections = {}
    clients = set()
    ready = asyncio.Event()
    errors = []
    processes = []

    async def admission(reader, writer):
        clients.add(writer)
        try:
            row = json.loads(await asyncio.wait_for(reader.readline(), admission_timeout))
            index = row["worker_index"]
            if type(index) is not int or not 0 <= index < len(commands) or index in admitted:
                raise ValueError("DUPLICATE_OR_INVALID_WORKER")
            if row["gpu_uuid"] in {v["gpu_uuid"] for v in admitted.values()}:
                raise ValueError("GPU_NOT_DISTINCT")
            admitted[index], connections[index] = row, writer
            if len(admitted) == len(commands):
                ready.set()
        except (AdmissionTimeout, OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(exc)
            writer.close()
            ready.set()

    server = await asyncio.start_unix_server(admission, path=socket_path)
    waiters = []
    ready_task = asyncio.create_task(ready.wait())
    signal_task = asyncio.create_task(stop.event.wait())
    try:
        for command in commands:
            process = await asyncio.create_subprocess_exec(*command, start_new_session=True)
            processes.append(process)
            waiters.append(asyncio.create_task(process.wait()))
        timeout = admission_timeout if deadline is None else min(admission_timeout, max(0, deadline - time.monotonic()))
        done, _ = await asyncio.wait([ready_task, signal_task, *waiters], timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        stop.check()
        if errors:
            raise errors[0]
        if ready_task not in done:
            raise RuntimeError("WORKER_EXIT_OR_SIGNAL_BEFORE_ADMISSION")
        snapshot("admitted")
        stop.check()
        if deadline is not None and time.monotonic() >= deadline:
            raise RuntimeError("BATCH_TRAINING_BUDGET_EXHAUSTED")
        for writer in connections.values():
            writer.write(b"GO\n")
            await writer.drain()
            writer.close()
            await writer.wait_closed()
        pending = set(waiters)
        while pending:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise RuntimeError("BATCH_TRAINING_BUDGET_EXHAUSTED")
            timeout = interval if remaining is None else min(interval, remaining)
            done, _ = await asyncio.wait([*pending, signal_task], timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            stop.check()
            pending -= done
            if not done:
                try:
                    snapshot("periodic")
                except (OSError, sqlite3.Error, ValueError) as error:
                    print("fhpo: PERIODIC_SNAPSHOT_FAILED; retrying next interval: " + str(error),
                          file=sys.stderr, flush=True)
        return [dict(admitted[i], exit_code=processes[i].returncode) for i in range(len(commands))]
    finally:
        server.close()
        # Python 3.13 waits for active transports in wait_closed: disconnect
        # admission clients before awaiting the server, including on I/O error.
        for writer in clients:
            writer.close()
        await server.wait_closed()
        slurm_steps = {process.pid for process, command in zip(processes, commands)
                       if Path(command[0]).name == "srun"}
        await reap_processes(processes, waiters, slurm_steps=slurm_steps)
        if worker_results is not None:
            worker_results.extend(dict(admitted.get(i, {"worker_index": i}), exit_code=process.returncode)
                                  for i, process in enumerate(processes))
        ready_task.cancel()
        signal_task.cancel()
        Path(socket_path).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--gpus", type=int, choices=(1, 2, 3), required=True)
    args = parser.parse_args()
    root, run = args.root.resolve(), args.run.resolve()
    paths = json.loads((run / "paths.json").read_text())
    plan = json.loads((run / "plan.json").read_text())
    campaign = json.loads((root / "campaign.json").read_text())
    contract = campaign.get("batch", {})
    if contract.get("schema") != "fhpo-batch-v1" or contract.get("fresh_studies") is not True:
        raise ValueError("NEW_BATCH_CAMPAIGN_REQUIRED")
    qualify = os.environ.get("FHPO_QUALIFY") == "1"
    if qualify != (contract.get("qualification") is True) or (qualify and not root.name.startswith("fhpo-qualify-")):
        raise ValueError("QUALIFICATION_ROOT_REQUIRED")
    if plan["role"] != "trial":
        raise ValueError("BATCH_TRIAL_ROLE_REQUIRED")
    local = local_directory(os.environ.get("SLURM_TMPDIR", "/tmp"))
    live = local / Path(paths["study_db"]).name
    canonical = Path(paths["study_db"])
    restore(canonical, live)
    if plan["trials_at_chunk_start"] and not live.exists():
        raise ValueError("COMMITTED_GENERATION_MISSING")
    restored_count = study_trial_count(live, paths["study_name"])
    if restored_count != plan["trials_at_chunk_start"]:
        reason = f"RESTORED_TRIAL_COUNT_MISMATCH:{restored_count}!={plan['trials_at_chunk_start']}"
        atomic_json(run / "batch.failure.json", {"batch_failure_reason": reason,
                    "disposition": "STUDY_STATE_LOST", "plan_reason": reason})
        raise ValueError(reason)
    argv = json.loads((run / "argv.json").read_text())
    argv[argv.index("--storage-dir") + 1] = str(local)
    argv[argv.index("--n-trials") + 1] = "1"
    if "--resume" not in argv:
        argv.append("--resume")
    if qualify:
        argv[argv.index("--trial-folds") + 1] = "2"
    target = campaign_target(campaign)
    if plan["target"] != target:
        raise ValueError("BATCH_PLAN_TARGET_MISMATCH")
    if args.gpus > gpu_cap(campaign):
        raise ValueError("BATCH_GPUS_EXCEED_CAP")
    count = min(args.gpus, target - plan["trials_at_chunk_start"])
    if count < 1:
        raise ValueError("BATCH_TARGET_ALREADY_REACHED")
    wrapper = root / "bin/hpo_batch_worker.sh"
    def command(mode, index, producer_argv):
        config = local / (mode + str(index) + ".json")
        atomic_json(config, {"argv": producer_argv, "study_name": paths["study_name"],
                             "db": str(live), "socket": str(local / "admission.sock"),
                             "worker_index": index, "qualify": qualify,
                             "trials_at_chunk_start": restored_count, "worker_count": count})
        return ["bash", str(wrapper), str(root), str(local), mode, str(config)]
    def snapshot(phase):
        return publish(live, canonical, phase=phase)

    def opportunistic_snapshot(phase):
        try:
            snapshot(phase)
        except (OSError, sqlite3.Error, ValueError) as error:
            print(f"fhpo: {phase.upper()}_SNAPSHOT_FAILED; final publication still required: {error}",
                  file=sys.stderr, flush=True)

    commands = []
    for index in range(count):
        worker_argv = list(argv)
        worker_argv[worker_argv.index("--output-dir") + 1] = str(Path(paths["output_dir"]) / f"worker-{index}")
        commands.append(["srun", "--exact", "--nodes=1", "--ntasks=1", "--cpus-per-task=8", "--mem=40G", "--gpus=1", "--gpu-bind=single:1", *command("worker", index, worker_argv)])
    async def run_batch(stop):
        initialized = wave_started = False
        workers = []
        try:
            await run_step(command("init", 0, argv), stop)
            initialized = True
            opportunistic_snapshot("initialized")
            stop.check()
            epoch_deadline = plan.get("training_deadline_epoch_s")
            deadline = (time.monotonic() + max(0, epoch_deadline - time.time())
                        if epoch_deadline is not None else None)
            wave_started = True
            workers = await run_wave(commands, local / "admission.sock", snapshot, stop=stop,
                                     deadline=deadline, worker_results=workers)
            # No container startup or post-pass may precede this snapshot.
            opportunistic_snapshot("waved")
            stop.check()
            await run_step(command("settle", 0, argv), stop)
            opportunistic_snapshot("settled")
            post = list(argv)
            post[post.index("--n-trials") + 1] = "0"
            await run_step(["srun", "--exact", "--nodes=1", "--ntasks=1", "--cpus-per-task=8",
                            "--mem=40G", "--gpus=1", *command("post", 0, post)], stop)
            generation = snapshot("final")
            stop.check()
            receipt_generation: ReceiptGeneration = {
                **generation, "relative_path": str(Path(generation["path"]).relative_to(root))}
            atomic_json(run / "batch.json", {"schema": SCHEMA, "workers": workers,
                        "db_generation": receipt_generation, "qualification": qualify,
                        "worker_exit_warnings": worker_exit_warnings(workers),
                        "chunk_trials": count, "local_filesystem": str(local)})
            stop.check()
            print("BATCH_PUBLISHED " + generation["sha256"], flush=True)
        except BaseException as error:
            # Both wave and step helpers have reaped their subprocess groups.
            # Recovery does not start another container and repeated signals
            # cannot interrupt the SQLite transaction or receipt handoff.
            generation = None
            recovery_error = None
            try:
                if wave_started:
                    settle_owned_trials(live, paths["study_name"], restored_count, count)
                if initialized:
                    generation = snapshot("interrupted")
            except (OSError, sqlite3.Error, ValueError) as failed:
                recovery_error = failed
                print("fhpo: FINAL_RECOVERY_FAILED: " + str(failed), file=sys.stderr, flush=True)
            atomic_json(run / "batch.failure.json", {
                "batch_failure_reason": str(error), "db_generation": generation,
                "batch_recovery_error": str(recovery_error) if recovery_error else None,
                "disposition": "batch_recovery_failed" if recovery_error else "failed_execution",
                "workers": workers, "worker_exit_warnings": worker_exit_warnings(workers)})
            if recovery_error:
                raise recovery_error from error
            raise

    async def execute():
        with BatchStop() as stop:
            await run_batch(stop)

    asyncio.run(execute())
    shutil.rmtree(local)


if __name__ == "__main__":
    main()
