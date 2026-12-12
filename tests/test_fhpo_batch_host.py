"""Host coordinator contracts: stdlib + pytest, executed on CPython 3.9 too."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import selectors
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.forecasting_hpo_sd2_launch import hpo_batch as batch

LAUNCH = Path(batch.__file__).parent

# Real subprocesses/SQLite/admission IPC; only the SIF/Slurm command boundary is
# replaced. No Optuna/Torch imports: those run inside Python 3.11 on the cluster.
FAKE_WORKER = r'''
import json, socket, sqlite3, sys
from pathlib import Path
mode, path = sys.argv[1:]
c = json.loads(Path(path).read_text())
with sqlite3.connect(c["db"], timeout=60) as db:
    if mode == "init":
        db.executescript("CREATE TABLE studies(study_id INTEGER, study_name TEXT);"
            "CREATE TABLE trials(trial_id INTEGER PRIMARY KEY, study_id INTEGER, number INTEGER, state TEXT, datetime_complete TEXT);")
        db.execute("INSERT INTO studies VALUES (1,?)", (c["study_name"],))
    elif mode == "worker":
        db.execute("BEGIN IMMEDIATE")
        number = db.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
        db.execute("INSERT INTO trials(study_id,number,state) VALUES(1,?,'RUNNING')", (number,))
        db.commit()
        row = {"worker_index": c["worker_index"], "trial_number": number, "seed": 42+number,
               "gpu_uuid": "GPU-%08d-0000-0000-0000-000000000000" % c["worker_index"],
               "params": {"x": number}, "invocation_id": "worker-%d" % number}
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(10)
            connection.connect(c["socket"])
            connection.sendall(json.dumps(row).encode()+b"\n")
            assert connection.makefile("rb").readline() == b"GO\n"
        db.execute("UPDATE trials SET state='COMPLETE' WHERE number=?", (number,))
    elif mode == "post":
        assert c["argv"][c["argv"].index("--n-trials")+1] == "0"
        assert db.execute("SELECT COUNT(*) FROM trials WHERE state='COMPLETE'").fetchone()[0] == 3
'''


@pytest.mark.parametrize("eager_event_contract", [False, True])
def test_main_uses_real_wave_and_one_running_loop(tmp_path, monkeypatch, eager_event_contract):
    root, local = tmp_path / "campaign", tmp_path / "local"
    run = root / "receipt.d"
    run.mkdir(parents=True)
    local.mkdir()
    canonical = root / "optuna/wave.db"
    def put(path, value):
        path.write_text(json.dumps(value))
    put(root / "campaign.json", {"batch": {"schema": "fhpo-batch-v1", "fresh_studies": True,
        "qualification": False, "n_trials_target": 15}, "science": {"n_trials": 15}})
    put(run / "paths.json", {"study_db": str(canonical), "study_name": "wave", "output_dir": str(root / "outputs")})
    put(run / "plan.json", {"role": "trial", "target": 15, "trials_at_chunk_start": 0})
    put(run / "argv.json", ["scripts/run_optuna_hpo.py", "--storage-dir", str(canonical.parent),
        "--output-dir", str(root / "outputs"), "--n-trials", "1", "--trial-folds", "3",
        "--resume", "--no-summary", "--no-final-eval"])
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER)
    monkeypatch.setenv("FHPO_QUALIFY", "0")
    monkeypatch.setattr(batch, "local_directory", lambda _: local)
    monkeypatch.setattr(sys, "argv", ["batch", str(root), str(run), "--gpus", "3"])
    spawn = asyncio.create_subprocess_exec
    commands = []
    async def container_boundary(*command, **kwargs):
        commands.append(command)
        return await spawn(sys.executable, str(worker), *command[-2:], **kwargs)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", container_boundary)
    if eager_event_contract:
        event = asyncio.Event
        def event_in_running_loop():
            # Enforce the host contract on newer interpreters too, without
            # faking run_wave or the event's wait/set implementation.
            asyncio.get_running_loop()
            return event()
        monkeypatch.setattr(asyncio, "Event", event_in_running_loop)
    batch.main()
    assert [command[-2] for command in commands] == ["init", "worker", "worker", "worker", "settle", "post"]
    result = json.loads((run / "batch.json").read_text())
    assert sorted(w["trial_number"] for w in result["workers"]) == [0, 1, 2]
    assert [w["exit_code"] for w in result["workers"]] == [0, 0, 0]
    assert result["db_generation"]["phase"] == "final"
    with sqlite3.connect(canonical) as db:
        assert db.execute("SELECT state FROM trials").fetchall() == [("COMPLETE",)] * 3


LONG_CHILD = r'''
import json, signal, socket, sys
control, admission, phase = sys.argv[1:]
if phase == "training":
    with socket.socket(socket.AF_UNIX) as connection:
        connection.connect(admission)
        connection.sendall(json.dumps({"worker_index":0, "gpu_uuid":"one"}).encode()+b"\n")
        assert connection.makefile("rb").readline() == b"GO\n"
with socket.socket(socket.AF_UNIX) as connection:
    connection.connect(control)
    connection.sendall(b"READY\n")
signal.pause()
'''


@pytest.mark.parametrize("phase", ["step", "admission", "training"])
def test_external_sigterm_wakes_wait_and_reaps_real_child(tmp_path, monkeypatch, phase):
    selector = selectors.DefaultSelector()
    monkeypatch.setattr(asyncio.get_event_loop_policy(), "new_event_loop",
                        lambda: asyncio.SelectorEventLoop(selector=selector))
    async def exercise():
        child_ready = threading.Event()
        blocking_wait = threading.Event()
        reacted = threading.Event()
        results = []
        loop = asyncio.get_running_loop()
        # Inject a real selector through the public loop constructor, then
        # observe its blocking call. The signal comes from another thread,
        # not from Python code already running on the loop.
        select = selector.select
        def observe_select(timeout=None):
            if child_ready.is_set() and (timeout is None or timeout > 5):
                blocking_wait.set()
            return select(timeout)
        monkeypatch.setattr(selector, "select", observe_select)
        async def ready(reader, writer):
            assert await reader.readline() == b"READY\n"
            child_ready.set()
            writer.close()
            await writer.wait_closed()
        server = await asyncio.start_unix_server(ready, path=tmp_path / "control.sock")
        processes = []
        spawn = asyncio.create_subprocess_exec
        async def record_spawn(*command, **kwargs):
            process = await spawn(*command, **kwargs)
            processes.append(process)
            return process
        monkeypatch.setattr(asyncio, "create_subprocess_exec", record_spawn)
        def send_signal():
            armed = blocking_wait.wait(timeout=10)
            os.kill(os.getpid(), signal.SIGTERM)
            prompt = reacted.wait(timeout=2)
            results.append((armed, prompt))
            # On RED, wake the old non-wakeup-fd handler so it can cleanly reap
            # its child instead of leaving a hanging pytest process.
            loop.call_soon_threadsafe(lambda: None)
        thread = threading.Thread(target=send_signal)
        with batch.BatchStop() as stop:
            thread.start()
            command = [sys.executable, "-c", LONG_CHILD, str(tmp_path / "control.sock"),
                       str(tmp_path / "admission.sock"), phase]
            try:
                with pytest.raises(RuntimeError, match="SIGTERM"):
                    if phase == "step":
                        await batch.run_step(command, stop)
                    else:
                        await batch.run_wave([command], tmp_path / "admission.sock", lambda _: None, stop=stop)
            finally:
                reacted.set()
                thread.join(timeout=12)
                server.close()
                await server.wait_closed()
        assert not thread.is_alive() and results == [(True, True)]
        assert len(processes) == 1 and processes[0].returncode == -signal.SIGTERM
    asyncio.run(exercise())


def test_recovered_datetime_uses_naive_local_clock(tmp_path):
    path = tmp_path / "recovery.db"
    with sqlite3.connect(path) as db:
        db.executescript("CREATE TABLE studies(study_id INTEGER, study_name TEXT);"
            "INSERT INTO studies VALUES (1,'clock');"
            "CREATE TABLE trials(study_id INTEGER,number INTEGER,state TEXT,datetime_complete TEXT);"
            "INSERT INTO trials VALUES (1,0,'RUNNING',NULL);")
    previous = os.environ.get("TZ")
    try:
        os.environ["TZ"] = "EST5"  # POSIX local UTC-5, no timezone database needed
        time.tzset()
        before = datetime.now().astimezone().replace(tzinfo=None)
        batch.settle_owned_trials(path, "clock", 0, 1)
        after = datetime.now().astimezone().replace(tzinfo=None)
        with sqlite3.connect(path) as db:
            completed = datetime.fromisoformat(db.execute("SELECT datetime_complete FROM trials").fetchone()[0])
        assert completed.tzinfo is None and before <= completed <= after
    finally:
        if previous is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = previous
        time.tzset()


def test_srun_escalation_keeps_client_alive_for_step_termination(monkeypatch):
    async def exercise():
        exited = asyncio.Event()
        process = SimpleNamespace(pid=987654321, returncode=None)
        sent = []
        def signal_client(pid, sig):
            assert pid == process.pid
            sent.append(sig)
            if len(sent) == 2:
                # Model the verified Slurm TERM -> remote SIGKILL RPC contract.
                # Killing only the client must not be mistaken for step exit.
                if sig == signal.SIGTERM:
                    process.returncode = 143
                    exited.set()
                else:
                    raise AssertionError("srun client killed before remote step termination")
        async def wait():
            await exited.wait()
            return process.returncode
        monkeypatch.setattr(batch.os, "killpg", signal_client)
        waiter = asyncio.create_task(wait())
        await asyncio.wait_for(batch.reap_processes([process], [waiter],
            slurm_steps={process.pid}, grace_s=0), timeout=5)
        assert sent == [signal.SIGTERM, signal.SIGTERM]
        assert waiter.done() and process.returncode == 143
    asyncio.run(exercise())


HOST_MODULES = ["hpo_batch", "advance_campaign", "fhpo_tools", "prepare_batch_campaign",
                "generate_manifest", "campaign_check", "closure_report", "amend_campaign"]


@pytest.mark.parametrize("name", HOST_MODULES)
def test_host_module_import_and_help_use_running_interpreter(name):
    result = subprocess.run([sys.executable, str(LAUNCH / (name + ".py")), "--help"],
                            capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stderr
    # Execute definitions as well as parsing syntax: runtime unions/type aliases
    # and newer-only imports would fail here on the Python 3.9 run.
    spec = importlib.util.spec_from_file_location("fhpo_host_" + name, LAUNCH / (name + ".py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(LAUNCH))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)


def test_host_shell_python_definitions_execute_on_running_interpreter():
    blocks = []
    for name in ("slurm_hpo_cell.sh", "submit_hpo_cells.sh", "stage_campaign_root.sh"):
        source = (LAUNCH / name).read_text()
        blocks.extend((name, match.group(2)) for match in re.finditer(
            r"<<'(PY[A-Z_]*)'[^\n]*\n(.*?)\n\1\n", source, re.DOTALL))
    assert len(blocks) >= 7
    # Import only definitions: job mutation/drivers are deliberately not run.
    import ast
    for name, block in blocks:
        tree = ast.parse(block)
        tree.body = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom,
                     ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        source = ast.unparse(tree)
        result = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True, timeout=10, check=False)
        assert result.returncode == 0, name + ": " + result.stderr
