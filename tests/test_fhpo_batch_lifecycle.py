"""Coordinator lifecycle regressions. Real SQLite, fake process/Slurm boundaries."""
from __future__ import annotations

import asyncio
import json
import os
import runpy
import signal
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from offshore_dl.training.optuna_sampler import TrialNumberTPESampler
from offshore_dl.training.optuna_utils import create_study
from scripts.forecasting_hpo_sd2_launch import hpo_batch as batch
from scripts.forecasting_hpo_sd2_launch import hpo_batch_worker as worker
from tests.test_fhpo_advance import put
from tests.test_fhpo_batch_integration import batch_bed
from tests.test_fhpo_cell_script import cost, heredoc, plan_chunk


class MainBed:
    def __init__(self, tmp_path, monkeypatch):
        self.root = tmp_path / "root"
        self.run = self.root / "receipts/cell-01.chunk-01.attempt-1.d"
        self.run.mkdir(parents=True)
        self.local = tmp_path / "local"
        self.local.mkdir()
        self.db = self.root / "optuna/wave.db"
        self.live = self.local / "wave.db"
        self.events = []
        self.commands = []
        self.mode = "success"
        self.signal_phase = None
        self.signal_number = signal.SIGTERM
        self.fail_phase = None
        self.processes = {}
        self.exits = [0, 0, 0]
        self.monkeypatch = monkeypatch
        put(self.root / "campaign.json", {"campaign": "fhpo-test", "science": {"n_trials": 15},
            "batch": {"schema": "fhpo-batch-v1", "fresh_studies": True,
                      "qualification": False, "n_trials_target": 15}})
        put(self.run / "paths.json", {"study_db": str(self.db), "study_name": "wave",
                                      "output_dir": str(self.root / "results")})
        put(self.run / "plan.json", {"role": "trial", "target": 15, "trials_at_chunk_start": 0})
        put(self.run / "argv.json", ["scripts/run_optuna_hpo.py", "--storage-dir", str(self.db.parent),
            "--output-dir", str(self.root / "results"), "--n-trials", "1", "--trial-folds", "3",
            "--resume", "--no-summary", "--no-final-eval"])
        monkeypatch.syspath_prepend(str(Path(batch.__file__).parent))
        monkeypatch.setenv("FHPO_QUALIFY", "0")
        monkeypatch.setenv("FHPO_BATCH_WORKER", "0")
        # Old main has no persistent handler; a RED signal test must not kill pytest.
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGUSR1)}
        for sig in previous:
            signal.signal(sig, lambda *_: None)
        self.previous_handlers = previous
        monkeypatch.setattr(batch, "local_directory", lambda _: self.local)
        original_publish = batch.publish
        def publish(live, canonical, *, phase):
            self.events.append("snapshot:" + phase)
            if phase in {"interrupted", "final"} and self.mode != "success":
                assert "workers_reaped" in self.events
                assert all(t.state.is_finished() for t in self.study().trials)
            return original_publish(live, canonical, phase=phase)
        monkeypatch.setattr(batch, "publish", publish)
        monkeypatch.setattr(batch.subprocess, "run", self.sync_process)
        monkeypatch.setattr(batch.asyncio, "create_subprocess_exec", self.async_process)
        monkeypatch.setattr(batch.os, "killpg", self.kill_step)
        monkeypatch.setattr(batch, "run_wave", self.wave)
        monkeypatch.setattr(sys, "argv", ["hpo_batch.py", str(self.root), str(self.run), "--gpus", "3"])

    def close(self):
        for sig, previous in self.previous_handlers.items():
            signal.signal(sig, previous)

    def study(self):
        return create_study(OmegaConf.create({"optuna": {"storage": "sqlite:///" + str(self.live), "pruner": "nop"}}), "wave",
                            sampler=TrialNumberTPESampler(seed=42))

    def execute(self, argv):
        mode, config_file = argv[-2:]
        self.events.append(mode)
        self.commands.append(list(argv))
        config = json.loads(Path(config_file).read_text())
        if mode == "post":
            assert config["argv"][config["argv"].index("--n-trials") + 1] == "0"
            assert "--resume" in config["argv"] and "--no-summary" in config["argv"]
        if mode in {"init", "settle"}:
            with self.monkeypatch.context() as patch:
                patch.setattr(worker.sys, "argv", ["worker", mode, config_file])
                worker.main()
        if mode == self.signal_phase:
            os.kill(os.getpid(), self.signal_number)
        return 72 if mode == self.fail_phase else 0

    def sync_process(self, argv, **kwargs):
        return SimpleNamespace(returncode=self.execute(argv))

    async def async_process(self, *argv, **kwargs):
        completed = asyncio.get_running_loop().create_future()
        async def wait():
            return await completed
        phase = argv[-2]
        process = SimpleNamespace(pid=99999999 + len(self.processes), returncode=None,
                                  wait=wait, completed=completed, phase=phase)
        self.processes[process.pid] = process
        rc = self.execute(argv)
        if phase != self.signal_phase:
            process.returncode = rc
            completed.set_result(rc)
        return process

    def kill_step(self, pid, sig):
        process = self.processes[pid]
        process.returncode = -int(sig)
        self.events.append("reaped:" + process.phase)
        process.completed.set_result(process.returncode)

    async def wave(self, commands, socket, snapshot, **kwargs):
        self.events.append("wave")
        assert len(commands) == 3
        for index, command in enumerate(commands):
            assert command[0] == "srun" and "--exact" in command and "--gpus=1" in command
            config = json.loads(Path(command[-1]).read_text())
            argv = config["argv"]
            assert Path(config["db"]) == self.live
            assert argv[argv.index("--storage-dir") + 1] == str(self.local)
            assert argv[argv.index("--output-dir") + 1].endswith(f"worker-{index}")
            assert argv[argv.index("--n-trials") + 1] == "1"
        study = self.study()
        workers = []
        for index in range(3):
            if self.mode == "abort_unseeded":
                study.enqueue_trial({})  # storage admission before sampler.before_trial
                trial = study.trials[-1]
            else:
                trial = study.ask()
                trial.suggest_float("x", 0, 1)
            workers.append({"worker_index": index, "trial_number": trial.number,
                            "exit_code": self.exits[index]})
        if self.mode == "success":
            for trial in study.trials:
                if not trial.state.is_finished():
                    study.tell(trial.number, 1.0)
        self.events.append("workers_reaped")
        if self.mode in {"abort", "abort_unseeded"}:
            raise RuntimeError("injected admission failure")
        if self.mode == "signal":
            os.kill(os.getpid(), self.signal_number)
            if "stop" in kwargs:
                kwargs["stop"].check()
        return workers


@pytest.fixture
def main_bed(tmp_path, monkeypatch):
    bed = MainBed(tmp_path, monkeypatch)
    try:
        yield bed
    finally:
        bed.close()


def test_main_step_order_and_argv(main_bed):
    batch.main()
    assert main_bed.events == ["init", "snapshot:initialized", "wave", "workers_reaped",
        "snapshot:waved", "settle", "snapshot:settled", "post", "snapshot:final"]
    post = next(command for command in main_bed.commands if command[-2] == "post")
    config = json.loads(Path(post[-1]).read_text()) if Path(post[-1]).exists() else None
    # Main removes local configs on success; capture argv before cleanup too.
    assert post[0] == "srun"
    result = json.loads((main_bed.run / "batch.json").read_text())
    assert result["db_generation"]["phase"] == "final"
    assert result["worker_exit_warnings"] == []
    assert config is None  # successful local cleanup remains intact


@pytest.mark.parametrize("mode", ["abort", "abort_unseeded"])
def test_aborted_main_settles_and_next_init_succeeds(main_bed, mode):
    main_bed.mode = mode
    with pytest.raises(RuntimeError, match="injected admission failure"):
        batch.main()
    assert [t.state.name for t in main_bed.study().trials] == ["FAIL"] * 3
    assert len(main_bed.study().trials) == 3  # failed trials still consume attempts
    batch.restore(main_bed.db, main_bed.local / "retry.db")
    config = json.loads((main_bed.local / "init0.json").read_text())
    config["db"] = str(main_bed.local / "retry.db")
    put(main_bed.local / "retry.json", config)
    main_bed.execute(["init", str(main_bed.local / "retry.json")])
    failure = json.loads((main_bed.run / "batch.failure.json").read_text())
    assert "injected admission failure" in failure["batch_failure_reason"]
    assert failure["db_generation"]["phase"] == "interrupted"


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGUSR1])
@pytest.mark.parametrize("phase", ["wave", "settle", "post"])
def test_main_signal_remains_protected_through_post_pass(main_bed, monkeypatch, phase, sig):
    main_bed.signal_number = sig
    if phase == "wave":
        main_bed.mode = "signal"
    else:
        main_bed.signal_phase = phase
    with pytest.raises(RuntimeError, match=sig.name):
        batch.main()
    assert all(t.state.is_finished() for t in main_bed.study().trials)
    if phase != "wave":
        assert main_bed.events.index("reaped:" + phase) < main_bed.events.index("snapshot:interrupted")
    receipt = write_failure_receipt(main_bed, monkeypatch, "killed_external")
    assert receipt["n_trials_total"] == 3
    assert receipt["n_trials_running"] == receipt["n_trials_waiting"] == 0
    assert receipt["disposition"] == "killed_external"
    failure = json.loads((main_bed.run / "batch.failure.json").read_text())
    assert sig.name in failure["batch_failure_reason"]
    assert failure["db_generation"]["phase"] == "interrupted"
    assert not (main_bed.run / "batch.json").exists()


def test_main_refuses_restored_count_mismatch_before_init(main_bed):
    study = main_bed.study()
    trial = study.ask()
    study.tell(trial, 1.0)
    batch.publish(main_bed.live, main_bed.db, phase="final")
    main_bed.live.unlink()
    main_bed.events.clear()
    with pytest.raises(ValueError, match="RESTORED_TRIAL_COUNT_MISMATCH"):
        batch.main()
    assert "init" not in main_bed.events and "wave" not in main_bed.events


def test_settlement_cannot_touch_other_admissions(tmp_path):
    db = tmp_path / "study.db"
    study = create_study(OmegaConf.create({"optuna": {"storage": "sqlite:///" + str(db), "pruner": "nop"}}), "own")
    for _ in range(4):
        study.ask()
    with sqlite3.connect(db) as connection:
        connection.execute("UPDATE trials SET state='WAITING' WHERE number=2")
    batch.settle_owned_trials(db, "own", 1, 2)
    assert [t.state.name for t in study.trials] == ["RUNNING", "FAIL", "FAIL", "RUNNING"]


def test_periodic_snapshot_failure_retries_without_stopping_wave(tmp_path, monkeypatch, capsys):
    async def exercise():
        finished = asyncio.Event()
        processes = []
        class Process:
            pid = 99999999
            returncode = None
            def __init__(self, index):
                self.task = asyncio.create_task(self.client(index))
            async def client(self, index):
                reader, writer = await asyncio.open_unix_connection(tmp_path / "periodic.sock")
                writer.write(json.dumps({"worker_index": index, "gpu_uuid": str(index)}).encode() + b"\n")
                await writer.drain()
                assert await reader.readline() == b"GO\n"
                await finished.wait()
                writer.close()
                await writer.wait_closed()
                self.returncode = 0
                return 0
            async def wait(self):
                return await self.task
        async def launch(*command, **kwargs):
            process = Process(len(processes))
            processes.append(process)
            return process
        monkeypatch.setattr(batch.asyncio, "create_subprocess_exec", launch)
        # A zero periodic deadline tests the timer path itself; workers wait on
        # the publication event, so this never depends on racing a real clock.
        monkeypatch.setattr(batch.os, "killpg", lambda *args: finished.set())
        periodic = []
        def snapshot(phase):
            if phase == "periodic":
                periodic.append(phase)
                if len(periodic) == 1:
                    raise OSError("transient Lustre EIO")
                finished.set()
        results = await asyncio.wait_for(batch.run_wave([["worker"]], tmp_path / "periodic.sock",
                                                        snapshot, interval=0), timeout=10)
        assert results[0]["exit_code"] == 0 and len(periodic) >= 2
    asyncio.run(exercise())
    assert "transient Lustre EIO" in capsys.readouterr().err


def test_main_surfaces_science_worker_exit_warning(main_bed):
    main_bed.exits[1] = 72
    batch.main()
    result = json.loads((main_bed.run / "batch.json").read_text())
    assert result["worker_exit_warnings"] == [{"worker_index": 1, "trial_number": 1, "exit_code": 72}]


def test_batch_tail_is_reserved_by_planner():
    kwargs = {"attempted": 0, "target": 15, "is_resume": True, "preflight": False,
              "measured_cost": cost(70000, 60000, 30), "remaining_walltime_s": 72000,
              "complete": 0, "pruned": 0}
    assert plan_chunk(**kwargs)["kind"] == "run"
    planned = plan_chunk(**kwargs, batch_tail_reserve_s=1800)
    assert planned["kind"] == "chunk_exhausted" and planned["reason"] == "NO_TRIAL_FITS"
    kwargs["measured_cost"] = cost(54000, 60000, 30)
    planned = plan_chunk(**kwargs, batch_tail_reserve_s=1800)
    assert planned["reserve_s"] == 30 + 1020 + 1800
    assert planned["training_budget_s"] == 72000 - planned["reserve_s"]


@pytest.mark.parametrize("payload,expected", [
    ("N/A|gres/gpu:3|N/A|N/A|1|1\n", 3),
    ("cpu=16,mem=80G,gres/gpu=2,gres/gpu:h100=2|gres/gpu:2|N/A|N/A|1|1\n", 2),
    ("N/A|N/A|N/A|gres/gpu:1|4|2\n", 4),
    ("N/A|N/A|gres/gpu:h100:2|N/A|4|2\n", 4),
])
def test_gpu_count_covers_all_request_styles(payload, expected):
    assert batch.gpu_count(payload) == expected


def test_rejected_receipt_stops_only_its_model(tmp_path):
    bed = batch_bed(tmp_path)
    receipt = bed.receipt(1, 1, 1, "artifact_ready", attempted=3, complete=3)
    row = json.loads(receipt.read_text())
    row["schema"] = batch.SCHEMA
    put(receipt, row)  # deliberately missing workers/generation
    result = bed.run("s1", "--batch-mode")
    assert result.returncode == 0, result.stdout + result.stderr
    assert bed.latest()["cells"]["1"]["state"] == "stop"
    assert bed.latest()["array"] == "2"


def test_driver_prints_science_worker_exit_warning(tmp_path):
    bed = batch_bed(tmp_path)
    receipt = bed.receipt(1, 1, 1, "artifact_ready", attempted=3, complete=3)
    row = json.loads(receipt.read_text())
    row["worker_exit_warnings"] = [{"worker_index": 0, "trial_number": 0, "exit_code": 72}]
    put(receipt, row)
    bed.db(1, complete=3)
    result = bed.run("s1", "--batch-mode", "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "WARN_WORKER_EXITS=1" in result.stdout


def write_failure_receipt(main_bed, monkeypatch, disposition):
    monkeypatch.setenv("FHPO_ROOT", str(main_bed.root))
    monkeypatch.setenv("FHPO_STAGE", "s1")
    monkeypatch.setenv("FHPO_CHUNK", "1")
    monkeypatch.setenv("FHPO_ATTEMPT", "1")
    monkeypatch.setenv("FHPO_BATCH_GPUS", "3")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    monkeypatch.syspath_prepend(str(Path(batch.__file__).parent))
    monkeypatch.setattr(sys, "argv", ["receipt", str(main_bed.run), str(main_bed.run.with_suffix(".json")),
                                     "72", disposition, "", "", "", "", "", "", ""])
    script = main_bed.run / "receipt-writer.py"
    script.write_text(heredoc("PY_RECEIPT"))
    runpy.run_path(str(script), run_name="__main__")
    destination = main_bed.run.with_suffix(".json")
    (main_bed.run / "receipt.tmp").replace(destination)
    return json.loads(destination.read_text())


def test_receipt_rejection_publishes_explicit_failure(main_bed, monkeypatch):
    put(main_bed.run / "batch.json", {"schema": batch.SCHEMA, "db_generation": {}})
    row = write_failure_receipt(main_bed, monkeypatch, "failed_execution")
    assert row["schema"] == "fhpo-cell-receipt-v1"
    assert row["disposition"].startswith("batch_receipt_invalid:")
    assert row["batch_failure_reason"]


def test_post_pass_failure_publishes_failed_receipt_without_refunding_trials(main_bed, monkeypatch):
    main_bed.fail_phase = "post"
    with pytest.raises(subprocess.CalledProcessError):
        batch.main()
    row = write_failure_receipt(main_bed, monkeypatch, "failed_execution")
    assert row["disposition"] == "failed_execution"
    assert row["n_trials_complete"] == row["n_trials_total"] == 3
    assert row["db_generation"]["phase"] == "interrupted"


def test_tres_per_job_gpu_cap_is_enforced_by_driver_and_submitter(tmp_path):
    from tests.test_fhpo_independent import submit
    bed = batch_bed(tmp_path)
    bed.configure(gres="N/A\n", gpu_rows="N/A|gres/gpu:8|N/A|N/A|1|1\n")
    result = bed.run("s1", "--batch-mode")
    assert result.returncode == 0, result.stdout + result.stderr
    assert bed.latest()["decision"] == "WAIT" and bed.latest()["gpus_held"] == 8
    direct = submit(bed, "--batch-mode", "--array", "1")
    assert direct.returncode == 79 and "free_gpus=0" in direct.stderr
    assert bed.sbatch_calls() == []


def test_tail_budget_stops_before_reserve_is_spent(tmp_path, monkeypatch):
    # Timer expiry is the behavior under test. A past absolute deadline never
    # depends on a scheduler delay; the process waits on a bounded async event.
    async def exercise():
        stopped = asyncio.Event()
        class Process:
            pid = 99999999
            returncode = None
            async def wait(self):
                await stopped.wait()
                self.returncode = -15
                return -15
        process = Process()
        async def launch(*args, **kwargs):
            return process
        monkeypatch.setattr(batch.asyncio, "create_subprocess_exec", launch)
        monkeypatch.setattr(batch.os, "killpg", lambda *args: stopped.set())
        with pytest.raises(RuntimeError, match="BEFORE_ADMISSION"):
            await asyncio.wait_for(batch.run_wave([["worker"]], tmp_path / "expired.sock",
                lambda phase: pytest.fail("expired work must not be published as admitted"),
                deadline=batch.time.monotonic() - 1), timeout=10)
        assert process.returncode == -15
    asyncio.run(exercise())
