"""Local integration tests of the real batch gates, bridge and receipt traps."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import selectors
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

LAUNCH = Path(__file__).resolve().parents[1] / "scripts/forecasting_sd2_direct_launch"
BATCH = LAUNCH / "slurm_forecasting_cell.sh"
PROFILE = "A0_current_baseline"
SUFFIX = f"fixture-screen/{PROFILE}/all_period/lstm/ganymede_h7_multi_well.json"
PRODUCER = '''import json, os, sys, time
from pathlib import Path
result = Path(sys.argv[sys.argv.index("--results-dir") + 1])
root = result.parents[2]
mode = (root / "producer-mode").read_text()
if mode == "exit":
    print("PRODUCER_FAILURE", flush=True)
    sys.exit(1)
if mode == "sleep":
    (root / "producer-ready.json").write_text(json.dumps({"pid": os.getpid()}))
    time.sleep(30)
artifact = result / "''' + SUFFIX + '''"
artifact.parent.mkdir(parents=True, exist_ok=True)
artifact.write_text(json.dumps({
    "status": "error" if mode == "error" else "ok", "screening_only": True,
    "claim_grade": False, "promotion_allowed": False,
    "preprocessing_profile": "A0_current_baseline", "selected_wells": [],
    "split_fingerprint": "x", "epochs": 3,
}))
(artifact.parent / "summary_production_ganymede.json").write_text(
    json.dumps([{"status": "ok"}]))
'''
RUNTIME = '''import json, os, sys
from pathlib import Path
root = Path(os.environ["FSD2_ROOT"])
args = sys.argv[1:]
with (root / "singularity.calls").open("a") as stream:
    stream.write(json.dumps(args) + "\\n")
assert not any(k.startswith(("SINGULARITY_", "APPTAINER_")) for k in os.environ)
sif = str(root / "sif/offshore-dl_train.sif")
args = args[args.index(sif) + 1:]
assert args.pop(0) == "env"
env = dict(os.environ)
while args[0] != "/opt/venv/bin/python":
    key, value = args.pop(0).split("=", 1)
    env[key] = value
args.pop(0)
assert args[0] == "-s"
if Path(args[1]).name == "gpu_gate.py":
    print("GPU_GATE=passed fake-h100")
    sys.exit(0)
os.chdir(root / "checkout")
os.execve(sys.executable, [sys.executable, *args], env)
'''


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _git(checkout: Path, *args: str, data: bytes | None = None) -> str:
    return subprocess.run(
        ["git", "-C", str(checkout), *args], input=data, capture_output=True, check=True,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    ).stdout.decode().strip()


def _pin_fixture(checkout: Path) -> tuple[str, str]:
    # Build fixture objects with plumbing only; never stage, commit, or check out.
    _git(checkout, "init", "--quiet", "--template=")

    def tree(directory: Path) -> str:
        entries = []
        for path in sorted(directory.iterdir()):
            if path.name == ".git":
                continue
            if path.is_dir():
                entries.append(f"040000 tree {tree(path)}\t{path.name}\n")
            else:
                blob = _git(checkout, "hash-object", "-w", "--stdin", data=path.read_bytes())
                entries.append(f"100644 blob {blob}\t{path.name}\n")
        return _git(checkout, "mktree", data="".join(entries).encode())

    tree_id = tree(checkout)
    commit_data = (
        f"tree {tree_id}\nauthor Fixture <fixture@example.invalid> 1 +0000\n"
        "committer Fixture <fixture@example.invalid> 1 +0000\n\nFixture\n"
    ).encode()
    head = _git(checkout, "hash-object", "-t", "commit", "-w", "--stdin", data=commit_data)
    _git(checkout, "update-ref", "HEAD", head)
    _git(checkout, "read-tree", head)
    assert _git(checkout, "status", "--porcelain=v1", "--untracked-files=all") == ""
    return head, tree_id


@dataclass
class BatchRoot:
    root: Path
    env: dict[str, str]
    head: str
    tree: str

    @property
    def receipt_path(self) -> Path:
        return self.root / f"receipts/cell-00.attempt-{self.env['FSD2_ATTEMPT']}.json"

    @property
    def artifact(self) -> Path:
        return self.root / f"results/cell-00/attempt-{self.env['FSD2_ATTEMPT']}" / SUFFIX

    def run(self) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(BATCH)], env=self.env, cwd=self.root,
            capture_output=True, text=True, timeout=20, check=False,
        )

    def receipt(self) -> dict[str, object]:
        return json.loads(self.receipt_path.read_text())


def _fixture(root: Path, mode: str = "ok") -> BatchRoot:
    root.mkdir()
    for name in ("checkout/scripts", "checkout/configs/data", "checkout/configs/models",
                 "bin", "fake-bin", "sif", "receipts", "logs", "data/processed/ganymede"):
        (root / name).mkdir(parents=True, exist_ok=True)
    checkout = root / "checkout"
    (checkout / "scripts/run_production_ganymede.py").write_text(PRODUCER)
    configs = {}
    for name in ("configs/base.yaml", "configs/data/ganymede.yaml", "configs/models/lstm.yaml"):
        (checkout / name).write_text("fixture: true\n")
        configs[name] = _sha((checkout / name).read_bytes())
    head, tree = _pin_fixture(checkout)
    sif = root / "sif/offshore-dl_train.sif"
    sif.write_bytes(b"S" * 1024)
    files = []
    for index in range(13):
        name = f"data/processed/ganymede/well-{index:02d}.parquet"
        (root / name).write_bytes(f"fixture-{index}\n".encode())
        files.append({"path": name, "sha256": _sha((root / name).read_bytes())})
    fingerprint = _sha(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())
    command = (
        "scripts/run_production_ganymede.py --device cuda --models lstm --horizons 7 "
        "--modes multi_well --preprocessing-profile A0_current_baseline "
        "--evaluation-track all_period --campaign-id fixture-screen "
        "--results-dir ${RESULT_ROOT} --no-mlflow --screening-only --max-epochs 50"
    )
    cells = [{
        "array_index": index, "cell_id": f"fixture/{PROFILE}/S1/lstm/{index}",
        "compute_command": command, "dataset": "ganymede", "model": "lstm",
        "horizon": 7, "mode": "multi_well", "scenario_id": "S1",
        "preprocessing_profile": PROFILE,
        "expected_artifact_path": f"results/cell-{index:02d}/{SUFFIX}",
        "dataset_fingerprint": {"files": files, "sha256": fingerprint},
        "dataset_fingerprint_sha256": fingerprint, "compute_commit": head,
        "compute_tree": tree, "oci_digest": "sha256:" + "c" * 64,
    } for index in range(40)]
    _json(root / "manifest.json", {"cells": cells})
    _json(root / "campaign.json", {
        "schema": "fsd2-campaign-v1", "campaign": "fsd2-fixture",
        "manifest": {"sha256": _sha((root / "manifest.json").read_bytes())},
        "compute_source": {"commit": head, "tree": tree},
        "sif": {"sha256": _sha(sif.read_bytes()), "oci_digest": "sha256:" + "c" * 64},
        "data": {"files": files, "fingerprints": {"ganymede": fingerprint}},
        "configs": configs,
    })
    for name in ("source_gate.py", "gpu_gate.py"):
        shutil.copyfile(LAUNCH / name, root / "bin" / name)
    runtime = root / "fake-bin/singularity"
    runtime.write_text(f"#!{sys.executable}\n" + RUNTIME)
    runtime.chmod(0o755)
    # Capacity is a machine boundary too: do not depend on the developer disk.
    df = root / "fake-bin/df"
    df.write_text("#!/bin/sh\nprintf 'Filesystem 1-blocks Used Available Capacity Mounted\\nfixture 20000000000 1 19999999999 1%% /\\n'\n")
    df.chmod(0o755)
    (root / "singularity.calls").write_text("")
    (root / "producer-mode").write_text(mode)
    env = {key: value for key, value in os.environ.items() if not key.startswith((
        "FSD2_", "SLURM_", "SLURMD_", "GIT_", "DRY_RUN", "SINGULARITY_", "APPTAINER_",
    ))}
    env.update({
        "PATH": str(root / "fake-bin") + os.pathsep + os.environ["PATH"],
        "PYTHONDONTWRITEBYTECODE": "1", "FSD2_ROOT": str(root), "FSD2_STAGE": "s1",
        "FSD2_ATTEMPT": "1", "SLURM_ARRAY_TASK_ID": "0", "SLURM_JOB_ID": "12345",
        "SLURM_ARRAY_JOB_ID": "12345", "SLURMD_NODENAME": "fixture-node",
        "SLURM_JOB_NAME": "fsd2-fixture-s1", "SINGULARITY_BIND": "/bad:/compute",
        "APPTAINER_BINDPATH": "/also-bad:/compute",
    })
    return BatchRoot(root, env, head, tree)


class FileEvents:
    """Subscribe before triggering; await exact close/rename events, never poll."""

    def __init__(self, *directories: Path):
        libc = ctypes.CDLL(None, use_errno=True)
        libc.inotify_init1.argtypes = [ctypes.c_int]
        libc.inotify_init1.restype = ctypes.c_int
        libc.inotify_add_watch.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32]
        libc.inotify_add_watch.restype = ctypes.c_int
        self.fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0:
            raise OSError(ctypes.get_errno(), "inotify_init1")
        self.directories = {}
        for directory in directories:
            watch = libc.inotify_add_watch(self.fd, os.fsencode(directory), 0x8 | 0x80)
            if watch < 0:
                os.close(self.fd)
                raise OSError(ctypes.get_errno(), "inotify_add_watch")
            self.directories[watch] = directory
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.fd, selectors.EVENT_READ)
        self.seen: set[Path] = set()

    def wait(self, path: Path) -> None:
        deadline = time.monotonic() + 20
        while path not in self.seen:
            remaining = deadline - time.monotonic()
            assert remaining > 0 and self.selector.select(remaining), f"No file event: {path}"
            data = os.read(self.fd, 65536)
            offset = 0
            while offset < len(data):
                watch, _mask, _cookie, size = struct.unpack_from("iIII", data, offset)
                offset += 16
                name = os.fsdecode(data[offset:offset + size].split(b"\0", 1)[0])
                offset += size
                self.seen.add(self.directories[watch] / name)

    def close(self) -> None:
        self.selector.close()
        os.close(self.fd)


class TestBatchScript:
    def test_happy_artifact_and_observed_receipt(self, tmp_path: Path) -> None:
        fixture = _fixture(tmp_path / "happy")
        completed = fixture.run()
        assert completed.returncode == 0, completed.stdout + completed.stderr
        receipt = fixture.receipt()
        assert receipt["disposition"] == "artifact_ready"
        assert receipt["artifact_sha256"] == _sha(fixture.artifact.read_bytes())
        assert receipt["artifact_bytes"] == fixture.artifact.stat().st_size
        assert receipt["compute_commit"] == fixture.head and receipt["compute_tree"] == fixture.tree
        assert receipt["source_clean"] is True and receipt["gpu_name"] == "fake-h100"
        assert receipt["gate_failed"] is None and receipt["epochs"] == 3
        assert receipt["screening_only"] is True
        assert receipt["claim_grade"] is False and receipt["promotion_allowed"] is False
        duration = receipt["duration_s"]
        assert isinstance(duration, (int, float)) and duration >= 0
        campaign = json.loads((fixture.root / "campaign.json").read_text())
        assert receipt["config_sha256"] == campaign["configs"]
        assert receipt["dataset_fingerprint_sha256"] == campaign["data"]["fingerprints"]["ganymede"]
        assert receipt["sif_sha256"] == campaign["sif"]["sha256"]
        assert receipt["manifest_sha256"] == campaign["manifest"]["sha256"]
        calls = [json.loads(line) for line in (fixture.root / "singularity.calls").read_text().splitlines()]
        assert len(calls) == 3
        argv = receipt["argv"]
        assert isinstance(argv, list)
        assert calls[-1][-len(argv):] == argv
        assert [line.split("=", 1)[0] for line in completed.stdout.splitlines()[:6]] == [
            "SIF_GATE", "DATA_GATE", "CONFIG_GATE", "DISK_GATE", "SOURCE_GATE", "GPU_GATE",
        ]

    def test_missing_root(self) -> None:
        completed = subprocess.run(
            ["/bin/bash", str(BATCH)], env={}, capture_output=True, text=True, timeout=10,
            check=False,
        )
        assert completed.returncode == 64
        assert completed.stderr == "fsd2: MISSING_INPUT=FSD2_ROOT\n"

    def test_sif_tamper_receipted_by_exit_trap(self, tmp_path: Path) -> None:
        fixture = _fixture(tmp_path / "sif")
        (fixture.root / "sif/offshore-dl_train.sif").write_bytes(b"tampered")
        completed = fixture.run()
        assert completed.returncode == 66, completed.stderr
        receipt = fixture.receipt()
        assert receipt["disposition"] == "gate_failed:SIF_GATE"
        assert receipt["gate_failed"] == "SIF_GATE"
        assert receipt["artifact_sha256"] is None and receipt["source_clean"] is None
        assert receipt["sif_sha256"] == _sha(b"tampered")
        assert not fixture.artifact.exists()
        assert (fixture.root / "singularity.calls").read_text() == ""

    def test_success_exit_with_error_artifact_is_failed_execution(self, tmp_path: Path) -> None:
        fixture = _fixture(tmp_path / "status-error", mode="error")
        completed = fixture.run()
        assert completed.returncode == 72, completed.stderr
        receipt = fixture.receipt()
        assert receipt["disposition"] == "failed_execution"
        assert receipt["artifact_sha256"] is None
        assert receipt["gate_failed"] is None
        assert json.loads(fixture.artifact.read_text())["status"] == "error"

    def test_nonzero_producer_after_gates_is_not_gate_failure(self, tmp_path: Path) -> None:
        fixture = _fixture(tmp_path / "producer-exit", mode="exit")
        completed = fixture.run()
        assert completed.returncode == 72, completed.stderr
        receipt = fixture.receipt()
        assert "GPU_GATE=passed" in completed.stdout
        assert receipt["disposition"] == "failed_execution"
        assert receipt["gate_failed"] is None and receipt["artifact_sha256"] is None
        assert not fixture.artifact.exists()

    def test_dry_run_never_invokes_runtime(self, tmp_path: Path) -> None:
        fixture = _fixture(tmp_path / "dry")
        fixture.env.update({"DRY_RUN": "1", "FSD2_ATTEMPT": "0"})
        completed = fixture.run()
        assert completed.returncode == 0, completed.stderr
        assert "DRY_RUN=passed" in completed.stdout
        assert (fixture.root / "singularity.calls").read_text() == ""
        receipt = fixture.receipt()
        assert receipt["disposition"] == "dry_run" and receipt["attempt"] == 0
        assert receipt["artifact_sha256"] is None and receipt["source_clean"] is None
        assert receipt["gpu_name"] is None and receipt["screening_only"] is None
        rendered = dict(line.split(":", 1) for line in completed.stdout.splitlines() if "_ARGV:" in line)
        source = shlex.split(rendered["SOURCE_GATE_ARGV"])
        science = shlex.split(rendered["SCIENCE_ARGV"])
        assert source[-3:] == [str(fixture.root / "bin/source_gate.py"), fixture.head, fixture.tree]
        argv = receipt["argv"]
        assert isinstance(argv, list)
        assert science[-len(argv):] == argv
        assert source[:-3] == science[:-len(argv)]
        assert science[:7] == ["singularity", "exec", "--nv", "--no-home", "--cleanenv", "--pwd", "/compute"]

    def test_usr1_and_term_publish_receipt_and_reap_child(self, tmp_path: Path) -> None:
        for sig, rc, disposition in (
            (signal.SIGUSR1, 138, "killed_walltime"),
            (signal.SIGTERM, 143, "killed_external"),
        ):
            fixture = _fixture(tmp_path / sig.name, mode="sleep")
            ready = fixture.root / "producer-ready.json"
            events = FileEvents(fixture.root, fixture.root / "receipts")
            process = subprocess.Popen(
                ["bash", str(BATCH)], env=fixture.env, cwd=fixture.root,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True,
            )
            child = None
            try:
                events.wait(ready)
                child = json.loads(ready.read_text())["pid"]
                # Receipt publication was subscribed before the batch was started.
                process.send_signal(sig)
                events.wait(fixture.receipt_path)
                stdout, stderr = process.communicate(timeout=10)
                assert process.returncode == rc, stdout + stderr
                receipt = fixture.receipt()
                assert receipt["disposition"] == disposition
                assert receipt["exit_code"] == rc and receipt["gate_failed"] is None
                assert receipt["artifact_sha256"] is None and not fixture.artifact.exists()
                with pytest.raises(ProcessLookupError):
                    os.kill(child, 0)
                with pytest.raises(ProcessLookupError):
                    os.killpg(child, 0)
            finally:
                events.close()
                if process.poll() is None:
                    process.send_signal(signal.SIGTERM)
                    process.communicate(timeout=10)
                if child is not None:
                    try:
                        os.killpg(child, signal.SIGKILL)
                    except ProcessLookupError:
                        pass  # Successful assertions already established group exit.
