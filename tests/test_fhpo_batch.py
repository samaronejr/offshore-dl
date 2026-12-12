"""Node-local batch contracts; concurrency is synchronized, never sleep-based."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from scripts.forecasting_hpo_sd2_launch import hpo_batch as batch


def make_db(path):
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE evidence (value INTEGER)")
        con.execute("INSERT INTO evidence VALUES (1)")


def test_snapshot_uses_backup_and_keeps_immutable_generations(tmp_path, monkeypatch):
    live, canonical = tmp_path / "local.db", tmp_path / "lustre/study.db"
    make_db(live)
    original = batch.copy_durable
    copied = []

    def copy(source, target):
        assert source != live, "a live SQLite file must never be copied"
        copied.append(source)
        return original(source, target)

    monkeypatch.setattr(batch, "copy_durable", copy)
    first = batch.publish(live, canonical, phase="admitted")
    with sqlite3.connect(live) as con:
        con.execute("INSERT INTO evidence VALUES (2)")
    second = batch.publish(live, canonical, phase="final")
    assert copied and first["generation"] < second["generation"]
    assert batch.sha256(canonical) == second["sha256"]
    assert batch.sha256(Path(first["path"])) == first["sha256"]
    restored = tmp_path / "restored.db"
    assert batch.restore(canonical, restored) == second
    with sqlite3.connect(restored) as con:
        assert con.execute("SELECT * FROM evidence").fetchall() == [(1,), (2,)]


def test_interrupted_publication_leaves_previous_commit(tmp_path, monkeypatch):
    live, canonical = tmp_path / "local.db", tmp_path / "lustre/study.db"
    make_db(live)
    first = batch.publish(live, canonical, phase="admitted")
    original = batch.os.replace

    def fail(source, destination):
        if Path(destination) == canonical:
            raise OSError("injected replace failure")
        return original(source, destination)

    monkeypatch.setattr(batch.os, "replace", fail)
    with pytest.raises(OSError, match="injected"):
        batch.publish(live, canonical, phase="periodic")
    assert batch.sha256(canonical) == first["sha256"]
    assert batch.restore(canonical, tmp_path / "restored.db") == first


def test_restore_refuses_corrupt_generation(tmp_path):
    live, canonical = tmp_path / "local.db", tmp_path / "lustre/study.db"
    make_db(live)
    generation = batch.publish(live, canonical, phase="final")
    Path(generation["path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        batch.restore(canonical, tmp_path / "restored.db")


@pytest.mark.parametrize("target", [15, 30])
@pytest.mark.parametrize("remaining,held,expected", [(15, 0, 3), (15, 6, 2), (15, 8, 0), (2, 0, 2), (1, 7, 1), (0, 0, 0)])
def test_batch_size(target, remaining, held, expected):
    assert batch.batch_size(target - remaining, held, target) == expected


@pytest.mark.parametrize("remaining,held,expected", [(15, 0, 2), (15, 4, 2), (15, 7, 1), (1, 0, 1), (15, 8, 0)])
def test_batch_size_respects_per_job_cap(remaining, held, expected):
    assert batch.batch_size(15 - remaining, held, 15, 2) == expected


@pytest.mark.parametrize("contract,expected", [({}, 3), ({"max_gpus_per_job": 2}, 2), ({"max_gpus_per_job": 1}, 1)])
def test_gpu_cap(contract, expected):
    assert batch.gpu_cap({"batch": contract}) == expected


@pytest.mark.parametrize("cap", [0, 4, "2", True, 2.0])
def test_gpu_cap_rejects_invalid(cap):
    with pytest.raises(ValueError, match="BATCH_GPU_CAP_INVALID"):
        batch.gpu_cap({"batch": {"max_gpus_per_job": cap}})


@pytest.mark.parametrize("text,total", [("gres/gpu:3\ngpu:h100:3\ngpu:2\n", 8), ("N/A\ngpu:1\n", 1), ("", 0)])
def test_gpu_count(text, total):
    assert batch.gpu_count(text) == total


def test_malformed_gpu_count_fails_closed():
    with pytest.raises(ValueError):
        batch.gpu_count("gpu:h100\n")


@pytest.mark.parametrize("kind", ["lustre", "nfs", "overlay", ""])
def test_local_directory_rejects_unproven_filesystems(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(batch.subprocess, "check_output", lambda *a, **kw: kind)
    with pytest.raises(ValueError, match="NODE_LOCAL_FILESYSTEM_REQUIRED"):
        batch.local_directory(tmp_path)


def test_manifest_interruption_restores_previous_generation(tmp_path, monkeypatch):
    live, canonical = tmp_path / "local.db", tmp_path / "lustre/study.db"
    make_db(live)
    first = batch.publish(live, canonical, phase="admitted")
    with sqlite3.connect(live) as con:
        con.execute("INSERT INTO evidence VALUES (2)")
    def fail(*args):
        raise OSError("manifest interrupted")
    monkeypatch.setattr(batch, "atomic_json", fail)
    with pytest.raises(OSError, match="manifest interrupted"):
        batch.publish(live, canonical, phase="periodic")
    restored = tmp_path / "restored.db"
    assert batch.restore(canonical, restored) == first
    with sqlite3.connect(restored) as con:
        assert con.execute("SELECT * FROM evidence").fetchall() == [(1,)]


def test_snapshot_includes_committed_wal_not_uncommitted_writer(tmp_path):
    live, canonical = tmp_path / "local.db", tmp_path / "lustre/study.db"
    make_db(live)
    writer = sqlite3.connect(live)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("INSERT INTO evidence VALUES (2)")
        writer.commit()
        writer.execute("INSERT INTO evidence VALUES (3)")
        generation = batch.publish(live, canonical, phase="periodic")
        with sqlite3.connect(generation["path"]) as con:
            assert con.execute("SELECT * FROM evidence").fetchall() == [(1,), (2,)]
        assert not Path(generation["path"] + "-wal").exists()
    finally:
        writer.rollback()
        writer.close()


def test_canonical_is_old_until_atomic_replace(tmp_path, monkeypatch):
    live, canonical = tmp_path / "local.db", tmp_path / "lustre/study.db"
    make_db(live)
    first = batch.publish(live, canonical, phase="admitted")
    with sqlite3.connect(live) as con:
        con.execute("INSERT INTO evidence VALUES (2)")
    replace = batch.os.replace
    observed = []
    def check(source, target):
        if Path(target) == canonical:
            observed.append(batch.sha256(canonical))
            batch.integrity(canonical)
        return replace(source, target)
    monkeypatch.setattr(batch.os, "replace", check)
    second = batch.publish(live, canonical, phase="final")
    assert observed == [first["sha256"]]
    assert batch.sha256(canonical) == second["sha256"] != first["sha256"]
