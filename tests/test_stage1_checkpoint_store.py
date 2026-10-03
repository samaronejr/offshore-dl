from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import pytest

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue
from offshore_dl.training import stage1_checkpoints as store
from offshore_dl.training.stage1_contract_primitives import (
    Stage1ClaimError,
    stage1_contract_payload_sha256,
)


class _JsonObjectLoader(Protocol):
    def __call__(self, document: str, /) -> JsonObject: ...


_json_object: _JsonObjectLoader = json.loads


@pytest.fixture
def identity() -> store.CheckpointIdentity:
    return store.CheckpointIdentity(
        source_commit="commit", source_tree="tree", config_sha256="config",
        search_space_sha256="search", study_name="study", optuna_version="4.9.0",
        torch_version="2.5.1+cpu", python_version="3.11.14", cuda_device_count=0,
    )


def cursor(sequence: int, kind: store.CheckpointKind = store.CheckpointKind.FOLD_DONE) -> store.Cursor:
    return store.Cursor(
        kind=kind, sequence=sequence, trial_number=2, trial_id=3, next_fold=1,
        completed_fold_results=[{"loss": 0.25, "scores": [0.5, 1.0]}],
        best_epochs=[2], final_next_fold=0, final_fold_results=[], final_fit_done=False,
        prediction_ref=None, publication_ref=None, segment_id="segment-1",
        scheduler_job_id="job-1", spent_seconds=12,
    )


@pytest.fixture
def working_db(tmp_path: Path) -> Path:
    path = tmp_path / "working.db"
    with closing(sqlite3.connect(path)) as connection:
        _ = connection.execute("CREATE TABLE trials (number INTEGER, state TEXT)")
        _ = connection.execute("INSERT INTO trials VALUES (0, 'COMPLETE')")
        connection.commit()
    return path


def write(root: Path, identity: store.CheckpointIdentity, db: Path, sequence: int = 0) -> Path:
    return store.write_checkpoint(root, cursor(sequence), identity, db, b"sampler-state", b"rng-state")


def assert_code(code: str, action: Callable[[], object]) -> None:
    with pytest.raises(Stage1ClaimError) as raised:
        _ = action()
    assert raised.value.code == code


def tree_bytes(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def resign(root: Path, checkpoint: Path, component: str | None = None) -> None:
    manifest = _json_object((checkpoint / "manifest.json").read_text())
    if component is not None:
        data = (checkpoint / component).read_bytes()
        entries = manifest["components"]
        assert isinstance(entries, list)
        for entry in entries:
            assert isinstance(entry, dict)
            if entry["name"] == component:
                entry["sha256"] = "sha256:" + hashlib.sha256(data).hexdigest()
                entry["size"] = len(data)
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    _ = (checkpoint / "manifest.json").write_bytes(encoded)
    latest = _json_object((root / "LATEST").read_text())
    latest["manifest_sha256"] = stage1_contract_payload_sha256(manifest)
    _ = (root / "LATEST").write_text(json.dumps(latest))


@pytest.mark.parametrize("kind", list(store.CheckpointKind))
def test_every_kind_round_trip(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path,
    kind: store.CheckpointKind,
) -> None:
    expected = cursor(0, kind)
    checkpoint = store.write_checkpoint(
        tmp_path, expected, identity, working_db, b"sampler-state", b"rng-state",
        {"final/predictions.bin": b"predictions"},
    )
    loaded = store.read_latest(tmp_path, identity)
    assert loaded is not None
    assert loaded.path == checkpoint
    assert loaded.cursor == expected
    assert loaded.identity == identity
    assert store.Cursor.from_json(expected.to_json()) == expected
    assert (loaded.path / "sampler.pkl").read_bytes() == b"sampler-state"
    assert (loaded.path / "rng.pkl").read_bytes() == b"rng-state"
    assert (loaded.path / "final/predictions.bin").read_bytes() == b"predictions"


def test_cursor_new_driver_fields_round_trip() -> None:
    expected = replace(
        cursor(0, store.CheckpointKind.HPO_DONE),
        terminal_trial_numbers=[0, 2, 4],
        best_trial_number=4,
        best_params={"model": {"width": 64, "dropout": 0.25}, "seed": 42},
        best_value=0.875,
    )

    assert store.Cursor.from_json(expected.to_json()) == expected


def test_hpo_done_store_round_trip_preserves_best_trial(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path,
) -> None:
    expected = replace(
        cursor(0, store.CheckpointKind.HPO_DONE),
        best_trial_number=7,
        best_params={"optimizer": {"lr": 0.001, "weight_decay": 0.01}},
        best_value=0.92,
    )

    _ = store.write_checkpoint(tmp_path, expected, identity, working_db, b"sampler-state", b"rng-state")
    loaded = store.read_latest(tmp_path, identity)

    assert loaded is not None
    assert loaded.cursor.best_trial_number == 7
    assert loaded.cursor.best_params == {"optimizer": {"lr": 0.001, "weight_decay": 0.01}}
    assert loaded.cursor.best_value == 0.92


def test_trial_done_round_trip_preserves_terminal_trial_numbers() -> None:
    expected = replace(
        cursor(0, store.CheckpointKind.TRIAL_DONE), terminal_trial_numbers=[0, 1, 3],
    )

    assert store.Cursor.from_json(expected.to_json()) == expected


@pytest.mark.parametrize(("field", "value"), [
    ("best_params", {"nested": {"choice": [1, 2]}}),
    ("best_params", None),
    ("best_value", 0.25),
    ("best_value", None),
    ("best_trial_number", 3),
    ("best_trial_number", None),
])
def test_cursor_new_optional_fields_accept_valid_values(field: str, value: JsonValue) -> None:
    expected = replace(cursor(0), **{field: value})

    assert store.Cursor.from_json(expected.to_json()) == expected


@pytest.mark.parametrize("damage", ["unknown_new_schema_key", "missing_new_schema_key"])
def test_cursor_new_schema_keys_remain_strict(damage: str) -> None:
    data = cursor(0).to_json()
    if damage == "unknown_new_schema_key":
        data["unexpected"] = None
    else:
        del data["best_value"]

    assert_code("checkpoint_corrupt", lambda: store.Cursor.from_json(data))


@pytest.mark.parametrize(("field", "value"), [
    ("terminal_trial_numbers", "0"),
    ("terminal_trial_numbers", ["0"]),
    ("terminal_trial_numbers", None),
    ("best_value", "0.5"),
    ("best_params", ["not", "an", "object"]),
    ("best_trial_number", 1.5),
])
def test_cursor_new_fields_reject_malformed_values(field: str, value: JsonValue) -> None:
    data = cursor(0).to_json()
    data[field] = value

    assert_code("checkpoint_corrupt", lambda: store.Cursor.from_json(data))


def test_old_15_field_cursor_is_rejected_as_malformed() -> None:
    data = cursor(0).to_json()
    for field in ("terminal_trial_numbers", "best_trial_number", "best_params", "best_value"):
        del data[field]

    assert_code("checkpoint_corrupt", lambda: store.Cursor.from_json(data))


def test_snapshot_open_wal_connection(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path,
) -> None:
    with closing(sqlite3.connect(working_db)) as source:
        _ = source.execute("PRAGMA journal_mode=WAL")
        _ = source.execute("INSERT INTO trials VALUES (1, 'COMPLETE')")
        source.commit()
        checkpoint = write(tmp_path, identity, working_db)
        with closing(sqlite3.connect(checkpoint / "study.db")) as snapshot:
            assert snapshot.execute("PRAGMA integrity_check").fetchone() == ("ok",)
            assert snapshot.execute("SELECT number FROM trials ORDER BY number").fetchall() == [(0,), (1,)]


@pytest.mark.parametrize("hook,expected,orphan", [
    ("temp_files_written", 0, "000001.tmp"),
    ("temp_dir_fsynced", 0, "000001.tmp"),
    ("rename_done", 0, "000001"),
    ("latest_replaced", 1, "000001"),
])
def test_crash_commit_point(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path,
    monkeypatch: pytest.MonkeyPatch, hook: str, expected: int, orphan: str,
) -> None:
    _ = write(tmp_path, identity, working_db)
    interruption = KeyboardInterrupt(hook)

    def crash(step: str) -> None:
        if step == hook:
            raise interruption

    monkeypatch.setattr(store, "_after_step", crash)
    with pytest.raises(KeyboardInterrupt) as raised:
        _ = write(tmp_path, identity, working_db, 1)
    assert raised.value is interruption
    orphan_path = tmp_path / "checkpoints" / orphan
    before = tree_bytes(orphan_path)
    assert before
    loaded = store.read_latest(tmp_path, identity)
    assert loaded is not None and loaded.cursor.sequence == expected
    assert orphan_path.is_dir()
    assert tree_bytes(orphan_path) == before


def test_repeated_interruptions_never_adopt_orphans(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = write(tmp_path, identity, working_db)
    for sequence, hook in [(1, "temp_files_written"), (2, "rename_done")]:
        def crash(step: str, hook: str = hook) -> None:
            if step == hook:
                raise KeyboardInterrupt(step)
        monkeypatch.setattr(store, "_after_step", crash)
        with pytest.raises(KeyboardInterrupt):
            _ = write(tmp_path, identity, working_db, sequence)
        loaded = store.read_latest(tmp_path, identity)
        assert loaded is not None and loaded.cursor.sequence == 0
    assert (tmp_path / "checkpoints/000001.tmp").is_dir()
    assert (tmp_path / "checkpoints/000002").is_dir()
    (tmp_path / "LATEST").unlink()
    assert store.read_latest(tmp_path, identity) is None


@pytest.mark.parametrize("damage", ["byte", "truncate", "missing"])
def test_component_corruption_never_falls_back(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path, damage: str,
) -> None:
    _ = write(tmp_path, identity, working_db)
    checkpoint = write(tmp_path, identity, working_db, 1)
    target = checkpoint / "sampler.pkl"
    if damage == "missing":
        target.unlink()
    else:
        data = target.read_bytes()
        _ = target.write_bytes(bytes([data[0] ^ 1]) + data[1:] if damage == "byte" else data[:3])
    assert_code("checkpoint_corrupt", lambda: store.read_latest(tmp_path, identity))


@pytest.mark.parametrize("field", ["source_tree", "optuna_version"])
def test_identity_mismatch(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path, field: str,
) -> None:
    _ = write(tmp_path, identity, working_db)
    assert_code("checkpoint_identity", lambda: store.read_latest(tmp_path, replace(identity, **{field: "different"})))


def test_no_latest(tmp_path: Path, identity: store.CheckpointIdentity) -> None:
    assert store.read_latest(tmp_path, identity) is None


def test_latest_missing_directory(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path,
) -> None:
    checkpoint = write(tmp_path, identity, working_db)
    _ = checkpoint.rename(checkpoint.with_name("unreferenced"))
    assert_code("checkpoint_corrupt", lambda: store.read_latest(tmp_path, identity))


def test_restore_discards_stale_running_row(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path,
) -> None:
    _ = write(tmp_path, identity, working_db)
    with closing(sqlite3.connect(working_db)) as connection:
        _ = connection.execute("INSERT INTO trials VALUES (1, 'RUNNING')")
        connection.commit()
        assert connection.execute("SELECT COUNT(*) FROM trials WHERE state='RUNNING'").fetchone() == (1,)
    loaded = store.read_latest(tmp_path, identity)
    assert loaded is not None
    store.restore_working_db(loaded, working_db)
    with closing(sqlite3.connect(working_db)) as connection:
        assert connection.execute("SELECT * FROM trials").fetchall() == [(0, "COMPLETE")]
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)


@pytest.mark.parametrize("previous", [False, True])
def test_storage_guard(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path,
    monkeypatch: pytest.MonkeyPatch, previous: bool,
) -> None:
    size = 0
    if previous:
        checkpoint = write(tmp_path, identity, working_db)
        size = sum(len(data) for data in tree_bytes(checkpoint).values())
    required = 2 * size + 64 * 1024 * 1024

    def low_space(_path: Path) -> SimpleNamespace:
        return SimpleNamespace(f_bavail=required - 1, f_frsize=1)

    monkeypatch.setattr(os, "statvfs", low_space)
    assert_code("checkpoint_storage", lambda: write(tmp_path, identity, working_db, 1))
    assert not (tmp_path / "checkpoints/000001.tmp").exists()


@pytest.mark.parametrize("damage", ["invalid_manifest", "invalid_latest", "negative_sequence", "unknown_cursor_key", "missing_cursor_key", "manifest_sequence", "duplicate_component", "missing_required_component", "unsafe_component", "invalid_identity"])
def test_malformed_input_typed_errors(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path, damage: str,
) -> None:
    checkpoint = write(tmp_path, identity, working_db)
    if damage == "invalid_manifest":
        _ = (checkpoint / "manifest.json").write_bytes(b"{broken")
    elif damage == "invalid_latest":
        _ = (tmp_path / "LATEST").write_bytes(b"{broken")
    elif damage == "negative_sequence":
        data = _json_object((tmp_path / "LATEST").read_text())
        data["sequence"] = -1
        _ = (tmp_path / "LATEST").write_text(json.dumps(data))
    elif damage in {"unknown_cursor_key", "missing_cursor_key"}:
        data = _json_object((checkpoint / "cursor.json").read_text())
        if damage == "unknown_cursor_key":
            data["surprise"] = True
        else:
            del data["next_fold"]
        _ = (checkpoint / "cursor.json").write_text(json.dumps(data))
        resign(tmp_path, checkpoint, "cursor.json")
    else:
        data = _json_object((checkpoint / "manifest.json").read_text())
        entries = data["components"]
        assert isinstance(entries, list)
        first = entries[0]
        assert isinstance(first, dict)
        if damage == "manifest_sequence":
            data["sequence"] = 1
        elif damage == "duplicate_component":
            entries.append(first)
        elif damage == "missing_required_component":
            data["components"] = [c for c in entries if isinstance(c, dict) and c["name"] != "rng.pkl"]
        elif damage == "unsafe_component":
            first["name"] = "../working.db"
        else:
            stored_identity = data["identity"]
            assert isinstance(stored_identity, dict)
            stored_identity["cuda_device_count"] = -1
        _ = (checkpoint / "manifest.json").write_text(json.dumps(data))
        resign(tmp_path, checkpoint)
    assert_code("checkpoint_corrupt", lambda: store.read_latest(tmp_path, identity))


@pytest.mark.parametrize("damage", ["unknown", "missing", "negative", "boolean", "kind"])
def test_cursor_strict_schema(damage: str) -> None:
    data = cursor(0).to_json()
    if damage == "unknown":
        data["extra"] = None
    elif damage == "missing":
        del data["trial_id"]
    elif damage == "negative":
        data["sequence"] = -1
    elif damage == "boolean":
        data["sequence"] = True
    else:
        data["kind"] = "NOT_A_KIND"
    assert_code("checkpoint_corrupt", lambda: store.Cursor.from_json(data))


@pytest.mark.parametrize("name", ["../outside", "/absolute", "cursor.json", "manifest.json", "study.db", "sampler.pkl", "rng.pkl"])
def test_extra_cannot_escape_or_overwrite(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path, name: str,
) -> None:
    assert_code("checkpoint_corrupt", lambda: store.write_checkpoint(tmp_path, cursor(0), identity, working_db, b"s", b"r", {name: b"bad"}))
    assert store.read_latest(tmp_path, identity) is None


def test_missing_source_is_typed(tmp_path: Path, identity: store.CheckpointIdentity) -> None:
    assert_code("checkpoint_missing", lambda: write(tmp_path, identity, tmp_path / "missing.db"))
    assert not (tmp_path / "missing.db").exists()


def test_every_file_and_directory_fsynced_before_publication(
    tmp_path: Path, identity: store.CheckpointIdentity, working_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_fsync = os.fsync
    synced: list[Path] = []

    def fsync(fd: int) -> None:
        synced.append(Path(os.readlink(f"/proc/self/fd/{fd}")))
        real_fsync(fd)

    def check(step: str) -> None:
        if step == "temp_dir_fsynced":
            temporary = tmp_path / "checkpoints/000000.tmp"
            assert set(temporary.rglob("*")) | {temporary} <= set(synced)
        elif step == "latest_replaced":
            assert tmp_path / "checkpoints" in synced
            assert any(path.name.startswith(".LATEST.") for path in synced)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(store, "_after_step", check)
    _ = store.write_checkpoint(tmp_path, cursor(0), identity, working_db, b"s", b"r", {"nested/extra.bin": b"e"})
    assert synced[-1] == tmp_path
