"""Immutable Stage-1 snapshots; LATEST is the sole checkpoint commit point.

Callers hold the campaign writer lease and quiesce database writers before writing
or restoring. Interrupted generations are deliberately retained, never adopted or
removed. Sampler and RNG payloads are opaque bytes: this module never unpickles.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sqlite3
import tempfile
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field, fields
from enum import Enum
from pathlib import Path
from typing import Protocol

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue
from offshore_dl.training.stage1_contract_primitives import (
    Stage1ClaimError,
    stage1_contract_payload_sha256,
)

_SCHEMA = "offshore_dl.stage1_checkpoint"
_REQUIRED_COMPONENTS = {"study.db", "sampler.pkl", "rng.pkl", "cursor.json"}


class CheckpointKind(str, Enum):
    TRIAL_DONE = "TRIAL_DONE"
    FOLD_DONE = "FOLD_DONE"
    HPO_DONE = "HPO_DONE"
    FINAL_CV_FOLD_DONE = "FINAL_CV_FOLD_DONE"
    FINAL_FIT_DONE = "FINAL_FIT_DONE"
    PREDICTED = "PREDICTED"
    PUBLISHED = "PUBLISHED"


def _corrupt(detail: str) -> Stage1ClaimError:
    return Stage1ClaimError("checkpoint_corrupt", detail)


def _object(value: JsonValue) -> JsonObject:
    if not isinstance(value, dict):
        raise _corrupt("Expected a JSON object")
    return value


def _keys(value: JsonObject, expected: set[str]) -> None:
    if set(value) != expected:
        raise _corrupt("Unknown or missing JSON keys")


def _string(value: JsonValue) -> str:
    if not isinstance(value, str):
        raise _corrupt("Expected a string")
    return value


def _integer(value: JsonValue) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise _corrupt("Expected a nonnegative integer")
    return value


def _optional_integer(value: JsonValue) -> int | None:
    return None if value is None else _integer(value)


def _optional_string(value: JsonValue) -> str | None:
    return None if value is None else _string(value)


def _optional_object(value: JsonValue) -> JsonObject | None:
    return None if value is None else _object(value)


def _optional_float(value: JsonValue) -> float | None:
    if value is None:
        return None
    if not isinstance(value, float) or not math.isfinite(value):
        raise _corrupt("Expected a finite float")
    return value


def _boolean(value: JsonValue) -> bool:
    if not isinstance(value, bool):
        raise _corrupt("Expected a boolean")
    return value


def _list(value: JsonValue) -> list[JsonValue]:
    if not isinstance(value, list):
        raise _corrupt("Expected a list")
    return value


def _kind(value: JsonValue) -> CheckpointKind:
    try:
        return CheckpointKind(_string(value))
    except ValueError as error:
        raise _corrupt("Unknown checkpoint kind") from error


@dataclass(frozen=True)
class Cursor:
    kind: CheckpointKind
    sequence: int
    trial_number: int | None
    trial_id: int | None
    next_fold: int
    completed_fold_results: list[JsonObject]
    best_epochs: list[int]
    final_next_fold: int
    final_fold_results: list[JsonObject]
    final_fit_done: bool
    prediction_ref: str | None
    publication_ref: str | None
    segment_id: str
    scheduler_job_id: str
    spent_seconds: int
    terminal_trial_numbers: list[int] = field(default_factory=list)
    best_trial_number: int | None = None
    best_params: JsonObject | None = None
    best_value: float | None = None

    def to_json(self) -> JsonObject:
        return {
            "kind": self.kind.value,
            "sequence": self.sequence,
            "trial_number": self.trial_number,
            "trial_id": self.trial_id,
            "next_fold": self.next_fold,
            "completed_fold_results": [dict(result) for result in self.completed_fold_results],
            "best_epochs": [epoch for epoch in self.best_epochs],
            "final_next_fold": self.final_next_fold,
            "final_fold_results": [dict(result) for result in self.final_fold_results],
            "final_fit_done": self.final_fit_done,
            "prediction_ref": self.prediction_ref,
            "publication_ref": self.publication_ref,
            "segment_id": self.segment_id,
            "scheduler_job_id": self.scheduler_job_id,
            "spent_seconds": self.spent_seconds,
            "terminal_trial_numbers": [number for number in self.terminal_trial_numbers],
            "best_trial_number": self.best_trial_number,
            "best_params": None if self.best_params is None else dict(self.best_params),
            "best_value": self.best_value,
        }

    @classmethod
    def from_json(cls, payload: JsonObject) -> Cursor:
        data = _object(payload)
        _keys(data, {field.name for field in fields(cls)})
        return cls(
            kind=_kind(data["kind"]),
            sequence=_integer(data["sequence"]),
            trial_number=_optional_integer(data["trial_number"]),
            trial_id=_optional_integer(data["trial_id"]),
            next_fold=_integer(data["next_fold"]),
            completed_fold_results=[_object(item) for item in _list(data["completed_fold_results"])],
            best_epochs=[_integer(item) for item in _list(data["best_epochs"])],
            final_next_fold=_integer(data["final_next_fold"]),
            final_fold_results=[_object(item) for item in _list(data["final_fold_results"])],
            final_fit_done=_boolean(data["final_fit_done"]),
            prediction_ref=_optional_string(data["prediction_ref"]),
            publication_ref=_optional_string(data["publication_ref"]),
            segment_id=_string(data["segment_id"]),
            scheduler_job_id=_string(data["scheduler_job_id"]),
            spent_seconds=_integer(data["spent_seconds"]),
            terminal_trial_numbers=[_integer(item) for item in _list(data["terminal_trial_numbers"])],
            best_trial_number=_optional_integer(data["best_trial_number"]),
            best_params=_optional_object(data["best_params"]),
            best_value=_optional_float(data["best_value"]),
        )


@dataclass(frozen=True)
class CheckpointIdentity:
    source_commit: str
    source_tree: str
    config_sha256: str
    search_space_sha256: str
    study_name: str
    optuna_version: str
    torch_version: str
    python_version: str
    cuda_device_count: int

    def to_json(self) -> JsonObject:
        return {
            "source_commit": self.source_commit,
            "source_tree": self.source_tree,
            "config_sha256": self.config_sha256,
            "search_space_sha256": self.search_space_sha256,
            "study_name": self.study_name,
            "optuna_version": self.optuna_version,
            "torch_version": self.torch_version,
            "python_version": self.python_version,
            "cuda_device_count": self.cuda_device_count,
        }

    @classmethod
    def from_json(cls, payload: JsonObject) -> CheckpointIdentity:
        _keys(payload, {field.name for field in fields(cls)})
        return cls(
            source_commit=_string(payload["source_commit"]),
            source_tree=_string(payload["source_tree"]),
            config_sha256=_string(payload["config_sha256"]),
            search_space_sha256=_string(payload["search_space_sha256"]),
            study_name=_string(payload["study_name"]),
            optuna_version=_string(payload["optuna_version"]),
            torch_version=_string(payload["torch_version"]),
            python_version=_string(payload["python_version"]),
            cuda_device_count=_integer(payload["cuda_device_count"]),
        )


@dataclass(frozen=True)
class LoadedCheckpoint:
    path: Path
    cursor: Cursor
    identity: CheckpointIdentity
    manifest: JsonObject


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _after_step(hook_name: str) -> None:
    """Crash-injection seam; hooks must not run in production."""
    del hook_name


class _JsonLoader(Protocol):
    def __call__(
        self, document: bytes, /, *,
        object_pairs_hook: Callable[[list[tuple[str, JsonValue]]], JsonObject],
        parse_constant: Callable[[str], None],
    ) -> JsonValue: ...


_json_loader: _JsonLoader = json.loads


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> JsonObject:
    result: JsonObject = {}
    for key, value in pairs:
        if key in result:
            raise _corrupt("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise _corrupt(f"Nonfinite JSON constant: {value}")


def _decode(data: bytes) -> JsonObject:
    try:
        return _object(_json_loader(data, object_pairs_hook=_unique_object, parse_constant=_reject_constant))
    except (ValueError, UnicodeError, RecursionError) as error:
        raise _corrupt("Invalid checkpoint JSON") from error


def _encode(payload: JsonObject) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _digest(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def _component_name(value: JsonValue) -> str:
    name = _string(value)
    path = Path(name)
    if not name or path.is_absolute() or ".." in path.parts or path.as_posix() != name or name == ".":
        raise _corrupt("Component name must be a normalized relative file path")
    return name


def _file_metadata(path: Path, name: str) -> JsonObject:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        size = os.fstat(stream.fileno()).st_size
    return {"name": name, "sha256": f"sha256:{digest}", "size": size}


def read_latest(root: Path, identity: CheckpointIdentity) -> LoadedCheckpoint | None:
    """Verify only LATEST's target; a corrupt target never triggers fallback."""
    try:
        latest_bytes = (root / "LATEST").read_bytes()
    except FileNotFoundError:
        # A dangling pointer is corruption, not a fresh campaign.
        if (root / "LATEST").is_symlink():
            raise _corrupt("LATEST is a dangling symlink") from None
        return None
    except OSError as error:
        raise _corrupt("Cannot read LATEST") from error
    try:
        latest = _decode(latest_bytes)
        _keys(latest, {"sequence", "kind", "manifest_sha256"})
        sequence = _integer(latest["sequence"])
        kind = _kind(latest["kind"])
        checkpoint = root / "checkpoints" / f"{sequence:06d}"
        if checkpoint.is_symlink() or not checkpoint.is_dir():
            raise _corrupt("Referenced checkpoint directory is missing or invalid")
        manifest_path = checkpoint / "manifest.json"
        if manifest_path.is_symlink():
            raise _corrupt("Manifest must be a regular file")
        manifest_bytes = manifest_path.read_bytes()
        if _digest(manifest_bytes) != _string(latest["manifest_sha256"]):
            raise _corrupt("Manifest digest mismatch")
        manifest = _decode(manifest_bytes)
        _keys(manifest, {"schema", "schema_version", "sequence", "kind", "identity", "components"})
        if manifest["schema"] != _SCHEMA or _integer(manifest["schema_version"]) != 1:
            raise _corrupt("Unsupported checkpoint schema")
        if _integer(manifest["sequence"]) != sequence or _kind(manifest["kind"]) != kind:
            raise _corrupt("Manifest and LATEST disagree")
        stored_identity = CheckpointIdentity.from_json(_object(manifest["identity"]))
        names: set[str] = set()
        for value in _list(manifest["components"]):
            component = _object(value)
            _keys(component, {"name", "sha256", "size"})
            name = _component_name(component["name"])
            if name in names or name == "manifest.json":
                raise _corrupt("Duplicate or reserved component name")
            names.add(name)
            target = checkpoint / name
            if any(part.is_symlink() for part in (target, *target.parents) if part != root):
                raise _corrupt("Components must not traverse symlinks")
            if not target.is_file():
                raise _corrupt("Component must be a regular file")
            actual = _file_metadata(target, name)
            if actual["size"] != _integer(component["size"]) or actual["sha256"] != _string(component["sha256"]):
                raise _corrupt(f"Component mismatch: {name}")
        if not _REQUIRED_COMPONENTS <= names:
            raise _corrupt("Required checkpoint component is missing")
        cursor = Cursor.from_json(_decode((checkpoint / "cursor.json").read_bytes()))
        if cursor.sequence != sequence or cursor.kind != kind:
            raise _corrupt("Cursor and LATEST disagree")
        if stored_identity != identity:
            from offshore_dl.finalization_repair import (
                FinalizationRepairError,
                load_finalization_repair,
            )

            try:
                repair = load_finalization_repair(root)
                allowed = repair is not None and repair.allows_identity_transition(
                    stored_identity.to_json(), identity.to_json(), latest
                )
            except FinalizationRepairError as error:
                raise Stage1ClaimError("checkpoint_identity", str(error)) from error
            if not allowed:
                raise Stage1ClaimError("checkpoint_identity", "Checkpoint identity differs from this invocation")
        return LoadedCheckpoint(checkpoint, cursor, stored_identity, manifest)
    except OSError as error:
        raise _corrupt("Cannot read referenced checkpoint") from error


def write_checkpoint(
    root: Path,
    cursor: Cursor,
    identity: CheckpointIdentity,
    working_db: Path,
    sampler_bytes: bytes,
    rng_bytes: bytes,
    extra: dict[str, bytes] | None = None,
) -> Path:
    """Publish a quiescent snapshot without altering any earlier generation.

    Root must already exist. Sequence names are immutable: an existing orphan
    causes a collision rather than being overwritten. The caller chooses an
    unused sequence while resuming solely from the cursor committed by LATEST.
    """
    try:
        space = os.statvfs(root)
    except FileNotFoundError as error:
        raise Stage1ClaimError("checkpoint_missing", "Campaign root does not exist") from error
    previous = read_latest(root, identity)
    previous_size = 0 if previous is None else sum(
        path.stat().st_size for path in previous.path.rglob("*") if path.is_file()
    )
    if space.f_bavail * space.f_frsize < 2 * previous_size + 64 * 1024 * 1024:
        raise Stage1ClaimError("checkpoint_storage", "Insufficient free space for checkpoint")
    _ = Cursor.from_json(cursor.to_json())
    if previous is not None and cursor.sequence <= previous.cursor.sequence:
        raise _corrupt("Checkpoint sequence must increase")
    extras = {} if extra is None else extra
    for name in extras:
        _ = _component_name(name)
        if name.split("/")[0] in _REQUIRED_COMPONENTS | {"manifest.json"}:
            raise _corrupt("Extra component would overwrite a reserved component")
    if not working_db.is_file():
        raise Stage1ClaimError("checkpoint_missing", "Working database does not exist")
    parent = root / "checkpoints"
    parent.mkdir(exist_ok=True)
    _fsync_directory(root)
    temporary = parent / f"{cursor.sequence:06d}.tmp"
    destination = parent / f"{cursor.sequence:06d}"
    if destination.exists():
        raise _corrupt("Checkpoint sequence already exists")
    temporary.mkdir()
    # Read-only opening cannot silently create an empty source database.
    with (
        closing(sqlite3.connect(f"{working_db.resolve().as_uri()}?mode=ro", uri=True)) as source,
        closing(sqlite3.connect(temporary / "study.db")) as snapshot,
    ):
        source.backup(snapshot)
    payloads = {"sampler.pkl": sampler_bytes, "rng.pkl": rng_bytes,
                "cursor.json": _encode(cursor.to_json()), **extras}
    for name, data in payloads.items():
        path = temporary / name
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_bytes(data)
    components: list[JsonValue] = [
        _file_metadata(temporary / name, name)
        for name in sorted(_REQUIRED_COMPONENTS | set(extras))
    ]
    manifest: JsonObject = {
        "schema": _SCHEMA, "schema_version": 1, "sequence": cursor.sequence,
        "kind": cursor.kind.value, "identity": identity.to_json(), "components": components,
    }
    _ = (temporary / "manifest.json").write_bytes(_encode(manifest))
    _after_step("temp_files_written")
    for path in temporary.rglob("*"):
        if path.is_file():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
    directories = [path for path in temporary.rglob("*") if path.is_dir()]
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        _fsync_directory(directory)
    _fsync_directory(temporary)
    _after_step("temp_dir_fsynced")
    os.rename(temporary, destination)
    _after_step("rename_done")
    _fsync_directory(parent)
    latest: JsonObject = {"sequence": cursor.sequence, "kind": cursor.kind.value,
                          "manifest_sha256": stage1_contract_payload_sha256(manifest)}
    with tempfile.NamedTemporaryFile(dir=root, prefix=".LATEST.", suffix=".tmp", delete=False) as stream:
        latest_temporary = Path(stream.name)
        _ = stream.write(_encode(latest))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(latest_temporary, root / "LATEST")
    # Once replaced, even an exception must NOT roll this commit back.
    _after_step("latest_replaced")
    _fsync_directory(root)
    return destination


def restore_working_db(loaded: LoadedCheckpoint, working_db: Path) -> None:
    """Replace, never merge, a working DB; callers must close all DB handles."""
    source = loaded.path / "study.db"
    if not source.is_file():
        raise Stage1ClaimError("checkpoint_missing", "Snapshot database is missing")
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=working_db.parent, prefix=f".{working_db.name}.",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            with source.open("rb") as snapshot:
                shutil.copyfileobj(snapshot, stream)
            stream.flush()
            os.fsync(stream.fileno())
        # A killed SQLite writer may have left sidecars containing stale pages.
        # With all handles closed, none belongs to the restored database.
        for suffix in ("-wal", "-shm", "-journal"):
            working_db.with_name(working_db.name + suffix).unlink(missing_ok=True)
        os.replace(temporary, working_db)
        _fsync_directory(working_db.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _main() -> int:
    """Read-only batch startup verification; a missing LATEST is not success."""
    import argparse

    class VerifyArguments(argparse.Namespace):
        verify: Path = Path('.')
        identity_json: str = ''

    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument('--verify', type=Path, required=True)
    _ = parser.add_argument('--identity-json', required=True)
    args = VerifyArguments()
    _ = parser.parse_args(namespace=args)
    try:
        identity = CheckpointIdentity.from_json(_decode(args.identity_json.encode()))
        loaded = read_latest(args.verify, identity)
        if loaded is None:
            raise Stage1ClaimError('checkpoint_missing', 'LATEST is required for verification')
    except (Stage1ClaimError, OSError) as error:
        print(f'STAGE1_LATEST_GATE=failed\n{error}')
        return 4
    print('STAGE1_LATEST_GATE=passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(_main())
