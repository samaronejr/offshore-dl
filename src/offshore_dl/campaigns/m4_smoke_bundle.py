from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath


class SmokeEntrypointError(Exception):
    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code


CORE_HASH_MANIFEST_SCHEMA = "offshore_dl.functional_smoke_core_hash_manifest"
CORE_HASH_MANIFEST_SCHEMA_VERSION = 1
_CORE_FIXED_RELPATHS = frozenset(
    {
        "logs/execution.jsonl",
        "metadata/environment.json",
        "receipts/execution.json",
    }
)
_CORE_EXCLUDED_RELPATHS = frozenset(
    {
        "core-hash-manifest.json",
        "receipts/validator.json",
        "receipts/smoke-validator-detail.json",
        "receipts/attestation.json",
    }
)


def _canonical_json_bytes(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _normalize_bundle_relpath(value: object, *, context: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\x00" in value
        or "\\" in value
    ):
        raise SmokeEntrypointError("smoke_bundle_refused", f"{context} is invalid")
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or relative.as_posix() != value
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise SmokeEntrypointError("smoke_bundle_refused", f"{context} is invalid")
    return relative.as_posix()


def smoke_bundle_layout(artifact_relpath: str, checkpoint_name: str) -> dict[str, str]:
    artifact = _normalize_bundle_relpath(
        artifact_relpath, context="artifact relative path"
    )
    if artifact.startswith("artifacts/"):
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "artifact relative path repeats artifacts/"
        )
    if checkpoint_name not in {"model.pt", "model.joblib"}:
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "checkpoint name is unsupported"
        )
    result = f"artifacts/{artifact}"
    checkpoint = f"artifacts/{checkpoint_name}"
    if result == checkpoint:
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "result and checkpoint paths collide"
        )
    return {
        "result": result,
        "checkpoint": checkpoint,
        "execution_log": "logs/execution.jsonl",
        "environment": "metadata/environment.json",
        "execution_receipt": "receipts/execution.json",
        "validator_receipt": "receipts/validator.json",
        "attestation": "receipts/attestation.json",
        "core_manifest": "core-hash-manifest.json",
    }


def _expected_core_relpaths(layout: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(
        layout[key]
        for key in (
            "result",
            "checkpoint",
            "execution_log",
            "environment",
            "execution_receipt",
        )
    )


def write_smoke_bundle_records(
    attempt_root: Path,
    *,
    execution_record: Mapping[str, object],
    environment_record: Mapping[str, object],
) -> tuple[Path, Path]:
    if not execution_record or not environment_record:
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "bundle records must be nonempty"
        )
    root = attempt_root.resolve(strict=False)
    log_path = root / "logs" / "execution.jsonl"
    environment_path = root / "metadata" / "environment.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    environment_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_bytes(_canonical_json_bytes(dict(execution_record)))
    environment_path.write_bytes(_canonical_json_bytes(dict(environment_record)))
    return log_path, environment_path


def _validate_core_relpaths(core_relpaths: Sequence[str]) -> tuple[str, ...]:
    if isinstance(core_relpaths, (str, bytes)):
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "core paths must be a sequence"
        )
    normalized = tuple(
        _normalize_bundle_relpath(path, context="core path") for path in core_relpaths
    )
    if len(normalized) != len(set(normalized)):
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "core paths contain duplicates"
        )
    supplied = set(normalized)
    excluded = supplied & _CORE_EXCLUDED_RELPATHS
    if excluded:
        raise SmokeEntrypointError(
            "smoke_bundle_refused",
            "core paths contain excluded entries: " + ",".join(sorted(excluded)),
        )
    if not _CORE_FIXED_RELPATHS.issubset(supplied):
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "core paths omit required entries"
        )
    artifact_paths = supplied - _CORE_FIXED_RELPATHS
    checkpoints = artifact_paths & {
        "artifacts/model.pt",
        "artifacts/model.joblib",
    }
    result_paths = artifact_paths - checkpoints
    result_path = next(iter(result_paths), None)
    if (
        len(normalized) != 5
        or len(checkpoints) != 1
        or len(result_paths) != 1
        or result_path is None
        or not result_path.startswith("artifacts/")
        or not result_path.endswith(".json")
    ):
        raise SmokeEntrypointError(
            "smoke_bundle_refused", "core paths contain unsupported entries"
        )
    return normalized


def write_core_hash_manifest(
    attempt_root: Path, core_relpaths: Sequence[str]
) -> Path:
    root = attempt_root.resolve(strict=False)
    relpaths = _validate_core_relpaths(core_relpaths)
    files: dict[str, dict[str, object]] = {}
    for relpath in sorted(relpaths):
        relative = PurePosixPath(relpath)
        path = (root / Path(*relative.parts)).resolve(strict=False)
        if not path.is_relative_to(root):
            raise SmokeEntrypointError(
                "smoke_bundle_refused", f"core path escapes attempt root: {relpath}"
            )
        try:
            content = path.read_bytes()
        except OSError as error:
            raise SmokeEntrypointError(
                "smoke_bundle_refused", f"core path is absent: {relpath}"
            ) from error
        if not content:
            raise SmokeEntrypointError(
                "smoke_bundle_refused", f"core path is empty: {relpath}"
            )
        files[relpath] = {
            "sha256": "sha256:" + hashlib.sha256(content).hexdigest(),
            "byte_count": len(content),
        }
    payload = {
        "schema": CORE_HASH_MANIFEST_SCHEMA,
        "schema_version": CORE_HASH_MANIFEST_SCHEMA_VERSION,
        "artifact_purpose": "functional_smoke_test_only",
        "claim_eligible": False,
        "claim_grade": False,
        "files": files,
    }
    manifest_path = root / "core-hash-manifest.json"
    manifest_path.write_bytes(_canonical_json_bytes(payload))
    return manifest_path


def finalize_smoke_bundle(
    attempt_root: Path,
    *,
    artifact_relpath: str,
    checkpoint_name: str,
    finish_and_validate_receipt: Callable[[], object],
) -> Path:
    layout = smoke_bundle_layout(artifact_relpath, checkpoint_name)
    finish_and_validate_receipt()
    return write_core_hash_manifest(attempt_root, _expected_core_relpaths(layout))


__all__ = [
    "CORE_HASH_MANIFEST_SCHEMA",
    "CORE_HASH_MANIFEST_SCHEMA_VERSION",
    "SmokeEntrypointError",
    "finalize_smoke_bundle",
    "smoke_bundle_layout",
    "write_core_hash_manifest",
    "write_smoke_bundle_records",
]
