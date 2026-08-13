from __future__ import annotations

import hashlib
import json
import os
import secrets
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Never, Protocol

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    PREDICTION_ARTIFACT_SCHEMA_VERSION,
    EnsembleEvaluation,
    OrdinaryThreeWPredictionEvidence,
    PredictionArtifactReceipt,
    PredictionContractError,
    ThreeWBenchmarkWitness,
    fail_contract,
)
from offshore_dl.evaluation.three_w_wire_parse import parse_prediction_evidence
from offshore_dl.evaluation.three_w_wire_payload import (
    canonical_file_bytes,
    evaluation_payload,
    prediction_evidence_payload,
    witness_payload,
)
from offshore_dl.evaluation.three_w_witness_codec import parse_benchmark_witness


class _StrictJsonLoader(Protocol):
    def __call__(
        self,
        document: str,
        /,
        *,
        parse_constant: Callable[[str], Never],
        object_pairs_hook: Callable[[list[tuple[str, JsonValue]]], JsonObject],
    ) -> JsonValue: ...


_strict_json_loader: _StrictJsonLoader = json.loads


def _reject_constant(constant: str) -> Never:
    fail_contract("json_constant", "document", constant)


def resolve_relative(root: Path, raw_path: str, field: str) -> Path:
    relative = PurePosixPath(raw_path)
    if (
        not raw_path
        or relative.is_absolute()
        or ".." in relative.parts
        or "\\" in raw_path
        or relative.as_posix() != raw_path
    ):
        fail_contract("path", field, raw_path)
    resolved_root = root.resolve()
    candidate = resolved_root
    for part in relative.parts:
        candidate = candidate / part
        if candidate.is_symlink():
            fail_contract("nofollow", field, raw_path)
    if not candidate.parent.resolve().is_relative_to(resolved_root):
        fail_contract("path", field, raw_path)
    return candidate


def read_nofollow(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise PredictionContractError("read", str(path), str(error)) from error
    with os.fdopen(descriptor, "rb", closefd=True) as handle:
        return handle.read()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(read_nofollow(path)).hexdigest()


def _temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{secrets.token_hex(12)}.tmp")


def _write_new(path: Path, content: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        _ = handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def atomic_write_nofollow(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        fail_contract("nofollow", str(path), "symbolic-link output")
    temporary = _temporary_path(path)
    try:
        _write_new(temporary, content)
        os.replace(temporary, path)
    except OSError as error:
        raise PredictionContractError("write", str(path), str(error)) from error
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(content).hexdigest()


def create_or_compare(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        fail_contract("nofollow", str(path), "symbolic-link output")
    temporary = _temporary_path(path)
    try:
        _write_new(temporary, content)
        try:
            os.link(temporary, path)
        except FileExistsError:
            if read_nofollow(path) != content:
                fail_contract("witness_race", str(path), "existing bytes differ")
        except OSError as error:
            raise PredictionContractError("write", str(path), str(error)) from error
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(content).hexdigest()


def parse_strict_object(content: bytes, field: str) -> JsonObject:
    try:
        document = content.decode("utf-8")

        def reject_duplicate_members(
            pairs: list[tuple[str, JsonValue]],
        ) -> JsonObject:
            names: set[str] = set()
            for name, _value in pairs:
                if name in names:
                    raise json.JSONDecodeError(
                        f"duplicate JSON object member {name!r}",
                        document,
                        0,
                    )
                names.add(name)
            return dict(pairs)

        value = _strict_json_loader(
            document,
            parse_constant=_reject_constant,
            object_pairs_hook=reject_duplicate_members,
        )
    except (UnicodeError, json.JSONDecodeError) as error:
        raise PredictionContractError("json", field, str(error)) from error
    if not is_json_object(value):
        fail_contract("json_root", field, "expected object")
    return value


def parse_canonical_object(content: bytes, field: str) -> JsonObject:
    value = parse_strict_object(content, field)
    if canonical_file_bytes(value) != content:
        fail_contract("canonical_json", field, "noncanonical bytes")
    return value


def write_benchmark_witness(
    result_root: Path,
    relative_path: str,
    witness: ThreeWBenchmarkWitness,
) -> str:
    path = resolve_relative(result_root, relative_path, "witness_path")
    return create_or_compare(path, canonical_file_bytes(witness_payload(witness)))


def load_benchmark_witness(path: Path) -> tuple[ThreeWBenchmarkWitness, str]:
    content = read_nofollow(path)
    witness = parse_benchmark_witness(parse_canonical_object(content, str(path)))
    return witness, hashlib.sha256(content).hexdigest()


def write_prediction_artifact(
    result_root: Path,
    relative_path: str,
    evidence: OrdinaryThreeWPredictionEvidence,
) -> str:
    path = resolve_relative(result_root, relative_path, "prediction_artifact")
    content = canonical_file_bytes(prediction_evidence_payload(evidence))
    parsed = parse_prediction_evidence(parse_canonical_object(content, relative_path))
    if parsed != evidence:
        fail_contract("roundtrip", relative_path, "prediction evidence mismatch")
    return atomic_write_nofollow(path, content)


def load_prediction_artifact(
    path: Path,
) -> tuple[OrdinaryThreeWPredictionEvidence, str]:
    content = read_nofollow(path)
    payload = parse_canonical_object(content, str(path))
    return parse_prediction_evidence(payload), hashlib.sha256(content).hexdigest()


def prediction_artifact_receipt(
    relative_path: str,
    sidecar_sha256: str,
    witness_relative_path: str,
    evidence: OrdinaryThreeWPredictionEvidence,
) -> PredictionArtifactReceipt:
    return PredictionArtifactReceipt(
        relative_path=relative_path,
        artifact_kind="prediction_model_result",
        schema_version=PREDICTION_ARTIFACT_SCHEMA_VERSION,
        sha256=sidecar_sha256,
        witness_relative_path=witness_relative_path,
        witness_sha256=evidence.witness_sha256,
        source_hpo_relative_path=evidence.selection.source_hpo_relative_path,
        source_hpo_sha256=evidence.selection.source_hpo_sha256,
    )


def write_ensemble_evaluation(path: Path, evaluation: EnsembleEvaluation) -> str:
    return atomic_write_nofollow(
        path,
        canonical_file_bytes(evaluation_payload(evaluation)),
    )
