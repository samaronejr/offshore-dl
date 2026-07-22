from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Never, final

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, parse_json_value
from offshore_dl.training.hpo_atomic_writer import (
    PendingJsonPublication,
    atomic_write_json,
)
from offshore_dl.training.hpo_result_schema import HPO_SCHEMA_VERSION, ResultContractError

AUTHORITY_ANCHOR_SCHEMA_VERSION: Final = 1
_ANCHOR_KIND: Final = "hpo_artifact_authority_anchor"
_ANCHOR_FIELDS: Final = frozenset(
    {
        "artifact_kind",
        "authority_schema_version",
        "hpo_schema_version",
        "series_name",
        "result_root_sha256",
        "sequence",
        "artifact_name",
        "artifact_sha256",
        "predecessor_anchor_sha256",
    }
)
_SHA256_PATTERN: Final = re.compile(r"[0-9a-f]{64}")
MAX_AUTHORITY_SEQUENCE: Final = 9_223_372_036_854_775_807
_MAX_SEQUENCE_DIGITS: Final = len(str(MAX_AUTHORITY_SEQUENCE))


@final
@dataclass(frozen=True, slots=True)
class AuthorityAnchor:
    sequence: int
    artifact_path: Path
    artifact_sha256: str
    path: Path
    sha256: str


def _fail(code: str, field: str, detail: str) -> Never:
    raise ResultContractError(code, field, detail)


def digest_path(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        _fail("authority_source_unreadable", "artifact", str(error))


def result_root_identity(path: Path) -> str:
    root = path.parent.resolve(strict=False).as_posix().encode("utf-8")
    return hashlib.sha256(root).hexdigest()


def authority_anchor_path(path: Path, sequence: int) -> Path:
    name = f"{path.stem}.hpo-authority-v{AUTHORITY_ANCHOR_SCHEMA_VERSION}"
    name += f"-{sequence}{path.suffix}"
    return path.with_name(name)


def expected_artifact_path(path: Path, sequence: int) -> Path:
    if sequence == 0:
        return path
    suffix = "" if sequence == 1 else f"-{sequence}"
    return path.with_name(
        f"{path.stem}.hpo-v{HPO_SCHEMA_VERSION}{suffix}{path.suffix}"
    )


def _sequence(token: str, candidate: Path) -> int:
    if len(token) > _MAX_SEQUENCE_DIGITS:
        _fail(
            "invalid_authority_sequence",
            "authority.sequence",
            f"name={candidate.name[:96]!r};digits={len(token)}",
        )
    try:
        sequence = int(token)
    except ValueError:
        _fail(
            "invalid_authority_sequence",
            "authority.sequence",
            f"name={candidate.name[:96]!r};digits={len(token)}",
        )
    if sequence > MAX_AUTHORITY_SEQUENCE or token != str(sequence):
        _fail(
            "ambiguous_authority_history",
            "authority.sequence",
            candidate.name[:160],
        )
    return sequence


def _anchor_sequence(path: Path, candidate: Path) -> int:
    prefix = (
        f"{path.stem}.hpo-authority-v{AUTHORITY_ANCHOR_SCHEMA_VERSION}-"
    )
    pattern = re.compile(
        rf"{re.escape(prefix)}(?P<sequence>[0-9]+){re.escape(path.suffix)}"
    )
    matched = pattern.fullmatch(candidate.name)
    if matched is None:
        _fail(
            "ambiguous_authority_history",
            "authority",
            candidate.name[:160],
        )
    return _sequence(matched.group("sequence"), candidate)


def _discovered_anchor_paths(path: Path) -> dict[int, Path]:
    prefix = (
        f"{path.stem}.hpo-authority-v{AUTHORITY_ANCHOR_SCHEMA_VERSION}-"
    )
    discovered: dict[int, Path] = {}
    if not path.parent.exists():
        return discovered
    for candidate in path.parent.iterdir():
        if not candidate.name.startswith(prefix) or not candidate.name.endswith(
            path.suffix
        ):
            continue
        sequence = _anchor_sequence(path, candidate)
        if sequence in discovered:
            _fail(
                "conflicting_authority_anchor",
                "authority.sequence",
                str(sequence),
            )
        discovered[sequence] = candidate
    return discovered


def _sha256(value: JsonValue, field: str) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        _fail("invalid_authority_anchor", field, repr(value)[:160])
    return value


def _load_anchor(
    base: Path,
    candidate: Path,
    sequence: int,
    predecessor_sha256: str | None,
) -> AuthorityAnchor:
    if candidate.is_symlink():
        _fail("invalid_authority_anchor", "authority", "symlink")
    try:
        content = candidate.read_bytes()
        value = parse_json_value(content.decode("utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        _fail("invalid_authority_anchor", "authority", str(error)[:160])
    if not isinstance(value, dict) or value.keys() != _ANCHOR_FIELDS:
        _fail("invalid_authority_anchor", "authority", "unexpected fields")
    observed_sequence = value.get("sequence")
    expected_artifact = expected_artifact_path(base, sequence)
    identity = (
        value.get("artifact_kind") == _ANCHOR_KIND
        and value.get("authority_schema_version")
        == AUTHORITY_ANCHOR_SCHEMA_VERSION
        and value.get("hpo_schema_version") == HPO_SCHEMA_VERSION
        and value.get("series_name") == base.name
        and value.get("result_root_sha256") == result_root_identity(base)
        and type(observed_sequence) is int
        and observed_sequence == sequence
        and value.get("artifact_name") == expected_artifact.name
        and value.get("predecessor_anchor_sha256") == predecessor_sha256
    )
    if not identity:
        _fail("invalid_authority_anchor", "authority", str(candidate))
    artifact_sha256 = _sha256(
        value.get("artifact_sha256"),
        "authority.artifact_sha256",
    )
    if expected_artifact.exists() and digest_path(expected_artifact) != artifact_sha256:
        _fail(
            "source_digest_mismatch",
            "trial_metrics.sha256",
            str(expected_artifact),
        )
    return AuthorityAnchor(
        sequence=sequence,
        artifact_path=expected_artifact,
        artifact_sha256=artifact_sha256,
        path=candidate,
        sha256=hashlib.sha256(content).hexdigest(),
    )


def load_anchor_chain(path: Path) -> tuple[AuthorityAnchor, ...]:
    discovered = _discovered_anchor_paths(path)
    anchors: list[AuthorityAnchor] = []
    predecessor_sha256: str | None = None
    expected_sequence = 0
    for sequence, candidate in sorted(discovered.items()):
        if sequence != expected_sequence:
            _fail(
                "authority_history_gap",
                "authority.sequence",
                f"expected={expected_sequence};observed={sequence}",
            )
        anchor = _load_anchor(path, candidate, sequence, predecessor_sha256)
        anchors.append(anchor)
        predecessor_sha256 = anchor.sha256
        expected_sequence = sequence + 1
    return tuple(anchors)


def create_authority_anchor(
    path: Path,
    sequence: int,
    artifact_sha256: str,
    predecessor_sha256: str | None,
) -> AuthorityAnchor:
    destination = authority_anchor_path(path, sequence)
    payload: JsonObject = {
        "artifact_kind": _ANCHOR_KIND,
        "authority_schema_version": AUTHORITY_ANCHOR_SCHEMA_VERSION,
        "hpo_schema_version": HPO_SCHEMA_VERSION,
        "series_name": path.name,
        "result_root_sha256": result_root_identity(path),
        "sequence": sequence,
        "artifact_name": expected_artifact_path(path, sequence).name,
        "artifact_sha256": artifact_sha256,
        "predecessor_anchor_sha256": predecessor_sha256,
    }
    publication = PendingJsonPublication(destination)
    published = False
    try:
        atomic_write_json(destination, payload, publication=publication)
        published = True
    finally:
        if not published:
            publication.rollback()
    publication.complete()
    return _load_anchor(path, destination, sequence, predecessor_sha256)
