from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Never, final

from offshore_dl.evaluation.scalar_metric import JsonObject, parse_json_value
from offshore_dl.training.hpo_artifact_authority_schema import (
    MAX_AUTHORITY_SEQUENCE,
    AuthorityAnchor,
    create_authority_anchor,
    digest_path,
    expected_artifact_path,
    load_anchor_chain,
)
from offshore_dl.training.hpo_artifact_history import (
    base_artifact_path,
    discovered_artifact_paths as _discovered,
    reject_artifact_gaps as _reject_gaps,
    versioned_claim_path as _versioned_claim_path,
)
from offshore_dl.training.hpo_atomic_writer import atomic_write_json
from offshore_dl.training.hpo_result_schema import HPO_SCHEMA_VERSION, ResultContractError

AUTHORITY_SCHEMA_VERSION: Final = 1
_AUTHORITY_KIND: Final = "hpo_artifact_authority"
_AUTHORITY_FIELDS: Final = frozenset(
    {
        "artifact_kind",
        "authority_schema_version",
        "hpo_schema_version",
        "series_name",
        "sequence",
        "artifact_name",
        "sha256",
    }
)


@final
@dataclass(frozen=True, slots=True)
class ArtifactAuthority:
    sequence: int
    artifact_path: Path
    sha256: str


def _fail(code: str, field: str, detail: str) -> Never:
    raise ResultContractError(code, field, detail)


def authority_record_path(path: Path) -> Path:
    base = base_artifact_path(path)
    return base.with_name(f"{base.stem}.hpo-authority.json")


def _authority_payload(path: Path, authority: ArtifactAuthority) -> JsonObject:
    return {
        "artifact_kind": _AUTHORITY_KIND,
        "authority_schema_version": AUTHORITY_SCHEMA_VERSION,
        "hpo_schema_version": HPO_SCHEMA_VERSION,
        "series_name": path.name,
        "sequence": authority.sequence,
        "artifact_name": authority.artifact_path.name,
        "sha256": authority.sha256,
    }


def _load_authority(path: Path) -> ArtifactAuthority | None:
    record_path = authority_record_path(path)
    if not record_path.exists():
        return None
    if record_path.is_symlink():
        _fail("invalid_authority_record", "authority", "symlink")
    try:
        value = parse_json_value(record_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        _fail("invalid_authority_record", "authority", str(error)[:160])
    if not isinstance(value, dict) or value.keys() != _AUTHORITY_FIELDS:
        _fail("invalid_authority_record", "authority", "unexpected fields")
    sequence = value.get("sequence")
    if (
        type(sequence) is not int
        or sequence < 0
        or sequence > MAX_AUTHORITY_SEQUENCE
    ):
        _fail("invalid_authority_record", "authority.sequence", repr(sequence))
    expected = expected_artifact_path(path, sequence)
    identity = (
        value.get("artifact_kind") == _AUTHORITY_KIND
        and value.get("authority_schema_version") == AUTHORITY_SCHEMA_VERSION
        and value.get("hpo_schema_version") == HPO_SCHEMA_VERSION
        and value.get("series_name") == path.name
        and value.get("artifact_name") == expected.name
    )
    digest = value.get("sha256")
    if (
        not identity
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
    ):
        _fail("invalid_authority_record", "authority", str(record_path))
    return ArtifactAuthority(sequence, expected, digest)


def _write_authority(path: Path, anchor: AuthorityAnchor) -> ArtifactAuthority:
    authority = ArtifactAuthority(
        anchor.sequence,
        anchor.artifact_path,
        anchor.artifact_sha256,
    )
    atomic_write_json(authority_record_path(path), _authority_payload(path, authority))
    return authority


def _validate_pointer(
    pointer: ArtifactAuthority | None,
    anchors: tuple[AuthorityAnchor, ...],
) -> None:
    if pointer is None:
        return
    if pointer.sequence >= len(anchors):
        _fail(
            "authority_history_truncated",
            "authority.sequence",
            f"pointer={pointer.sequence};anchors={len(anchors)}",
        )
    anchored = anchors[pointer.sequence]
    if (
        pointer.artifact_path != anchored.artifact_path
        or pointer.sha256 != anchored.artifact_sha256
    ):
        _fail(
            "authority_head_conflict",
            "authority",
            str(authority_record_path(anchored.artifact_path)),
        )


def _append_anchor(
    base: Path,
    anchors: list[AuthorityAnchor],
    sequence: int,
    artifact_sha256: str,
) -> None:
    predecessor = anchors[-1].sha256 if anchors else None
    anchors.append(
        create_authority_anchor(
            base,
            sequence,
            artifact_sha256,
            predecessor,
        )
    )


def _bootstrap_anchors(
    base: Path,
    pointer: ArtifactAuthority | None,
) -> tuple[AuthorityAnchor, ...]:
    discovered = _discovered(base)
    _reject_gaps(discovered, 0)
    existing = dict(discovered)
    if base.exists():
        existing[0] = base
    if not existing and pointer is None:
        return ()
    anchors: list[AuthorityAnchor] = []
    expected_sequence = 0
    for sequence, artifact_path in sorted(existing.items()):
        if sequence != expected_sequence:
            _fail(
                "claim_history_gap",
                "artifact",
                f"expected={expected_sequence};observed={sequence}",
            )
        artifact_sha256 = digest_path(artifact_path)
        if pointer is not None and pointer.sequence == sequence:
            if (
                pointer.artifact_path != artifact_path
                or pointer.sha256 != artifact_sha256
            ):
                _fail("authority_head_conflict", "authority", str(artifact_path))
        _append_anchor(base, anchors, sequence, artifact_sha256)
        expected_sequence += 1
    if pointer is not None and pointer.sequence >= expected_sequence:
        if pointer.sequence != expected_sequence:
            _fail(
                "claim_history_gap",
                "artifact",
                f"expected={expected_sequence};observed={pointer.sequence}",
            )
        _append_anchor(base, anchors, pointer.sequence, pointer.sha256)
    return tuple(anchors)


def _append_discovered_sources(
    base: Path,
    anchors: tuple[AuthorityAnchor, ...],
) -> tuple[AuthorityAnchor, ...]:
    if not anchors:
        return anchors
    discovered = _discovered(base)
    covered = anchors[-1].sequence
    _reject_gaps(discovered, covered)
    appended = list(anchors)
    for sequence, artifact_path in sorted(discovered.items()):
        if sequence <= covered:
            continue
        if sequence != appended[-1].sequence + 1:
            _fail(
                "claim_history_gap",
                "artifact",
                f"expected={appended[-1].sequence + 1};observed={sequence}",
            )
        _append_anchor(base, appended, sequence, digest_path(artifact_path))
    return tuple(appended)


def _resolve_authority(path: Path) -> ArtifactAuthority | None:
    base = base_artifact_path(path)
    pointer = _load_authority(base)
    anchors = load_anchor_chain(base)
    if anchors:
        _validate_pointer(pointer, anchors)
    else:
        anchors = _bootstrap_anchors(base, pointer)
    anchors = _append_discovered_sources(base, anchors)
    if not anchors:
        return None
    head = anchors[-1]
    if (
        pointer is None
        or pointer.sequence != head.sequence
        or pointer.sha256 != head.artifact_sha256
    ):
        return _write_authority(base, head)
    return ArtifactAuthority(head.sequence, head.artifact_path, head.artifact_sha256)


def artifact_authority_exists(path: Path) -> bool:
    return _resolve_authority(base_artifact_path(path)) is not None


def current_artifact_path(path: Path) -> Path:
    base = base_artifact_path(path)
    authority = _resolve_authority(base)
    return base if authority is None else authority.artifact_path


def claim_grade_output_path(path: Path) -> Path:
    base = base_artifact_path(path)
    authority = _resolve_authority(base)
    if authority is None:
        return base
    if authority.sequence == MAX_AUTHORITY_SEQUENCE:
        _fail("invalid_claim_sequence", "artifact", "sequence limit reached")
    return _versioned_claim_path(base, authority.sequence + 1)
