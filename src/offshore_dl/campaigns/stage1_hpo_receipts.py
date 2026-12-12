"""Typed semantic parsers for Stage-1 execution and equivalence receipts."""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Final

from offshore_dl.campaigns.stage1_hpo_types import (
    IDENTITY_FIELDS,
    ArtifactAuthority,
    ImmutableFileRef,
    ProtocolEvidence,
    ReceiptEvidence,
    SourceEquivalenceEvidence,
    SourceIdentity,
    fail,
    parse_object,
)
from offshore_dl.evaluation.prediction_artifact_io import parse_strict_object
from offshore_dl.evaluation.scalar_metric import JsonValue
from offshore_dl.training.hpo_result_schema import (
    ResultContractError,
    parse_segmentation,
)

_GIT_ID: Final = re.compile(r"^[0-9a-f]{40}$")
_RECEIPT_FIELDS: Final = {
    "schema_version",
    "receipt_kind",
    "model",
    "campaign_id",
    "attempt_id",
    "artifact",
    "source",
    "identities",
    "protocol",
    "status",
    "terminal",
}
_STATUS: Final = {
    "authority": ("authorized", False),
    "validator": ("valid", True),
    "start": ("started", False),
    "finish": ("succeeded", True),
}


def _text(value: JsonValue | None, field: str) -> str:
    if not isinstance(value, str) or not value:
        fail("invalid_type", field, "expected non-empty string")
    return value


def _source(value: JsonValue | None, field: str) -> SourceIdentity:
    payload = parse_object(value, field)
    if set(payload) != {"commit", "tree"}:
        fail("source_fields", field, ",".join(sorted(payload)))
    commit = _text(payload.get("commit"), f"{field}.commit")
    tree = _text(payload.get("tree"), f"{field}.tree")
    if _GIT_ID.fullmatch(commit) is None or _GIT_ID.fullmatch(tree) is None:
        fail("source_identity", field, f"{commit}:{tree}")
    return SourceIdentity(commit, tree)


def parse_protocol_evidence(
    value: JsonValue | None,
    field: str,
) -> ProtocolEvidence:
    payload = parse_object(value, field)
    expected = {
        "trials": 30,
        "trial_folds": 5,
        "final_folds": 5,
        "seed": 42,
        "final_evaluation": True,
    }
    if payload != expected:
        fail("protocol_drift", field, str(payload))
    return ProtocolEvidence(30, 5, 5, 42, True)


def _identities(
    value: JsonValue | None,
    field: str,
) -> tuple[tuple[str, str], ...]:
    payload = parse_object(value, field)
    if set(payload) != set(IDENTITY_FIELDS):
        fail("identity_fields", field, ",".join(sorted(payload)))
    return tuple(
        (name, _text(payload.get(name), f"{field}.{name}")) for name in sorted(payload)
    )


def parse_execution_receipt(
    content: bytes,
    reference: ImmutableFileRef,
    expected: ArtifactAuthority,
) -> ReceiptEvidence:
    payload = parse_strict_object(content, str(reference.path))
    if set(payload) - {"segmentation"} != _RECEIPT_FIELDS or payload.get("schema_version") != 1:
        fail("receipt_fields", str(reference.path), ",".join(sorted(payload)))
    kind = _text(payload.get("receipt_kind"), "receipt_kind")
    expected_state = _STATUS.get(kind)
    if expected_state is None:
        fail("receipt_kind", "receipt_kind", kind)
    artifact = parse_object(payload.get("artifact"), "artifact")
    if (
        set(artifact) != {"path", "sha256"}
        or artifact.get("path") != str(expected.artifact.path)
        or artifact.get("sha256") != expected.artifact.sha256
        or payload.get("model") != expected.model
        or payload.get("campaign_id") != expected.campaign_id
        or payload.get("attempt_id") != expected.attempt_id
        or _source(payload.get("source"), "source") != expected.source
        or _identities(payload.get("identities"), "identities") != expected.identities
        or parse_protocol_evidence(payload.get("protocol"), "protocol")
        != expected.protocol
    ):
        fail("receipt_binding", kind, "receipt authority differs")
    status = _text(payload.get("status"), "status")
    terminal = payload.get("terminal")
    if not isinstance(terminal, bool) or (status, terminal) != expected_state:
        fail("receipt_status", kind, f"{status}:{terminal}")
    segmentation = None
    if "segmentation" in payload:
        try:
            segmentation = parse_segmentation(payload["segmentation"])
        except ResultContractError as error:
            fail(error.code, error.field, error.detail)
        if segmentation["campaign_id"] != expected.campaign_id:
            fail("receipt_segmentation_binding", kind, "lineage campaign differs")
    return ReceiptEvidence(reference, kind, status, terminal, expected, segmentation)


def parse_source_equivalence(
    content: bytes,
    reference: ImmutableFileRef,
    expected: ArtifactAuthority,
) -> SourceEquivalenceEvidence:
    payload = parse_strict_object(content, str(reference.path))
    fields = {
        "schema_version",
        "receipt_kind",
        "model",
        "artifact_path",
        "from_source",
        "to_source",
        "paths",
        "verdict",
    }
    if set(payload) != fields or payload.get("schema_version") != 1:
        fail(
            "source_equivalence_fields", str(reference.path), ",".join(sorted(payload))
        )
    if (
        payload.get("receipt_kind") != "source_equivalence"
        or payload.get("verdict") != "equivalent"
        or payload.get("model") != expected.model
        or payload.get("artifact_path") != str(expected.artifact.path)
    ):
        fail("source_equivalence_binding", expected.model, "identity differs")
    from_source = _source(payload.get("from_source"), "from_source")
    to_source = _source(payload.get("to_source"), "to_source")
    raw_paths = payload.get("paths")
    if not isinstance(raw_paths, list):
        fail("source_equivalence_paths", "paths", "expected array")
    paths = tuple(_text(path, "paths[]") for path in raw_paths)
    if (
        from_source != expected.source
        or to_source == from_source
        or not paths
        or paths != tuple(sorted(set(paths)))
        or any(
            PurePosixPath(path).is_absolute()
            or ".." in PurePosixPath(path).parts
            or PurePosixPath(path).as_posix() != path
            for path in paths
        )
    ):
        fail("source_equivalence_binding", expected.model, "source or paths differ")
    return SourceEquivalenceEvidence(
        reference,
        expected.model,
        from_source,
        to_source,
        paths,
    )
