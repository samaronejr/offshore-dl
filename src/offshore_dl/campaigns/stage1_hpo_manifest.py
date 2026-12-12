"""Strict boundary parser for immutable Stage-1 artifact references."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Final

from offshore_dl.campaigns.stage1_hpo_receipts import (
    parse_execution_receipt,
    parse_source_equivalence,
)
from offshore_dl.campaigns.stage1_hpo_types import (
    IDENTITY_FIELDS,
    RECEIPT_FIELDS,
    ArtifactAuthority,
    CampaignAuthority,
    FederatedArtifactRef,
    ImmutableFileRef,
    PredictionRefs,
    SourceIdentity,
    Stage1AuthorityError,
    fail,
    parse_object,
)
from offshore_dl.campaigns.stage1_hpo_validation import validate_claim
from offshore_dl.evaluation.prediction_artifact_io import read_nofollow
from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, is_json_object

_SHA256: Final = re.compile(r"^[0-9a-f]{64}$")
_GIT_ID: Final = re.compile(r"^[0-9a-f]{40}$")


def parse_text(value: JsonValue | None, field: str) -> str:
    if not isinstance(value, str) or not value:
        fail("invalid_type", field, "expected non-empty string")
    return value


def canonical_path(value: JsonValue | None, field: str, *, directory: bool) -> Path:
    path = Path(parse_text(value, field))
    try:
        resolved = path.resolve(strict=True)
    except OSError as error:
        raise Stage1AuthorityError("missing_path", field, str(error)) from error
    if not path.is_absolute() or path != resolved:
        fail("noncanonical_path", field, str(path))
    if directory != path.is_dir():
        fail("wrong_path_kind", field, str(path))
    return path


def _digest(value: JsonValue | None, field: str) -> str:
    digest = parse_text(value, field)
    if _SHA256.fullmatch(digest) is None:
        fail("invalid_digest", field, digest)
    return digest


def _read_checked(reference: ImmutableFileRef, field: str) -> bytes:
    content = read_nofollow(reference.path)
    observed = hashlib.sha256(content).hexdigest()
    if observed != reference.sha256:
        fail(
            "hash_mismatch",
            field,
            f"expected={reference.sha256} observed={observed}",
        )
    return content


def _file_ref(
    value: JsonValue | None,
    field: str,
    root: Path | None,
) -> ImmutableFileRef:
    payload = parse_object(value, field)
    if set(payload) != {"path", "sha256"}:
        fail("invalid_fields", field, ",".join(sorted(payload)))
    path = canonical_path(payload.get("path"), f"{field}.path", directory=False)
    if root is not None and not path.is_relative_to(root):
        fail("root_drift", f"{field}.path", str(path))
    return ImmutableFileRef(path, _digest(payload.get("sha256"), f"{field}.sha256"))


def parse_identities(
    value: JsonValue | None,
    field: str,
) -> tuple[tuple[str, str], ...]:
    payload = parse_object(value, field)
    if set(payload) != set(IDENTITY_FIELDS):
        fail("identity_fields", field, ",".join(sorted(payload)))
    return tuple(
        (name, parse_text(payload.get(name), f"{field}.{name}"))
        for name in sorted(payload)
    )


def _source(value: JsonValue | None, field: str) -> SourceIdentity:
    payload = parse_object(value, field)
    commit = parse_text(payload.get("commit"), f"{field}.commit")
    tree = parse_text(payload.get("tree"), f"{field}.tree")
    if (
        set(payload) != {"commit", "tree"}
        or _GIT_ID.fullmatch(commit) is None
        or _GIT_ID.fullmatch(tree) is None
    ):
        fail("source_identity", field, f"{commit}:{tree}")
    return SourceIdentity(commit, tree)


def parse_artifact_ref(
    value: JsonValue,
    campaign: CampaignAuthority,
) -> FederatedArtifactRef:
    payload = parse_object(value, "artifacts[]")
    required = {
        "model",
        "source_root",
        "artifact",
        "attempt_id",
        "receipts",
        "source",
        "identities",
    }
    allowed = required | {"source_equivalence", "prediction"}
    if not required <= set(payload) or not set(payload) <= allowed:
        fail("artifact_fields", "artifacts[]", ",".join(sorted(payload)))
    model = parse_text(payload.get("model"), "artifacts[].model")
    root = canonical_path(
        payload.get("source_root"),
        f"artifacts[{model}].source_root",
        directory=True,
    )
    artifact = _file_ref(payload.get("artifact"), f"artifacts[{model}].artifact", root)
    attempt_id = parse_text(payload.get("attempt_id"), f"artifacts[{model}].attempt_id")
    receipts_payload = parse_object(
        payload.get("receipts"),
        f"artifacts[{model}].receipts",
    )
    if set(receipts_payload) != set(RECEIPT_FIELDS):
        fail("receipt_set", f"artifacts[{model}].receipts", ",".join(receipts_payload))
    receipts = tuple(
        _file_ref(
            receipts_payload.get(name),
            f"artifacts[{model}].receipts.{name}",
            root,
        )
        for name in RECEIPT_FIELDS
    )
    source = _source(payload.get("source"), f"artifacts[{model}].source")
    identities = parse_identities(
        payload.get("identities"),
        f"artifacts[{model}].identities",
    )
    if identities != campaign.identities:
        fail("identity_drift", f"artifacts[{model}].identities", model)
    authority = ArtifactAuthority(
        model,
        campaign.campaign_id,
        attempt_id,
        artifact,
        source,
        identities,
        campaign.protocol,
    )
    source_equivalence_ref = (
        _file_ref(
            payload.get("source_equivalence"),
            f"artifacts[{model}].source_equivalence",
            root,
        )
        if "source_equivalence" in payload
        else None
    )
    prediction = _prediction_refs(payload, model, root)
    receipt_evidence = tuple(
        parse_execution_receipt(
            _read_checked(receipt, f"receipts.{name}"),
            receipt,
            authority,
        )
        for name, receipt in zip(RECEIPT_FIELDS, receipts, strict=True)
    )
    if tuple(receipt.receipt_kind for receipt in receipt_evidence) != RECEIPT_FIELDS:
        fail("receipt_order", model, "receipt kind differs from manifest slot")
    source_equivalence = (
        parse_source_equivalence(
            _read_checked(source_equivalence_ref, "source_equivalence"),
            source_equivalence_ref,
            authority,
        )
        if source_equivalence_ref is not None
        else None
    )
    if prediction is not None:
        _ = _read_checked(prediction.sidecar, f"artifacts[{model}].prediction.sidecar")
        _ = _read_checked(prediction.witness, f"artifacts[{model}].prediction.witness")
    claim = validate_claim(
        _read_checked(artifact, f"artifacts[{model}].artifact"),
        authority,
    )
    execution = claim.payload.get("effective_execution")
    for receipt in receipt_evidence:
        if receipt.segmentation is not None and (
            not is_json_object(execution) or execution.get("segmentation") != receipt.segmentation
        ):
            fail("receipt_segmentation_binding", model, "receipt lineage differs from result")
    return FederatedArtifactRef(
        model,
        root,
        artifact,
        receipt_evidence,
        source,
        identities,
        source_equivalence,
        prediction,
        claim,
    )


def _prediction_refs(
    payload: JsonObject,
    model: str,
    root: Path,
) -> PredictionRefs | None:
    if "prediction" not in payload:
        return None
    prediction = parse_object(
        payload.get("prediction"),
        f"artifacts[{model}].prediction",
    )
    if set(prediction) != {"sidecar", "witness"}:
        fail(
            "prediction_fields",
            f"artifacts[{model}].prediction",
            ",".join(sorted(prediction)),
        )
    return PredictionRefs(
        _file_ref(
            prediction.get("sidecar"),
            f"artifacts[{model}].prediction.sidecar",
            root,
        ),
        _file_ref(
            prediction.get("witness"),
            f"artifacts[{model}].prediction.witness",
            None,
        ),
    )
