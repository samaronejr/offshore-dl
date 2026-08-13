from __future__ import annotations

from pathlib import Path, PurePosixPath

from offshore_dl.evaluation.prediction_artifact_io import (
    load_prediction_artifact,
    resolve_relative,
    sha256_file,
)
from offshore_dl.evaluation.scalar_metric import JsonObject, is_json_object
from offshore_dl.evaluation.three_w_hpo_publication import (
    validate_prediction_evidence_binding,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    AlignedMemberProbabilities,
    EncodedMemberTargets,
    OrdinaryThreeWPredictionEvidence,
    PredictionContractError,
    ProtocolMember,
    SelectionReceipt,
    ThreeWBenchmarkWitness,
    fail_contract,
)
from offshore_dl.evaluation.three_w_summary_receipt import (
    build_selection_receipt,
    parse_prediction_artifact_receipt,
)
from offshore_dl.training.hpo_result_schema import ResultContractError
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from offshore_dl.training.hpo_summary_publication import (
    validate_complete_summary_row,
)


def _normalized_summary_row(
    row: JsonObject,
    source_path: Path,
    relative_path: str,
) -> JsonObject:
    raw_path = row.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        fail_contract("summary", "path", "expected nonempty string")
    supplied = Path(raw_path)
    if supplied.is_absolute():
        valid = supplied.resolve() == source_path
    else:
        raw_parts = PurePosixPath(raw_path).parts
        relative_parts = PurePosixPath(relative_path).parts
        valid = (
            ".." not in raw_parts
            and raw_parts[-len(relative_parts) :] == relative_parts
        )
    if not valid:
        fail_contract("summary", "path", "source path mismatch")
    normalized = dict(row)
    normalized["path"] = str(source_path)
    return normalized


def _validated_hpo_source(
    result_root: Path,
    summary_path: Path,
    member_name: str,
    row: JsonObject,
) -> tuple[JsonObject, Path, SelectionReceipt]:
    receipt = parse_prediction_artifact_receipt(row.get("prediction_artifact"))
    source_path = resolve_relative(
        result_root,
        receipt.source_hpo_relative_path,
        "source_hpo_relative_path",
    )
    artifact = SummaryArtifact(member_name, "3w", summary_path, source_path)
    try:
        source = validate_complete_summary_row(
            artifact,
            _normalized_summary_row(
                row,
                source_path,
                receipt.source_hpo_relative_path,
            ),
            require_prediction_artifact=True,
        )
    except ResultContractError as error:
        raise PredictionContractError(
            f"summary_{error.code}",
            error.field,
            error.detail,
        ) from error
    if sha256_file(source_path) != receipt.source_hpo_sha256:
        fail_contract("source_digest", member_name, "HPO artifact changed")
    trial_metrics = row.get("trial_metrics")
    if not is_json_object(trial_metrics):
        fail_contract("summary", "trial_metrics", "expected object")
    if (
        trial_metrics.get("artifact_path") != receipt.source_hpo_relative_path
        or trial_metrics.get("sha256") != receipt.source_hpo_sha256
    ):
        fail_contract("source_binding", member_name, "summary receipt differs")
    return source, source_path, build_selection_receipt(artifact)


def _oof_rows(
    evidence: OrdinaryThreeWPredictionEvidence,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[tuple[float, ...], ...]]:
    rows = sorted(
        (
            (
                identity,
                target,
                _align_probability_row(
                    probabilities,
                    fold.observed_class_columns,
                    evidence.class_labels,
                    evidence.member_name,
                ),
            )
            for fold in evidence.folds
            for identity, target, probabilities in zip(
                fold.identities,
                fold.targets,
                fold.probabilities,
                strict=True,
            )
        ),
        key=lambda row: row[0],
    )
    return (
        tuple(row[0] for row in rows),
        tuple(row[1] for row in rows),
        tuple(row[2] for row in rows),
    )


def _align_probability_row(
    row: tuple[float, ...],
    columns: tuple[int, ...],
    declared_labels: tuple[int, ...],
    member_name: str,
) -> tuple[float, ...]:
    if set(columns) != set(declared_labels):
        missing = tuple(label for label in declared_labels if label not in columns)
        fail_contract(
            "score_columns",
            member_name,
            f"ensemble requires declared columns; missing={missing}",
        )
    probability_by_label = dict(zip(columns, row, strict=True))
    return tuple(probability_by_label[label] for label in declared_labels)


def load_validated_member(
    result_root: Path,
    summary_path: Path,
    protocol_member: ProtocolMember,
    row: JsonObject,
    witness: ThreeWBenchmarkWitness,
    witness_sha256: str,
    expected_witness_path: str,
) -> tuple[
    AlignedMemberProbabilities,
    EncodedMemberTargets,
    tuple[int, ...],
    tuple[int, ...],
]:
    receipt = parse_prediction_artifact_receipt(row.get("prediction_artifact"))
    if (
        receipt.relative_path != protocol_member.artifact_path
        or receipt.witness_relative_path != expected_witness_path
        or receipt.witness_sha256 != witness_sha256
    ):
        fail_contract("receipt", protocol_member.name, "checked-in path differs")
    _source, _source_path, expected_selection = _validated_hpo_source(
        result_root,
        summary_path,
        protocol_member.name,
        row,
    )
    sidecar_path = resolve_relative(
        result_root,
        receipt.relative_path,
        "prediction_artifact",
    )
    if sha256_file(sidecar_path) != receipt.sha256:
        fail_contract("artifact_digest", protocol_member.name, "sidecar changed")
    evidence, observed_sha = load_prediction_artifact(sidecar_path)
    if observed_sha != receipt.sha256:
        fail_contract("artifact_digest", protocol_member.name, "read race")
    if (
        evidence.selection.source_hpo_relative_path
        != receipt.source_hpo_relative_path
        or evidence.selection.source_hpo_sha256 != receipt.source_hpo_sha256
    ):
        fail_contract("source_binding", protocol_member.name, "sidecar differs")
    validate_prediction_evidence_binding(
        evidence,
        protocol_member.name,
        witness,
        witness_sha256,
        expected_selection,
    )
    oof_ids, oof_targets, oof_probabilities = _oof_rows(evidence)
    member = AlignedMemberProbabilities(
        protocol_member.name,
        evidence.model_identity,
        receipt.relative_path,
        receipt.sha256,
        receipt.source_hpo_relative_path,
        receipt.source_hpo_sha256,
        oof_probabilities,
        tuple(
            _align_probability_row(
                row,
                evidence.heldout.observed_class_columns,
                evidence.class_labels,
                evidence.member_name,
            )
            for row in evidence.heldout.probabilities
        ),
    )
    targets = EncodedMemberTargets(
        protocol_member.name,
        evidence.targets_canonical_json,
        evidence.targets_sha256,
        evidence.test_alignment_fingerprint,
    )
    return member, targets, oof_ids, oof_targets
