"""Direct immutable sidecar loader for federated 3W claim evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from offshore_dl.campaigns.stage1_hpo_authority import (
    ENSEMBLE_MODELS,
    FederatedArtifactRef,
    ValidatedStage1Campaign,
)
from offshore_dl.evaluation.prediction_artifact_io import (
    load_benchmark_witness,
    load_prediction_artifact,
    sha256_file,
)
from offshore_dl.evaluation.three_w_campaign_registry import load_three_w_protocol
from offshore_dl.evaluation.three_w_hpo_publication import (
    validate_prediction_evidence_binding,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    AlignedMemberProbabilities,
    DelayedTargets,
    EncodedMemberTargets,
    EnsembleInputs,
    LoadedEnsembleClaim,
    OrdinaryThreeWPredictionEvidence,
    ThreeWBenchmarkWitness,
    fail_contract,
)
from offshore_dl.evaluation.three_w_summary_receipt import build_selection_receipt
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact


@dataclass(frozen=True, slots=True)
class _WitnessAuthority:
    witness: ThreeWBenchmarkWitness
    sha256: str


@dataclass(frozen=True, slots=True)
class _AlignmentAuthority:
    labels: tuple[int, ...]
    model: str


def _aligned_row(
    row: tuple[float, ...],
    columns: tuple[int, ...],
    authority: _AlignmentAuthority,
) -> tuple[float, ...]:
    if set(columns) != set(authority.labels):
        fail_contract(
            "score_columns",
            authority.model,
            "ensemble requires declared columns",
        )
    by_label = dict(zip(columns, row, strict=True))
    return tuple(by_label[label] for label in authority.labels)


def _oof_rows(
    evidence: OrdinaryThreeWPredictionEvidence,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[tuple[float, ...], ...]]:
    rows = sorted(
        (
            identity,
            target,
            _aligned_row(
                probabilities,
                fold.observed_class_columns,
                _AlignmentAuthority(evidence.class_labels, evidence.member_name),
            ),
        )
        for fold in evidence.folds
        for identity, target, probabilities in zip(
            fold.identities,
            fold.targets,
            fold.probabilities,
            strict=True,
        )
    )
    return (
        tuple(row[0] for row in rows),
        tuple(row[1] for row in rows),
        tuple(row[2] for row in rows),
    )


def _load_member(
    reference: FederatedArtifactRef,
    authority: _WitnessAuthority,
    artifact_path: str,
) -> tuple[
    AlignedMemberProbabilities, EncodedMemberTargets, tuple[int, ...], tuple[int, ...]
]:
    prediction = reference.prediction
    if prediction is None:
        fail_contract("prediction", reference.model, "missing immutable refs")
    try:
        if sha256_file(reference.artifact.path) != reference.artifact.sha256:
            fail_contract("source_digest", reference.model, "HPO artifact changed")
        if sha256_file(prediction.sidecar.path) != prediction.sidecar.sha256:
            fail_contract("artifact_digest", reference.model, "sidecar changed")
    except OSError as error:
        fail_contract("read", reference.model, str(error))
    expected_selection = build_selection_receipt(
        SummaryArtifact(
            reference.model,
            "3w",
            reference.source_root / "summary.json",
            reference.artifact.path,
        )
    )
    expected_source = reference.artifact.path.relative_to(
        reference.source_root
    ).as_posix()
    evidence, observed_sha256 = load_prediction_artifact(prediction.sidecar.path)
    if observed_sha256 != prediction.sidecar.sha256:
        fail_contract("artifact_digest", reference.model, "sidecar read race")
    if (
        prediction.sidecar.path.relative_to(reference.source_root).as_posix()
        != artifact_path
        or expected_selection.source_hpo_relative_path != expected_source
        or evidence.selection.source_hpo_relative_path != expected_source
        or evidence.selection.source_hpo_sha256 != reference.artifact.sha256
    ):
        fail_contract(
            "path_binding", reference.model, "absolute and embedded refs differ"
        )
    validate_prediction_evidence_binding(
        evidence,
        reference.model,
        authority.witness,
        authority.sha256,
        expected_selection,
    )
    oof_ids, oof_targets, oof_probabilities = _oof_rows(evidence)
    member = AlignedMemberProbabilities(
        reference.model,
        evidence.model_identity,
        artifact_path,
        prediction.sidecar.sha256,
        expected_source,
        reference.artifact.sha256,
        oof_probabilities,
        tuple(
            _aligned_row(
                row,
                evidence.heldout.observed_class_columns,
                _AlignmentAuthority(evidence.class_labels, reference.model),
            )
            for row in evidence.heldout.probabilities
        ),
    )
    targets = EncodedMemberTargets(
        reference.model,
        evidence.targets_canonical_json,
        evidence.targets_sha256,
        evidence.test_alignment_fingerprint,
    )
    return member, targets, oof_ids, oof_targets


def load_federated_claim(
    campaign: ValidatedStage1Campaign,
    ensemble_manifest: Path,
) -> LoadedEnsembleClaim:
    protocol = load_three_w_protocol(ensemble_manifest)
    if tuple(member.name for member in protocol.members) != ENSEMBLE_MODELS:
        fail_contract("member", "protocol", "exact ordered members required")
    by_model = {reference.model: reference for reference in campaign.artifacts}
    witness: ThreeWBenchmarkWitness | None = None
    witness_sha256 = ""
    members: list[AlignedMemberProbabilities] = []
    targets: list[EncodedMemberTargets] = []
    expected_oof: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    expected_alignment: str | None = None
    for protocol_member in protocol.members:
        reference = by_model[protocol_member.name]
        prediction = reference.prediction
        if prediction is None:
            fail_contract("prediction", reference.model, "missing immutable refs")
        try:
            current_witness, current_sha256 = load_benchmark_witness(
                prediction.witness.path
            )
        except OSError as error:
            fail_contract("read", reference.model, str(error))
        if current_sha256 != prediction.witness.sha256:
            fail_contract("witness_digest", reference.model, "witness changed")
        if witness is None:
            witness = current_witness
            witness_sha256 = current_sha256
        elif current_witness != witness or current_sha256 != witness_sha256:
            fail_contract("witness", reference.model, "canonical witness drift")
        member, encoded, oof_ids, oof_targets = _load_member(
            reference,
            _WitnessAuthority(current_witness, current_sha256),
            protocol_member.artifact_path,
        )
        alignment = (oof_ids, oof_targets)
        if expected_oof is None:
            expected_oof = alignment
            expected_alignment = encoded.test_alignment_fingerprint
        elif (
            alignment != expected_oof
            or encoded.test_alignment_fingerprint != expected_alignment
        ):
            fail_contract("alignment", reference.model, "member drift")
        members.append(member)
        targets.append(encoded)
    if witness is None or expected_oof is None:
        fail_contract("member", "artifacts", "no ensemble members")
    return LoadedEnsembleClaim(
        witness,
        witness_sha256,
        EnsembleInputs(
            witness.class_labels,
            expected_oof[0],
            expected_oof[1],
            witness.heldout_ids,
            tuple(members),
        ),
        DelayedTargets(
            witness.dataset_fingerprint,
            witness.split_fingerprint,
            witness.class_labels,
            witness.heldout_ids,
            tuple(targets),
        ),
    )
