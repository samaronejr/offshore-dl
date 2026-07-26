from __future__ import annotations

from pathlib import Path

from offshore_dl.evaluation.prediction_artifact_io import (
    load_benchmark_witness,
    parse_strict_object,
    read_nofollow,
    resolve_relative,
)
from offshore_dl.evaluation.scalar_metric import JsonObject, is_json_object
from offshore_dl.evaluation.three_w_campaign_registry import load_three_w_protocol
from offshore_dl.evaluation.three_w_claim_member_validation import (
    load_validated_member,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    REQUIRED_MEMBER_NAMES,
    AlignedMemberProbabilities,
    DelayedTargets,
    EncodedMemberTargets,
    EnsembleInputs,
    LoadedEnsembleClaim,
    ThreeWBenchmarkWitness,
    ThreeWEnsembleProtocol,
    fail_contract,
)


def _protocol_matches_witness(
    protocol: ThreeWEnsembleProtocol,
    witness: ThreeWBenchmarkWitness,
) -> None:
    observed = (
        witness.seed,
        witness.holdout_fraction,
        witness.holdout_mode,
        witness.oof_folds,
        witness.oof_mode,
        witness.class_labels,
    )
    expected = (
        protocol.seed,
        protocol.holdout_fraction,
        protocol.holdout_mode,
        protocol.oof_folds,
        protocol.oof_mode,
        protocol.class_labels,
    )
    if observed != expected:
        fail_contract("witness", "protocol", "fixed fields differ")


def _summary_row(summary: JsonObject, member_name: str) -> JsonObject:
    value = summary.get(member_name)
    if not is_json_object(value):
        fail_contract("summary", member_name, "expected object")
    return value


def load_claim_ensemble(
    manifest_path: Path,
    result_root: Path,
    witness_path: Path,
) -> LoadedEnsembleClaim:
    protocol = load_three_w_protocol(manifest_path)
    root = result_root.resolve()
    expected_witness = resolve_relative(root, protocol.witness_path, "witness_path")
    if witness_path.resolve() != expected_witness:
        fail_contract("path", "witness", "must equal checked-in protocol path")
    witness, witness_sha256 = load_benchmark_witness(expected_witness)
    _protocol_matches_witness(protocol, witness)
    summary_path = resolve_relative(root, protocol.receipt_path, "receipt_path")
    summary = parse_strict_object(read_nofollow(summary_path), str(summary_path))
    if tuple(summary) != REQUIRED_MEMBER_NAMES:
        fail_contract("summary", "members", "exact ordered members required")
    members: list[AlignedMemberProbabilities] = []
    targets: list[EncodedMemberTargets] = []
    expected_oof: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    expected_test_alignment: str | None = None
    for protocol_member in protocol.members:
        row = _summary_row(summary, protocol_member.name)
        member, encoded, oof_ids, oof_targets = load_validated_member(
            root,
            summary_path,
            protocol_member,
            row,
            witness,
            witness_sha256,
            protocol.witness_path,
        )
        alignment = (oof_ids, oof_targets)
        if expected_oof is None:
            expected_oof = alignment
            expected_test_alignment = encoded.test_alignment_fingerprint
        elif (
            alignment != expected_oof
            or encoded.test_alignment_fingerprint != expected_test_alignment
        ):
            fail_contract("alignment", protocol_member.name, "member drift")
        members.append(member)
        targets.append(encoded)
    if expected_oof is None:
        fail_contract("member", "members", "no members")
    inputs = EnsembleInputs(
        witness.class_labels,
        expected_oof[0],
        expected_oof[1],
        witness.heldout_ids,
        tuple(members),
    )
    delayed = DelayedTargets(
        witness.dataset_fingerprint,
        witness.split_fingerprint,
        witness.class_labels,
        witness.heldout_ids,
        tuple(targets),
    )
    return LoadedEnsembleClaim(witness, witness_sha256, inputs, delayed)
