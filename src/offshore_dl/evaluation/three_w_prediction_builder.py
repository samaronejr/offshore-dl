from __future__ import annotations

import hashlib
import math
from collections import Counter

from offshore_dl.evaluation.three_w_identity import (
    canonical_json_bytes,
    partition_alignment,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    ExecutedConfigIdentity,
    FoldValidationPrediction,
    HeldoutPrediction,
    OrdinaryThreeWPredictionEvidence,
    ProbabilityRows,
    SelectionReceipt,
    SyntheticThreeWPredictionDraft,
    ThreeWBenchmarkWitness,
    fail_contract,
)


def expand_probability_columns(
    probabilities: ProbabilityRows,
    observed_classes: tuple[int, ...],
    declared_classes: tuple[int, ...] = CLASS_LABELS,
) -> ProbabilityRows:
    classes = observed_classes
    if any(len(row) != len(classes) for row in probabilities):
        fail_contract("probability_width", "observed_classes", "shape mismatch")
    if len(classes) != len(set(classes)):
        fail_contract("class", "observed_classes", "duplicate class")
    columns = {label: column for column, label in enumerate(declared_classes)}
    if any(label not in columns for label in classes):
        fail_contract("class", "observed_classes", repr(classes))
    expanded: list[tuple[float, ...]] = []
    for source_row in probabilities:
        row = [0.0] * len(declared_classes)
        for source_column, label in enumerate(classes):
            row[columns[label]] = source_row[source_column]
        expanded.append(tuple(row))
    return validated_probability_rows(
        tuple(expanded),
        declared_classes,
        "probabilities",
    )


def validated_probability_rows(
    probabilities: ProbabilityRows,
    class_labels: tuple[int, ...],
    field: str,
) -> ProbabilityRows:
    rows = tuple(
        tuple(float(value) for value in row)
        for row in probabilities
    )
    if any(len(row) != len(class_labels) for row in rows):
        fail_contract("probability_width", field, "row width mismatch")
    if any(not math.isfinite(value) for row in rows for value in row):
        fail_contract("nonfinite", field, "finite rows required")
    if any(value < 0.0 or value > 1.0 for row in rows for value in row):
        fail_contract("probability", field, "values must be within [0,1]")
    if any(
        not math.isclose(float(total), 1.0, rel_tol=0.0, abs_tol=1e-6)
        for total in (sum(row) for row in rows)
    ):
        fail_contract("probability", field, "rows must sum to one")
    return rows


def sorted_fold_prediction(
    fold_index: int,
    identities: tuple[int, ...],
    targets: tuple[int, ...],
    probabilities: ProbabilityRows,
    observed_class_columns: tuple[int, ...],
    instance_ids: tuple[str, ...],
) -> FoldValidationPrediction:
    rows = sorted(
        zip(identities, targets, probabilities, instance_ids, strict=True),
        key=lambda row: row[0],
    )
    return FoldValidationPrediction(
        fold_index,
        tuple(row[0] for row in rows),
        tuple(row[1] for row in rows),
        tuple(row[2] for row in rows),
        observed_class_columns,
        tuple(row[3] for row in rows),
    )


def sorted_heldout_prediction(
    identities: tuple[int, ...],
    probabilities: ProbabilityRows,
    observed_class_columns: tuple[int, ...],
    instance_ids: tuple[str, ...],
) -> HeldoutPrediction:
    rows = sorted(
        zip(identities, probabilities, instance_ids, strict=True),
        key=lambda row: row[0],
    )
    return HeldoutPrediction(
        tuple(row[0] for row in rows),
        tuple(row[1] for row in rows),
        observed_class_columns,
        tuple(row[2] for row in rows),
    )


def sorted_heldout_prediction_with_targets(
    identities: tuple[int, ...],
    targets: tuple[int, ...],
    probabilities: ProbabilityRows,
    observed_class_columns: tuple[int, ...],
    instance_ids: tuple[str, ...],
) -> tuple[HeldoutPrediction, tuple[int, ...]]:
    rows = sorted(
        zip(identities, targets, probabilities, instance_ids, strict=True),
        key=lambda row: row[0],
    )
    return (
        HeldoutPrediction(
            tuple(row[0] for row in rows),
            tuple(row[2] for row in rows),
            observed_class_columns,
            tuple(row[3] for row in rows),
        ),
        tuple(row[1] for row in rows),
    )


def validate_prediction_material(
    witness: ThreeWBenchmarkWitness,
    folds: tuple[FoldValidationPrediction, ...],
    heldout: HeldoutPrediction,
    heldout_targets: tuple[int, ...],
) -> str:
    if tuple(fold.fold_index for fold in folds) != tuple(range(len(folds))):
        fail_contract("fold", "fold_index", "contiguous ordered folds required")
    if len(folds) != len(witness.folds):
        fail_contract("fold", "folds", "witness fold count mismatch")
    observed_ids: list[int] = []
    observed_targets: list[int] = []
    for fold, expected in zip(folds, witness.folds, strict=True):
        if fold.identities != expected.validation_ids:
            fail_contract("alignment", f"folds[{fold.fold_index}]", "witness mismatch")
        if fold.observed_class_columns != witness.class_labels:
            fail_contract("class", f"folds[{fold.fold_index}]", "column mismatch")
        _ = validated_probability_rows(
            fold.probabilities,
            witness.class_labels,
            f"folds[{fold.fold_index}].probabilities",
        )
        if any(target not in witness.class_labels for target in fold.targets):
            fail_contract("class", f"folds[{fold.fold_index}].targets", "unknown target")
        if len(fold.instance_ids) != len(fold.identities) or any(
            not instance_id.strip() for instance_id in fold.instance_ids
        ):
            fail_contract("identity", f"folds[{fold.fold_index}].instance_ids", "invalid event identities")
        observed_ids.extend(fold.identities)
        observed_targets.extend(fold.targets)
    counts = Counter(observed_ids)
    if tuple(sorted(observed_ids)) != witness.training_ids or any(
        count != 1 for count in counts.values()
    ):
        fail_contract("oof_coverage", "folds", "each training identity exactly once")
    if heldout.identities != witness.heldout_ids:
        fail_contract("alignment", "heldout.identities", "witness mismatch")
    if heldout.observed_class_columns != witness.class_labels:
        fail_contract("class", "heldout", "column mismatch")
    _ = validated_probability_rows(
        heldout.probabilities,
        witness.class_labels,
        "heldout.probabilities",
    )
    if len(heldout_targets) != len(heldout.identities):
        fail_contract("alignment", "heldout.targets", "count mismatch")
    if len(heldout.instance_ids) != len(heldout.identities) or any(
        not instance_id.strip() for instance_id in heldout.instance_ids
    ):
        fail_contract("identity", "heldout.instance_ids", "invalid event identities")
    if any(target not in witness.class_labels for target in heldout_targets):
        fail_contract("class", "heldout.targets", "unknown target")
    return canonical_json_bytes(list(heldout_targets)).decode("utf-8")


def build_synthetic_prediction_draft(
    member_name: str,
    model_identity: str,
    witness: ThreeWBenchmarkWitness,
    executed_config: ExecutedConfigIdentity,
    folds: tuple[FoldValidationPrediction, ...],
    heldout: HeldoutPrediction,
    heldout_targets: tuple[int, ...],
) -> SyntheticThreeWPredictionDraft:
    if member_name not in {
        "random_forest",
        "convtimenet",
        "fkmad",
        "mambasl",
    }:
        fail_contract("member", "member_name", member_name)
    target_json = validate_prediction_material(
        witness,
        folds,
        heldout,
        heldout_targets,
    )
    return SyntheticThreeWPredictionDraft(
        member_name,
        model_identity,
        witness,
        executed_config,
        folds,
        heldout,
        heldout_targets,
        target_json,
    )


def finalize_synthetic_prediction_evidence(
    draft: SyntheticThreeWPredictionDraft,
    selection: SelectionReceipt,
    source_commit: str,
    witness_sha256: str,
) -> OrdinaryThreeWPredictionEvidence:
    oof_rows = sorted(
        (
            (identity, target)
            for fold in draft.folds
            for identity, target in zip(fold.identities, fold.targets, strict=True)
        ),
        key=lambda row: row[0],
    )
    oof_ids = tuple(row[0] for row in oof_rows)
    oof_targets = tuple(row[1] for row in oof_rows)
    target_bytes = draft.targets_canonical_json.encode("utf-8")
    oof_alignment = partition_alignment(
        "oof",
        draft.witness.dataset_fingerprint,
        draft.witness.split_fingerprint,
        draft.witness.class_labels,
        oof_ids,
        oof_targets,
    )
    test_alignment = partition_alignment(
        "test",
        draft.witness.dataset_fingerprint,
        draft.witness.split_fingerprint,
        draft.witness.class_labels,
        draft.heldout.identities,
        draft.heldout_targets,
    )
    return OrdinaryThreeWPredictionEvidence(
        draft.member_name,
        draft.model_identity,
        "synthetic_qa",
        False,
        False,
        source_commit,
        witness_sha256,
        draft.witness.dataset_fingerprint,
        draft.witness.split_fingerprint,
        draft.witness.class_labels,
        draft.executed_config,
        selection,
        draft.folds,
        draft.heldout,
        draft.targets_canonical_json,
        hashlib.sha256(target_bytes).hexdigest(),
        oof_alignment,
        test_alignment,
    )
