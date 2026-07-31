from __future__ import annotations

import hashlib

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue
from offshore_dl.evaluation.three_w_identity import partition_alignment
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    PREDICTION_ARTIFACT_SCHEMA_VERSION,
    REQUIRED_MEMBER_NAMES,
    FoldValidationPrediction,
    HeldoutPrediction,
    OrdinaryThreeWPredictionEvidence,
    fail_contract,
)
from offshore_dl.evaluation.three_w_effective_execution import (
    parse_effective_execution,
)
from offshore_dl.evaluation.three_w_wire_fields import (
    array,
    boolean,
    digest,
    integer,
    integer_tuple,
    number,
    object_with_fields,
    parse_selection,
    probability_rows,
    text,
)

_TOP_FIELDS = frozenset(
    (
        "artifact_kind prediction_artifact_schema_version validation_status "
        "member_name model_identity execution_kind claim_grade promotable "
        "source_commit witness_sha256 dataset_fingerprint split_fingerprint "
        "class_labels label_to_probability_column executed_config selection oof test"
    ).split()
)
_OOF_FIELDS = frozenset(
    (
        "folds indices targets probabilities planned_count observed_count "
        "instance_ids duplicate_count coverage alignment_fingerprint"
    ).split()
)
_TEST_FIELDS = frozenset(
    (
        "indices targets_canonical_json targets_sha256 probabilities planned_count "
        "observed_count instance_ids duplicate_count coverage alignment_fingerprint"
    ).split()
)
_FOLD_FIELDS = frozenset(
    "fold_index indices targets probabilities observed_class_columns instance_ids".split()
)


def _strict_ascending(values: tuple[int, ...], field: str) -> None:
    if not values or tuple(sorted(values)) != values or len(set(values)) != len(values):
        fail_contract("order", field, "nonempty ascending unique identities required")


def _instance_ids(value: JsonValue, field: str) -> tuple[str, ...]:
    values = tuple(text(item, field) for item in array(value, field))
    if any(not value.strip() for value in values):
        fail_contract("identity", field, "nonempty event identities required")
    return values


def _parse_fold(
    value: JsonValue,
    expected_index: int,
    labels: tuple[int, ...],
) -> FoldValidationPrediction:
    payload = object_with_fields(value, f"folds[{expected_index}]", _FOLD_FIELDS)
    fold_index = integer(payload.get("fold_index"), "fold_index")
    if fold_index != expected_index:
        fail_contract("fold", "fold_index", "contiguous ordered folds required")
    identities = integer_tuple(payload.get("indices"), "fold.indices")
    targets = integer_tuple(payload.get("targets"), "fold.targets")
    probabilities = probability_rows(
        payload.get("probabilities"), "fold.probabilities", labels
    )
    columns = integer_tuple(
        payload.get("observed_class_columns"), "observed_class_columns"
    )
    instance_ids = _instance_ids(payload.get("instance_ids"), "fold.instance_ids")
    _strict_ascending(identities, "fold.indices")
    if (
        len(identities) != len(targets)
        or len(identities) != len(probabilities)
        or len(identities) != len(instance_ids)
    ):
        fail_contract("alignment", "fold", "row count mismatch")
    if columns != labels or any(target not in labels for target in targets):
        fail_contract("class", "fold", "declared classes required")
    return FoldValidationPrediction(
        fold_index,
        identities,
        targets,
        probabilities,
        columns,
        instance_ids,
    )


def _validate_complete_partition(payload: JsonObject, count: int, field: str) -> None:
    if (
        integer(payload.get("planned_count"), f"{field}.planned_count") != count
        or integer(payload.get("observed_count"), f"{field}.observed_count") != count
        or integer(payload.get("duplicate_count"), f"{field}.duplicate_count") != 0
        or number(payload.get("coverage"), f"{field}.coverage") != 1.0
    ):
        fail_contract("coverage", field, "exact complete coverage required")


def _validate_header(payload: JsonObject) -> tuple[tuple[int, ...], str, bool]:
    if text(payload.get("artifact_kind"), "artifact_kind") != "prediction_model_result":
        fail_contract("artifact_kind", "artifact_kind", "unexpected artifact")
    schema_version = integer(
        payload.get("prediction_artifact_schema_version"),
        "prediction_artifact_schema_version",
    )
    if schema_version != PREDICTION_ARTIFACT_SCHEMA_VERSION:
        fail_contract(
            "unsupported_schema_version",
            "prediction_artifact_schema_version",
            f"expected {PREDICTION_ARTIFACT_SCHEMA_VERSION}, got {schema_version}",
        )
    if text(payload.get("validation_status"), "validation_status") != "complete":
        fail_contract("status", "validation_status", "complete required")
    labels = integer_tuple(payload.get("class_labels"), "class_labels")
    if labels != CLASS_LABELS:
        fail_contract("class", "class_labels", repr(labels))
    expected_mapping: list[JsonValue] = [
        {"label": label, "column": column} for column, label in enumerate(labels)
    ]
    if (
        array(payload.get("label_to_probability_column"), "class_mapping")
        != expected_mapping
    ):
        fail_contract("class", "label_to_probability_column", "mapping mismatch")
    kind = text(payload.get("execution_kind"), "execution_kind")
    claim_grade = boolean(payload.get("claim_grade"), "claim_grade")
    promotable = boolean(payload.get("promotable"), "promotable")
    if kind not in {"actual", "synthetic_qa"}:
        fail_contract("execution_kind", "execution_kind", kind)
    if (kind == "actual") != (claim_grade and promotable):
        fail_contract("claim", "claim_grade", "origin flags disagree")
    return labels, kind, promotable


def parse_prediction_evidence(value: JsonValue) -> OrdinaryThreeWPredictionEvidence:
    payload = object_with_fields(value, "artifact", _TOP_FIELDS)
    labels, kind, promotable = _validate_header(payload)
    member_name = text(payload.get("member_name"), "member_name")
    if member_name not in REQUIRED_MEMBER_NAMES:
        fail_contract("member", "member_name", member_name)
    raw_folds = array(
        object_with_fields(payload.get("oof"), "oof", _OOF_FIELDS).get("folds"),
        "oof.folds",
    )
    folds = tuple(
        _parse_fold(raw_fold, index, labels)
        for index, raw_fold in enumerate(raw_folds)
    )
    if not folds:
        fail_contract("fold", "oof.folds", "at least one fold required")
    oof = object_with_fields(payload.get("oof"), "oof", _OOF_FIELDS)
    flattened = sorted(
        (
            (identity, target, probabilities, instance_id)
            for fold in folds
            for identity, target, probabilities, instance_id in zip(
                fold.identities,
                fold.targets,
                fold.probabilities,
                fold.instance_ids,
                strict=True,
            )
        ),
        key=lambda row: row[0],
    )
    oof_ids = integer_tuple(oof.get("indices"), "oof.indices")
    oof_targets = integer_tuple(oof.get("targets"), "oof.targets")
    oof_probabilities = probability_rows(
        oof.get("probabilities"), "oof.probabilities", labels
    )
    oof_instance_ids = _instance_ids(oof.get("instance_ids"), "oof.instance_ids")
    _strict_ascending(oof_ids, "oof.indices")
    expected_oof = tuple(flattened)
    if tuple(
        zip(oof_ids, oof_targets, oof_probabilities, oof_instance_ids, strict=True)
    ) != expected_oof:
        fail_contract("alignment", "oof", "fold and aggregate rows disagree")
    test = object_with_fields(payload.get("test"), "test", _TEST_FIELDS)
    test_ids = integer_tuple(test.get("indices"), "test.indices")
    test_probabilities = probability_rows(
        test.get("probabilities"), "test.probabilities", labels
    )
    test_instance_ids = _instance_ids(
        test.get("instance_ids"),
        "test.instance_ids",
    )
    _strict_ascending(test_ids, "test.indices")
    if len(test_ids) != len(test_probabilities) or len(test_ids) != len(test_instance_ids):
        fail_contract("alignment", "test", "row count mismatch")
    if set(oof_ids) & set(test_ids):
        fail_contract("overlap", "partitions", "OOF and test identities overlap")
    _validate_complete_partition(oof, len(oof_ids), "oof")
    _validate_complete_partition(test, len(test_ids), "test")
    dataset_digest = digest(payload.get("dataset_fingerprint"), "dataset_fingerprint")
    split_digest = digest(payload.get("split_fingerprint"), "split_fingerprint")
    expected_oof_alignment = partition_alignment(
        "oof",
        dataset_digest,
        split_digest,
        labels,
        oof_ids,
        oof_targets,
    )
    if (
        digest(oof.get("alignment_fingerprint"), "oof.alignment_fingerprint")
        != expected_oof_alignment
    ):
        fail_contract("alignment", "oof.alignment_fingerprint", "mismatch")
    target_json = text(
        test.get("targets_canonical_json"), "targets_canonical_json"
    )
    target_sha = digest(test.get("targets_sha256"), "targets_sha256")
    if hashlib.sha256(target_json.encode()).hexdigest() != target_sha:
        fail_contract("target_digest", "targets_sha256", "payload mismatch")
    source_commit = digest(payload.get("source_commit"), "source_commit", 40)
    selection = parse_selection(payload.get("selection"))
    if selection.source_commit != source_commit:
        fail_contract("source", "selection.source_commit", "artifact mismatch")
    return OrdinaryThreeWPredictionEvidence(
        member_name=member_name,
        model_identity=text(payload.get("model_identity"), "model_identity"),
        execution_kind="actual" if kind == "actual" else "synthetic_qa",
        claim_grade=kind == "actual",
        promotable=promotable,
        source_commit=source_commit,
        witness_sha256=digest(payload.get("witness_sha256"), "witness_sha256"),
        dataset_fingerprint=dataset_digest,
        split_fingerprint=split_digest,
        class_labels=labels,
        executed_config=parse_effective_execution(payload.get("executed_config")),
        selection=selection,
        folds=folds,
        heldout=HeldoutPrediction(
            test_ids,
            test_probabilities,
            labels,
            test_instance_ids,
        ),
        targets_canonical_json=target_json,
        targets_sha256=target_sha,
        oof_alignment_fingerprint=expected_oof_alignment,
        test_alignment_fingerprint=digest(
            test.get("alignment_fingerprint"), "test.alignment_fingerprint"
        ),
    )
