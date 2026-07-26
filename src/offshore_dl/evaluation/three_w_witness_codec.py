from __future__ import annotations

from collections import Counter

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue
from offshore_dl.evaluation.three_w_identity import split_fingerprint_from_payload
from offshore_dl.evaluation.three_w_prediction_contract import (
    BENCHMARK_WITNESS_SCHEMA_VERSION,
    CLASS_LABELS,
    ThreeWBenchmarkWitness,
    ThreeWFoldWitness,
    fail_contract,
)
from offshore_dl.evaluation.three_w_wire_fields import (
    array,
    digest,
    integer,
    integer_tuple,
    number,
    object_with_fields,
    text,
)

_WITNESS_FIELDS = frozenset(
    (
        "artifact_kind schema_version dataset_config_sha256 dataset_fingerprint "
        "split_fingerprint seed holdout oof class_labels training_ids heldout_ids "
        "fold_assignments"
    ).split()
)
_FOLD_FIELDS = frozenset(
    "fold_index training_ids validation_ids".split()
)


def _strict_ascending(values: tuple[int, ...], field: str) -> None:
    if not values or tuple(sorted(values)) != values or len(values) != len(set(values)):
        fail_contract("order", field, "nonempty ascending unique identities required")


def _fold(
    value: JsonValue,
    expected_index: int,
    training_ids: tuple[int, ...],
) -> ThreeWFoldWitness:
    payload = object_with_fields(
        value,
        f"fold_assignments[{expected_index}]",
        _FOLD_FIELDS,
    )
    fold_index = integer(payload.get("fold_index"), "fold_index")
    if fold_index != expected_index:
        fail_contract("fold", "fold_index", "contiguous ordered folds required")
    fold_training = integer_tuple(payload.get("training_ids"), "training_ids")
    validation = integer_tuple(payload.get("validation_ids"), "validation_ids")
    _strict_ascending(fold_training, "fold.training_ids")
    _strict_ascending(validation, "fold.validation_ids")
    if set(fold_training) & set(validation):
        fail_contract("overlap", "fold", "training and validation overlap")
    if tuple(sorted((*fold_training, *validation))) != training_ids:
        fail_contract("fold", "fold_assignments", "partition differs from train pool")
    return ThreeWFoldWitness(fold_index, fold_training, validation)


def split_payload(witness: ThreeWBenchmarkWitness) -> JsonObject:
    fold_payloads: list[JsonValue] = [
        {
            "fold_index": fold.fold_index,
            "training_ids": list(fold.training_ids),
            "validation_ids": list(fold.validation_ids),
        }
        for fold in witness.folds
    ]
    return {
        "schema_version": witness.schema_version,
        "dataset_fingerprint": witness.dataset_fingerprint,
        "seed": witness.seed,
        "holdout": {
            "fraction": witness.holdout_fraction,
            "mode": witness.holdout_mode,
        },
        "oof": {"folds": witness.oof_folds, "mode": witness.oof_mode},
        "class_labels": list(witness.class_labels),
        "training_ids": list(witness.training_ids),
        "heldout_ids": list(witness.heldout_ids),
        "fold_assignments": fold_payloads,
    }


def parse_benchmark_witness(value: JsonValue) -> ThreeWBenchmarkWitness:
    payload = object_with_fields(value, "witness", _WITNESS_FIELDS)
    if (
        text(payload.get("artifact_kind"), "artifact_kind")
        != "three_w_benchmark_witness"
    ):
        fail_contract("artifact_kind", "artifact_kind", "unexpected artifact")
    schema_version = integer(payload.get("schema_version"), "schema_version")
    if schema_version != BENCHMARK_WITNESS_SCHEMA_VERSION:
        fail_contract("schema", "schema_version", str(schema_version))
    holdout = object_with_fields(
        payload.get("holdout"),
        "holdout",
        frozenset({"fraction", "mode"}),
    )
    oof = object_with_fields(
        payload.get("oof"),
        "oof",
        frozenset({"folds", "mode"}),
    )
    labels = integer_tuple(payload.get("class_labels"), "class_labels")
    if labels != CLASS_LABELS:
        fail_contract("class", "class_labels", repr(labels))
    training_ids = integer_tuple(payload.get("training_ids"), "training_ids")
    heldout_ids = integer_tuple(payload.get("heldout_ids"), "heldout_ids")
    _strict_ascending(training_ids, "training_ids")
    _strict_ascending(heldout_ids, "heldout_ids")
    if set(training_ids) & set(heldout_ids):
        fail_contract("overlap", "partitions", "training and heldout overlap")
    raw_folds = array(payload.get("fold_assignments"), "fold_assignments")
    folds = tuple(
        _fold(raw_fold, index, training_ids)
        for index, raw_fold in enumerate(raw_folds)
    )
    fold_count = integer(oof.get("folds"), "oof.folds")
    if fold_count != len(folds):
        fail_contract("fold", "fold_assignments", "fold count mismatch")
    validation_counts = Counter(
        identity for fold in folds for identity in fold.validation_ids
    )
    if (
        tuple(sorted(validation_counts)) != training_ids
        or any(count != 1 for count in validation_counts.values())
    ):
        fail_contract("fold", "validation_ids", "exact OOF coverage required")
    witness = ThreeWBenchmarkWitness(
        schema_version=schema_version,
        dataset_config_sha256=digest(
            payload.get("dataset_config_sha256"), "dataset_config_sha256"
        ),
        dataset_fingerprint=digest(
            payload.get("dataset_fingerprint"), "dataset_fingerprint"
        ),
        split_fingerprint=digest(
            payload.get("split_fingerprint"), "split_fingerprint"
        ),
        seed=integer(payload.get("seed"), "seed"),
        holdout_fraction=number(holdout.get("fraction"), "holdout.fraction"),
        holdout_mode=text(holdout.get("mode"), "holdout.mode"),
        oof_folds=fold_count,
        oof_mode=text(oof.get("mode"), "oof.mode"),
        class_labels=labels,
        training_ids=training_ids,
        heldout_ids=heldout_ids,
        folds=folds,
    )
    if split_fingerprint_from_payload(split_payload(witness)) != witness.split_fingerprint:
        fail_contract("split", "split_fingerprint", "recomputation mismatch")
    return witness
