from __future__ import annotations

import json

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue
from offshore_dl.evaluation.three_w_effective_execution import (
    effective_execution_payload,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    PREDICTION_ARTIFACT_SCHEMA_VERSION,
    EnsembleEvaluation,
    FoldValidationPrediction,
    MethodEvaluation,
    OrdinaryThreeWPredictionEvidence,
    PredictionArtifactReceipt,
    SelectionReceipt,
    ThreeWBenchmarkWitness,
)


def canonical_file_bytes(payload: JsonObject) -> bytes:
    return (
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def witness_payload(witness: ThreeWBenchmarkWitness) -> JsonObject:
    folds: list[JsonValue] = [
        {
            "fold_index": fold.fold_index,
            "training_ids": list(fold.training_ids),
            "validation_ids": list(fold.validation_ids),
        }
        for fold in witness.folds
    ]
    return {
        "artifact_kind": "three_w_benchmark_witness",
        "schema_version": witness.schema_version,
        "dataset_config_sha256": witness.dataset_config_sha256,
        "dataset_fingerprint": witness.dataset_fingerprint,
        "split_fingerprint": witness.split_fingerprint,
        "seed": witness.seed,
        "holdout": {
            "fraction": witness.holdout_fraction,
            "mode": witness.holdout_mode,
        },
        "oof": {"folds": witness.oof_folds, "mode": witness.oof_mode},
        "class_labels": list(witness.class_labels),
        "training_ids": list(witness.training_ids),
        "heldout_ids": list(witness.heldout_ids),
        "fold_assignments": folds,
    }


def _selection_payload(selection: SelectionReceipt) -> JsonObject:
    counts = selection.state_counts
    return {
        "source_hpo_relative_path": selection.source_hpo_relative_path,
        "source_hpo_sha256": selection.source_hpo_sha256,
        "source_json_pointer": selection.source_json_pointer,
        "selection_json_pointer": selection.selection_json_pointer,
        "result_kind": selection.result_kind,
        "result_schema_version": selection.result_schema_version,
        "trial_metric_schema_version": selection.trial_metric_schema_version,
        "source_commit": selection.source_commit,
        "repository_snapshot_sha256": selection.repository_snapshot_sha256,
        "invocation_id": selection.invocation_id,
        "campaign_id": selection.campaign_id,
        "planned_trial_count": selection.planned_trial_count,
        "observed_trial_count": selection.observed_trial_count,
        "complete_trial_count": selection.complete_trial_count,
        "state_counts": {
            "COMPLETE": counts.complete,
            "PRUNED": counts.pruned,
            "FAIL": counts.fail,
            "RUNNING": counts.running,
            "WAITING": counts.waiting,
        },
        "best_trial_number": selection.best_trial_number,
        "selection_metric": selection.selection_metric,
        "best_value": selection.best_value,
        "best_params": selection.best_params,
        "planned_fold_count": selection.planned_fold_count,
        "observed_fold_count": selection.observed_fold_count,
        "effective_execution": effective_execution_payload(
            selection.effective_execution
        ),
    }


def _fold_payload(fold: FoldValidationPrediction) -> JsonObject:
    return {
        "fold_index": fold.fold_index,
        "indices": list(fold.identities),
        "targets": list(fold.targets),
        "probabilities": [list(row) for row in fold.probabilities],
        "observed_class_columns": list(fold.observed_class_columns),
        "instance_ids": list(fold.instance_ids),
    }


def prediction_evidence_payload(
    evidence: OrdinaryThreeWPredictionEvidence,
) -> JsonObject:
    folds: list[JsonValue] = [_fold_payload(fold) for fold in evidence.folds]
    oof_indices = tuple(
        sorted(identity for fold in evidence.folds for identity in fold.identities)
    )
    oof_targets_by_id = {
        identity: target
        for fold in evidence.folds
        for identity, target in zip(fold.identities, fold.targets, strict=True)
    }
    oof_probabilities_by_id = {
        identity: row
        for fold in evidence.folds
        for identity, row in zip(fold.identities, fold.probabilities, strict=True)
    }
    oof_instance_ids_by_id = {
        identity: instance_id
        for fold in evidence.folds
        for identity, instance_id in zip(
            fold.identities,
            fold.instance_ids,
            strict=True,
        )
    }
    planned_oof = len(oof_indices)
    planned_test = len(evidence.heldout.identities)
    return {
        "artifact_kind": "prediction_model_result",
        "prediction_artifact_schema_version": PREDICTION_ARTIFACT_SCHEMA_VERSION,
        "validation_status": "complete",
        "member_name": evidence.member_name,
        "model_identity": evidence.model_identity,
        "execution_kind": evidence.execution_kind,
        "claim_grade": evidence.claim_grade,
        "promotable": evidence.promotable,
        "source_commit": evidence.source_commit,
        "witness_sha256": evidence.witness_sha256,
        "dataset_fingerprint": evidence.dataset_fingerprint,
        "split_fingerprint": evidence.split_fingerprint,
        "class_labels": list(evidence.class_labels),
        "label_to_probability_column": [
            {"label": label, "column": column}
            for column, label in enumerate(evidence.class_labels)
        ],
        "executed_config": effective_execution_payload(evidence.executed_config),
        "selection": _selection_payload(evidence.selection),
        "oof": {
            "folds": folds,
            "indices": list(oof_indices),
            "targets": [oof_targets_by_id[identity] for identity in oof_indices],
            "probabilities": [
                list(oof_probabilities_by_id[identity]) for identity in oof_indices
            ],
            "instance_ids": [
                oof_instance_ids_by_id[identity] for identity in oof_indices
            ],
            "planned_count": planned_oof,
            "observed_count": planned_oof,
            "duplicate_count": 0,
            "coverage": 1.0,
            "alignment_fingerprint": evidence.oof_alignment_fingerprint,
        },
        "test": {
            "indices": list(evidence.heldout.identities),
            "targets_canonical_json": evidence.targets_canonical_json,
            "targets_sha256": evidence.targets_sha256,
            "probabilities": [list(row) for row in evidence.heldout.probabilities],
            "instance_ids": list(evidence.heldout.instance_ids),
            "planned_count": planned_test,
            "observed_count": planned_test,
            "duplicate_count": 0,
            "coverage": 1.0,
            "alignment_fingerprint": evidence.test_alignment_fingerprint,
        },
    }


def prediction_receipt_payload(receipt: PredictionArtifactReceipt) -> JsonObject:
    return {
        "relative_path": receipt.relative_path,
        "artifact_kind": receipt.artifact_kind,
        "schema_version": receipt.schema_version,
        "sha256": receipt.sha256,
        "witness_relative_path": receipt.witness_relative_path,
        "witness_sha256": receipt.witness_sha256,
        "source_hpo_relative_path": receipt.source_hpo_relative_path,
        "source_hpo_sha256": receipt.source_hpo_sha256,
    }


def _method_payload(method: MethodEvaluation) -> JsonObject:
    return {
        "class_labels": list(method.class_labels),
        "macro_f1": method.macro_f1,
        "confusion_matrix": [list(row) for row in method.confusion_matrix],
        "probabilities": [list(row) for row in method.probabilities],
    }


def evaluation_payload(evaluation: EnsembleEvaluation) -> JsonObject:
    members: list[JsonValue] = [
        {
            "name": member.name,
            "artifact_relative_path": member.artifact_relative_path,
            "artifact_sha256": member.artifact_sha256,
            "source_hpo_relative_path": member.source_hpo_relative_path,
            "source_hpo_sha256": member.source_hpo_sha256,
        }
        for member in evaluation.members
    ]
    return {
        "artifact_kind": "ensemble_result",
        "execution_kind": evaluation.execution_kind,
        "claim_grade": evaluation.claim_grade,
        "promotable": evaluation.promotable,
        "witness_sha256": evaluation.witness_sha256,
        "fitted_state_sha256": evaluation.fitted_state_sha256,
        "members": members,
        "stacking": _method_payload(evaluation.stacking),
        "majority": _method_payload(evaluation.majority),
        "soft": _method_payload(evaluation.soft),
    }
