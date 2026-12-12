from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from offshore_dl.evaluation.prediction_artifact_io import (
    prediction_artifact_receipt,
    write_benchmark_witness,
    write_prediction_artifact,
)
from offshore_dl.evaluation.scalar_metric import JsonObject
from offshore_dl.evaluation.three_w_campaign_registry import (
    executed_config_identity,
    load_three_w_protocol,
    member_spec,
)
from offshore_dl.evaluation.three_w_effective_execution import (
    effective_execution_payload,
)
from offshore_dl.evaluation.three_w_identity import split_fingerprint_from_payload
from offshore_dl.evaluation.three_w_prediction_builder import (
    build_synthetic_prediction_draft,
    finalize_synthetic_prediction_evidence,
    sorted_fold_prediction,
    sorted_heldout_prediction_with_targets,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    REQUIRED_MEMBER_NAMES,
    SyntheticThreeWPredictionDraft,
    ThreeWBenchmarkWitness,
    ThreeWFoldWitness,
)
from offshore_dl.evaluation.three_w_summary_receipt import build_selection_receipt
from offshore_dl.training.hpo_artifact_writer import atomic_write_json
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from offshore_dl.training.hpo_summary_publication import complete_summary_row
from tests.fkmad_canonical_fixtures import canonical_hpo_result

_DATASET_DIGEST: Final = (
    "6a4115bcc69a9c8e3adbd58ea5ffbf906672eaffd43ed279acb0a07a7e526414"
)
_TRAIN_IDS: Final = (11, 12, 13, 14, 15)
_HELDOUT_IDS: Final = (21, 22, 23)
_SELECTED_KWARGS: Final[JsonObject] = {"learning_rate": 0.001}
_FINAL_KWARGS: Final[JsonObject] = {"learning_rate": 0.001}


@dataclass(frozen=True, slots=True)
class CodecCampaign:
    root: Path
    witness_path: Path
    sidecars: tuple[Path, ...]


def _probability(label: int, marker: int = 0) -> tuple[float, ...]:
    winner = (label + marker) % len(CLASS_LABELS)
    return tuple(0.91 if column == winner else 0.01 for column in CLASS_LABELS)


def _witness() -> ThreeWBenchmarkWitness:
    folds = tuple(
        ThreeWFoldWitness(
            index,
            tuple(
                identifier
                for offset, identifier in enumerate(_TRAIN_IDS)
                if offset != index
            ),
            (_TRAIN_IDS[index],),
        )
        for index in range(5)
    )
    split_payload: JsonObject = {
        "schema_version": 1,
        "dataset_fingerprint": _DATASET_DIGEST,
        "seed": 42,
        "holdout": {"fraction": 0.2, "mode": "stratified_group"},
        "oof": {"folds": 5, "mode": "stratified_group"},
        "class_labels": list(CLASS_LABELS),
        "training_ids": list(_TRAIN_IDS),
        "heldout_ids": list(_HELDOUT_IDS),
        "fold_assignments": [
            {
                "fold_index": fold.fold_index,
                "training_ids": list(fold.training_ids),
                "validation_ids": list(fold.validation_ids),
            }
            for fold in folds
        ],
    }
    return ThreeWBenchmarkWitness(
        1,
        "a" * 64,
        _DATASET_DIGEST,
        split_fingerprint_from_payload(split_payload),
        42,
        0.2,
        "stratified_group",
        5,
        "stratified_group",
        CLASS_LABELS,
        _TRAIN_IDS,
        _HELDOUT_IDS,
        folds,
    )


def _synthetic_draft(member_name: str, marker: int) -> SyntheticThreeWPredictionDraft:
    witness = _witness()
    folds = tuple(
        sorted_fold_prediction(
            fold.fold_index,
            fold.validation_ids,
            (fold.fold_index,),
            (_probability(fold.fold_index, marker),),
            CLASS_LABELS,
            (f"instance-{fold.fold_index}",),
        )
        for fold in witness.folds
    )
    heldout_targets = (0, 1, 2)
    heldout, sorted_targets = sorted_heldout_prediction_with_targets(
        witness.heldout_ids,
        heldout_targets,
        tuple(_probability(target, marker) for target in heldout_targets),
        CLASS_LABELS,
        tuple(f"instance-{target}" for target in heldout_targets),
    )
    spec = member_spec(member_name)
    return build_synthetic_prediction_draft(
        member_name,
        spec.model_identity,
        witness,
        executed_config_identity(
            spec,
            selected_hpo_kwargs=_SELECTED_KWARGS,
            final_model_kwargs=_FINAL_KWARGS,
        ),
        folds,
        heldout,
        sorted_targets,
    )


def _source_payload(member_name: str) -> JsonObject:
    payload = canonical_hpo_result(
        "f1_macro",
        trial_values=(0.80, 0.81, 0.82, 0.83, 0.84),
        final_cv_values=(0.80, 0.81, 0.82, 0.83, 0.84),
        best_params=_SELECTED_KWARGS,
        test_metrics={"f1_macro": 0.80, "accuracy": 0.80},
        n_train=len(_TRAIN_IDS),
        n_test=len(_HELDOUT_IDS),
    )
    payload["source_commit"] = "1" * 40
    payload["repository_snapshot_sha256"] = "2" * 64
    payload["campaign_id"] = "synthetic-codec-only"
    hpo = payload["hpo"]
    assert isinstance(hpo, dict), "fixture HPO section is missing"
    hpo["invocation_id"] = "synthetic-codec-only"
    snapshot = executed_config_identity(
        member_spec(member_name),
        selected_hpo_kwargs=_SELECTED_KWARGS,
        final_model_kwargs=_FINAL_KWARGS,
    )
    payload["best_kwargs"] = _FINAL_KWARGS
    payload["effective_execution"] = effective_execution_payload(snapshot)
    return payload


def write_synthetic_codec_campaign(root: Path) -> CodecCampaign:
    protocol = load_three_w_protocol()
    witness_sha256 = write_benchmark_witness(root, protocol.witness_path, _witness())
    summary_path = root / protocol.receipt_path
    rows: JsonObject = {}
    sidecars: list[Path] = []
    for marker, member_name in enumerate(REQUIRED_MEMBER_NAMES):
        source_path = root / f"{member_name}.json"
        _ = source_path.write_text(
            json.dumps(_source_payload(member_name), allow_nan=False),
            encoding="utf-8",
        )
        artifact = SummaryArtifact(member_name, "3w", summary_path, source_path)
        selection = build_selection_receipt(artifact)
        evidence = replace(
            finalize_synthetic_prediction_evidence(
                _synthetic_draft(member_name, marker),
                selection,
                "1" * 40,
                witness_sha256,
            ),
            execution_kind="actual",
            claim_grade=True,
            promotable=True,
        )
        relative = protocol.members[marker].artifact_path
        sidecar_sha256 = write_prediction_artifact(root, relative, evidence)
        receipt = prediction_artifact_receipt(
            relative,
            sidecar_sha256,
            protocol.witness_path,
            evidence,
        )
        rows[member_name] = complete_summary_row(artifact, receipt)
        sidecars.append(root / relative)
    atomic_write_json(summary_path, rows)
    return CodecCampaign(
        root,
        root / protocol.witness_path,
        tuple(sidecars),
    )
