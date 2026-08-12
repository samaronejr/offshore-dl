from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import pytest
from omegaconf import OmegaConf

from offshore_dl.evaluation import ensemble_runtime, three_w_delayed_targets
from offshore_dl.evaluation.prediction_artifact_io import (
    load_prediction_artifact,
    prediction_artifact_receipt,
    write_benchmark_witness,
    write_ensemble_evaluation,
    write_prediction_artifact,
)
from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_json_value,
)
from offshore_dl.evaluation.three_w_campaign_registry import (
    executed_config_identity,
    load_three_w_protocol,
    member_spec,
)
from offshore_dl.evaluation.three_w_claim_pipeline import (
    run_claim_pipeline,
    run_nonclaim_pipeline,
)
from offshore_dl.evaluation.three_w_ensemble_loader import load_claim_ensemble
from offshore_dl.evaluation.three_w_identity import (
    canonical_json_bytes,
    partition_alignment,
)
from offshore_dl.evaluation.three_w_prediction_builder import (
    build_synthetic_prediction_draft,
    finalize_synthetic_prediction_evidence,
    sorted_fold_prediction,
    sorted_heldout_prediction_with_targets,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    REQUIRED_MEMBER_NAMES,
    AlignedMemberProbabilities,
    DelayedTargets,
    EncodedMemberTargets,
    EnsembleInputs,
    PredictionContractError,
    SyntheticThreeWPredictionDraft,
    ThreeWBenchmarkWitness,
    ThreeWFoldWitness,
)
from offshore_dl.evaluation.three_w_summary_receipt import build_selection_receipt
from offshore_dl.evaluation.three_w_effective_execution import (
    effective_execution_payload,
)
from offshore_dl.evaluation.three_w_wire_payload import (
    canonical_file_bytes,
)
from offshore_dl.training.hpo_artifact_writer import atomic_write_json
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from offshore_dl.training.hpo_summary_publication import complete_summary_row
from tests.fkmad_canonical_fixtures import canonical_hpo_result

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = REPOSITORY_ROOT / "configs/ensembles/3w_stacking.yaml"
DATASET_DIGEST = "6a4115bcc69a9c8e3adbd58ea5ffbf906672eaffd43ed279acb0a07a7e526414"
SPLIT_DIGEST = "24a3286d2d7588150b551c258ece15ee4fe762090d390541aef9f9e4b0dce7f3"
TRAIN_IDS = (11, 12, 13, 14, 15)
HELDOUT_IDS = (21, 22, 23)
SELECTED_KWARGS: JsonObject = {"learning_rate": 0.001}
FINAL_KWARGS: JsonObject = {"learning_rate": 0.001}
MalformedCase = Literal[
    "boolean_count",
    "class_mapping",
    "duplicate",
    "extra",
    "legacy",
    "malformed_json",
    "missing",
    "nan",
    "nonfinite_probability",
    "overlap",
    "reordered",
    "stale_alignment",
    "stale_coverage",
    "target_digest",
    "wrong_kind",
    "wrong_version",
    "wrong_width",
]


@dataclass(frozen=True, slots=True)
class _CodecCampaign:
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
            tuple(identifier for offset, identifier in enumerate(TRAIN_IDS) if offset != index),
            (TRAIN_IDS[index],),
        )
        for index in range(5)
    )
    split_payload: JsonObject = {
        "schema_version": 1,
        "dataset_fingerprint": DATASET_DIGEST,
        "seed": 42,
        "holdout": {"fraction": 0.2, "mode": "stratified_group"},
        "oof": {"folds": 5, "mode": "stratified_group"},
        "class_labels": list(CLASS_LABELS),
        "training_ids": list(TRAIN_IDS),
        "heldout_ids": list(HELDOUT_IDS),
        "fold_assignments": [
            {
                "fold_index": fold.fold_index,
                "training_ids": list(fold.training_ids),
                "validation_ids": list(fold.validation_ids),
            }
            for fold in folds
        ],
    }
    from offshore_dl.evaluation.three_w_identity import split_fingerprint_from_payload

    return ThreeWBenchmarkWitness(
        1,
        "a" * 64,
        DATASET_DIGEST,
        split_fingerprint_from_payload(split_payload),
        42,
        0.2,
        "stratified_group",
        5,
        "stratified_group",
        CLASS_LABELS,
        TRAIN_IDS,
        HELDOUT_IDS,
        folds,
    )


def _synthetic_draft(
    member_name: str,
    marker: int = 0,
    score_columns: tuple[int, ...] = CLASS_LABELS,
) -> SyntheticThreeWPredictionDraft:
    witness = _witness()
    def probabilities_for(target: int) -> tuple[float, ...]:
        full_row = _probability(target, marker)
        selected = tuple(full_row[label] for label in score_columns)
        if score_columns == CLASS_LABELS:
            return selected
        total = sum(selected)
        return tuple(value / total for value in selected)

    folds = tuple(
        sorted_fold_prediction(
            fold.fold_index,
            fold.validation_ids,
            (fold.fold_index,),
            (probabilities_for(fold.fold_index),),
            score_columns,
            (f"instance-{fold.fold_index}",),
        )
        for fold in witness.folds
    )
    heldout_targets = (0, 1, 2)
    heldout, sorted_targets = sorted_heldout_prediction_with_targets(
        witness.heldout_ids,
        heldout_targets,
        tuple(
            probabilities_for(target)
            for target in heldout_targets
        ),
        score_columns,
        tuple(f"instance-{target}" for target in heldout_targets),
    )
    spec = member_spec(member_name)
    return build_synthetic_prediction_draft(
        member_name,
        spec.model_identity,
        witness,
        executed_config_identity(
            spec,
            selected_hpo_kwargs=SELECTED_KWARGS,
            final_model_kwargs=FINAL_KWARGS,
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
        best_params=SELECTED_KWARGS,
        test_metrics={"f1_macro": 0.80, "accuracy": 0.80},
        n_train=len(TRAIN_IDS),
        n_test=len(HELDOUT_IDS),
    )
    payload["source_commit"] = "1" * 40
    payload["repository_snapshot_sha256"] = "2" * 64
    payload["campaign_id"] = "synthetic-codec-only"
    hpo = payload["hpo"]
    assert is_json_object(hpo)
    hpo["invocation_id"] = "synthetic-codec-only"
    snapshot = executed_config_identity(
        member_spec(member_name),
        selected_hpo_kwargs=SELECTED_KWARGS,
        final_model_kwargs=FINAL_KWARGS,
    )
    payload["best_kwargs"] = FINAL_KWARGS
    payload["effective_execution"] = effective_execution_payload(snapshot)
    return payload


def _write_synthetic_codec_campaign(
    root: Path,
    score_columns: tuple[int, ...] = CLASS_LABELS,
    *,
    actual: bool = False,
) -> _CodecCampaign:
    protocol = load_three_w_protocol()
    witness = _witness()
    witness_sha = write_benchmark_witness(root, protocol.witness_path, witness)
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
        evidence = finalize_synthetic_prediction_evidence(
            _synthetic_draft(member_name, marker, score_columns),
            selection,
            "1" * 40,
            witness_sha,
        )
        if actual:
            evidence = replace(
                evidence,
                execution_kind="actual",
                claim_grade=True,
                promotable=True,
            )
        relative = protocol.members[marker].artifact_path
        sidecar_sha = write_prediction_artifact(root, relative, evidence)
        receipt = prediction_artifact_receipt(
            relative,
            sidecar_sha,
            protocol.witness_path,
            evidence,
        )
        rows[member_name] = complete_summary_row(artifact, receipt)
        sidecars.append(root / relative)
    atomic_write_json(summary_path, rows)
    return _CodecCampaign(
        root,
        root / protocol.witness_path,
        tuple(sidecars),
    )


def test_ensemble_loader_rejects_truthful_subset_columns_without_zero_fill(
    tmp_path: Path,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(
            Path(directory),
            (0, 2),
            actual=True,
        )

        with pytest.raises(PredictionContractError) as raised:
            _ = load_claim_ensemble(
                PROTOCOL_PATH,
                campaign.root,
                campaign.witness_path,
            )

        assert raised.value.code == "score_columns"
        assert raised.value.field == "random_forest"


def test_prediction_artifact_protocol_declares_v4_subset_column_contract() -> None:
    protocol = load_three_w_protocol()

    assert protocol.prediction_artifact_schema_version == 4
    assert all(member.artifact_path.endswith(".prediction.v4.json") for member in protocol.members)


def test_prediction_artifact_v2_is_rejected_with_typed_version_error(
    tmp_path: Path,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(Path(directory))
        sidecar = campaign.sidecars[0]
        payload = parse_json_value(sidecar.read_text(encoding="utf-8"))
        assert is_json_object(payload)
        payload["prediction_artifact_schema_version"] = 2
        _ = sidecar.write_bytes(canonical_file_bytes(payload))

        with pytest.raises(PredictionContractError) as raised:
            _ = load_prediction_artifact(sidecar)

        assert raised.value.code == "unsupported_schema_version"
        assert raised.value.field == "prediction_artifact_schema_version"


def _runtime_inputs(
    targets: tuple[int, ...] = (0, 1, 2),
) -> tuple[EnsembleInputs, DelayedTargets]:
    oof_targets = (0, 1, 2, 3, 4)
    members = tuple(
        AlignedMemberProbabilities(
            name,
            member_spec(name).model_identity,
            f"prediction_artifacts/{name}.prediction.v4.json",
            hashlib.sha256(name.encode()).hexdigest(),
            f"{name}.json",
            hashlib.sha256(f"source:{name}".encode()).hexdigest(),
            tuple(
                _probability(target, marker)
                for target in oof_targets
            ),
            tuple(_probability(target, marker) for target in targets),
        )
        for marker, name in enumerate(REQUIRED_MEMBER_NAMES)
    )
    inputs = EnsembleInputs(
        CLASS_LABELS,
        TRAIN_IDS,
        oof_targets,
        HELDOUT_IDS,
        members,
    )
    document = canonical_json_bytes(list(targets)).decode()
    digest = hashlib.sha256(document.encode()).hexdigest()
    alignment = partition_alignment(
        "test",
        DATASET_DIGEST,
        SPLIT_DIGEST,
        CLASS_LABELS,
        HELDOUT_IDS,
        targets,
    )
    delayed = DelayedTargets(
        DATASET_DIGEST,
        SPLIT_DIGEST,
        CLASS_LABELS,
        HELDOUT_IDS,
        tuple(
            EncodedMemberTargets(name, document, digest, alignment)
            for name in REQUIRED_MEMBER_NAMES
        ),
    )
    return inputs, delayed


def test_exact_four_synthetic_qa_pipeline_is_deterministic_and_nonclaim() -> None:
    first = run_nonclaim_pipeline(*_runtime_inputs(), "3" * 64)
    second = run_nonclaim_pipeline(*_runtime_inputs(), "3" * 64)
    assert first == second
    assert tuple(member.name for member in first.members) == REQUIRED_MEMBER_NAMES
    assert first.execution_kind == "synthetic_qa"
    assert first.claim_grade is False
    assert first.promotable is False
    assert len(first.stacking.confusion_matrix) == len(CLASS_LABELS)
    assert len(first.majority.confusion_matrix) == len(CLASS_LABELS)
    assert len(first.soft.confusion_matrix) == len(CLASS_LABELS)


def test_claim_runtime_rejects_synthetic_sidecar_before_labels_or_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(Path(directory))
        target_reads: list[str] = []

        def record_target_access(_targets: DelayedTargets) -> tuple[int, ...]:
            target_reads.append("targets")
            return ()

        monkeypatch.setattr(
            three_w_delayed_targets,
            "decode_delayed_targets",
            record_target_access,
        )
        output = campaign.root / "ensemble.json"
        with pytest.raises(PredictionContractError) as raised:
            _ = run_claim_pipeline(
                PROTOCOL_PATH,
                campaign.root,
                campaign.witness_path,
                output,
            )
        assert raised.value.code == "synthetic"
        assert target_reads == []
        assert not output.exists()


def test_claim_runtime_requires_summary_before_fit_or_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(Path(directory))
        (campaign.root / "summary.json").unlink()
        fit_calls: list[str] = []

        def record_fit(
            self: ensemble_runtime.ExactOOFStacker,
            features: ensemble_runtime.FeatureRows,
            targets: tuple[int, ...],
            labels: tuple[int, ...],
        ) -> None:
            del self, features, targets, labels
            fit_calls.append("fit")

        monkeypatch.setattr(ensemble_runtime.ExactOOFStacker, "fit", record_fit)
        output = campaign.root / "ensemble.json"
        with pytest.raises(PredictionContractError):
            _ = run_claim_pipeline(
                PROTOCOL_PATH,
                campaign.root,
                campaign.witness_path,
                output,
            )
        assert fit_calls == []
        assert not output.exists()


@pytest.mark.parametrize("case", ("missing", "extra", "duplicate", "reordered"))
def test_claim_runtime_requires_exact_ordered_four_summary_rows(
    tmp_path: Path,
    case: str,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(Path(directory))
        summary_path = campaign.root / "summary.json"
        summary = parse_json_value(summary_path.read_text(encoding="utf-8"))
        assert is_json_object(summary)
        if case == "missing":
            _ = summary.pop("mambasl")
        elif case == "extra":
            summary["lstm"] = copy.deepcopy(summary["mambasl"])
        elif case == "duplicate":
            summary["random_forest_copy"] = copy.deepcopy(summary["random_forest"])
        else:
            summary = {name: summary[name] for name in reversed(REQUIRED_MEMBER_NAMES)}
        _ = summary_path.write_text(
            json.dumps(summary, allow_nan=False),
            encoding="utf-8",
        )
        with pytest.raises(PredictionContractError) as raised:
            _ = load_claim_ensemble(
                PROTOCOL_PATH,
                campaign.root,
                campaign.witness_path,
            )
        assert raised.value.code == "summary"


@pytest.mark.parametrize("duplicate_depth", ("top_level", "nested"))
def test_claim_loader_rejects_raw_duplicate_json_members_at_every_depth(
    tmp_path: Path,
    duplicate_depth: str,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(Path(directory), actual=True)
        summary_path = campaign.root / "summary.json"
        summary = parse_json_value(summary_path.read_text(encoding="utf-8"))
        assert is_json_object(summary)
        member_name = "random_forest"
        member = summary[member_name]
        assert is_json_object(member)
        encoded_members: list[str] = []
        for name, value in summary.items():
            encoded_value = json.dumps(
                value,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
            if duplicate_depth == "nested" and name == member_name:
                nested_name, nested_value = next(iter(member.items()))
                encoded_value = (
                    encoded_value[:-1]
                    + ","
                    + json.dumps(nested_name)
                    + ":"
                    + json.dumps(nested_value, allow_nan=False)
                    + "}"
                )
            encoded_members.append(json.dumps(name) + ":" + encoded_value)
        if duplicate_depth == "top_level":
            encoded_members.append(
                json.dumps(member_name)
                + ":"
                + json.dumps(
                    member,
                    allow_nan=False,
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
        _ = summary_path.write_text(
            "{" + ",".join(encoded_members) + "}",
            encoding="utf-8",
        )

        with pytest.raises(PredictionContractError) as raised:
            _ = load_claim_ensemble(
                PROTOCOL_PATH,
                campaign.root,
                campaign.witness_path,
            )

        assert raised.value.code == "json"
        assert "duplicate JSON object member" in raised.value.detail


def test_summary_digest_detects_raw_sidecar_tampering_before_fit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(Path(directory))
        _ = campaign.sidecars[0].write_bytes(
            campaign.sidecars[0].read_bytes() + b" "
        )
        fit_calls: list[str] = []
        original_fit = ensemble_runtime.ExactOOFStacker.fit

        def recording_fit(
            self: ensemble_runtime.ExactOOFStacker,
            features: ensemble_runtime.FeatureRows,
            targets: tuple[int, ...],
            labels: tuple[int, ...],
        ) -> None:
            fit_calls.append("fit")
            original_fit(self, features, targets, labels)

        monkeypatch.setattr(ensemble_runtime.ExactOOFStacker, "fit", recording_fit)
        output = campaign.root / "ensemble.json"
        with pytest.raises(PredictionContractError) as raised:
            _ = run_claim_pipeline(
                PROTOCOL_PATH,
                campaign.root,
                campaign.witness_path,
                output,
            )
        assert raised.value.code == "artifact_digest"
        assert fit_calls == []
        assert not output.exists()


def test_alignment_fingerprints_are_member_independent_but_sidecars_are_not(
    tmp_path: Path,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(Path(directory))
        first, first_sha256 = load_prediction_artifact(campaign.sidecars[0])
        second, second_sha256 = load_prediction_artifact(campaign.sidecars[1])
        summary = parse_json_value(
            (campaign.root / "summary.json").read_text(encoding="utf-8")
        )
        assert is_json_object(summary)
        first_row = summary["random_forest"]
        assert is_json_object(first_row)

        assert first.member_name != second.member_name
        assert first.executed_config != second.executed_config
        assert first.executed_config == first.selection.effective_execution
        assert first_row["effective_execution"] == (
            effective_execution_payload(first.executed_config)
        )
        assert first.selection != second.selection
        assert first.folds[0].probabilities != second.folds[0].probabilities
        assert first.oof_alignment_fingerprint == second.oof_alignment_fingerprint
        assert first.test_alignment_fingerprint == second.test_alignment_fingerprint
        assert first_sha256 != second_sha256


@pytest.mark.parametrize(
    "field",
    ("effective_config", "selected_hpo_kwargs", "final_model_kwargs"),
)
def test_sidecar_rejects_effective_execution_snapshot_mutation(
    tmp_path: Path,
    field: str,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(Path(directory))
        sidecar_path = campaign.sidecars[0]
        payload = parse_json_value(sidecar_path.read_text(encoding="utf-8"))
        assert is_json_object(payload)
        execution = payload["executed_config"]
        assert is_json_object(execution)
        section = execution[field]
        assert is_json_object(section)
        section["r15_mutation"] = 1
        _ = sidecar_path.write_bytes(canonical_file_bytes(payload))
        with pytest.raises(PredictionContractError) as raised:
            _ = load_prediction_artifact(sidecar_path)
        assert raised.value.code == "config_digest"


@pytest.mark.parametrize("mutation", ("selected", "final"))
def test_hpo_source_kwarg_drift_cannot_issue_selection_receipt(
    tmp_path: Path,
    mutation: str,
) -> None:
    source_path = tmp_path / "random_forest.json"
    payload = _source_payload("random_forest")
    hpo = payload["hpo"]
    assert is_json_object(hpo)
    if mutation == "selected":
        changed: JsonObject = {"learning_rate": 0.002}
        hpo["best_params"] = changed
        best_trial = hpo["best_trial"]
        assert isinstance(best_trial, int)
        trials = hpo["trials"]
        assert isinstance(trials, list)
        selected = next(
            trial
            for trial in trials
            if is_json_object(trial) and trial.get("number") == best_trial
        )
        selected["params"] = changed
    else:
        payload["best_kwargs"] = {"learning_rate": 0.002}
    _ = source_path.write_text(
        json.dumps(payload, allow_nan=False),
        encoding="utf-8",
    )
    with pytest.raises(PredictionContractError) as raised:
        _ = build_selection_receipt(
            SummaryArtifact(
                "random_forest",
                "3w",
                tmp_path / "summary.json",
                source_path,
            )
        )
    assert raised.value.code == "config_binding"


def test_loader_rejects_summary_effective_execution_mutation(
    tmp_path: Path,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(Path(directory))
        summary_path = campaign.root / "summary.json"
        summary = parse_json_value(summary_path.read_text(encoding="utf-8"))
        assert is_json_object(summary)
        row = summary["random_forest"]
        assert is_json_object(row)
        execution = row["effective_execution"]
        assert is_json_object(execution)
        final_kwargs = execution["final_model_kwargs"]
        assert is_json_object(final_kwargs)
        final_kwargs["learning_rate"] = 0.002
        atomic_write_json(summary_path, summary)
        output = campaign.root / "ensemble.json"
        with pytest.raises(PredictionContractError) as raised:
            _ = load_claim_ensemble(
                PROTOCOL_PATH,
                campaign.root,
                campaign.witness_path,
            )
        assert raised.value.code == "config_digest"
        assert not output.exists()


@pytest.mark.parametrize("member_index", (0, 1))
@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    (
        ("target", "alignment"),
        ("identity", "alignment"),
        ("class", "class"),
        ("split", "alignment"),
    ),
)
def test_each_member_sidecar_codec_rejects_alignment_semantic_mutation(
    tmp_path: Path,
    member_index: int,
    mutation: str,
    expected_code: str,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(Path(directory))
        sidecar_path = campaign.sidecars[member_index]
        payload = parse_json_value(sidecar_path.read_text(encoding="utf-8"))
        assert is_json_object(payload)
        oof = payload["oof"]
        assert is_json_object(oof)
        if mutation == "target":
            targets = oof["targets"]
            assert isinstance(targets, list)
            targets[0] = 9
        elif mutation == "identity":
            indices = oof["indices"]
            assert isinstance(indices, list)
            indices[0] = TRAIN_IDS[0] - 1
        elif mutation == "class":
            payload["class_labels"] = list(reversed(CLASS_LABELS))
        else:
            payload["split_fingerprint"] = "f" * 64
        mutated = canonical_file_bytes(payload)
        _ = sidecar_path.write_bytes(mutated)
        output = campaign.root / "ensemble.json"
        with pytest.raises(PredictionContractError) as raised:
            loaded = load_prediction_artifact(sidecar_path)
            _ = output.write_text(str(loaded), encoding="utf-8")
        assert raised.value.code == expected_code
        assert not output.exists()


def _mutate_payload(payload: JsonObject, case: MalformedCase) -> bytes:
    if case == "malformed_json":
        return b"{"
    if case == "nan":
        return b'{"value":NaN}'
    oof = payload["oof"]
    test = payload["test"]
    assert is_json_object(oof)
    assert is_json_object(test)
    if case == "boolean_count":
        oof["observed_count"] = True
    elif case == "class_mapping":
        folds = oof["folds"]
        assert isinstance(folds, list)
        fold = folds[0]
        assert isinstance(fold, dict)
        fold["observed_class_columns"] = [0, 0]
    elif case == "duplicate":
        folds = oof["folds"]
        assert isinstance(folds, list)
        fold = folds[0]
        assert isinstance(fold, dict)
        fold["indices"] = [TRAIN_IDS[0], TRAIN_IDS[0]]
        fold["targets"] = [0, 0]
        fold["probabilities"] = [
            list(_probability(0)),
            list(_probability(0)),
        ]
    elif case == "extra":
        payload["unexpected"] = True
    elif case == "legacy":
        payload["prediction_artifact_schema_version"] = 2
    elif case == "missing":
        _ = payload.pop("selection")
    elif case == "nonfinite_probability":
        folds = oof["folds"]
        assert isinstance(folds, list)
        fold = folds[0]
        assert isinstance(fold, dict)
        probabilities = fold["probabilities"]
        assert isinstance(probabilities, list)
        row = probabilities[0]
        assert isinstance(row, list)
        row[0] = "__NONFINITE_PROBABILITY__"
        strict_payload = json.dumps(
            payload,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
        return strict_payload.replace(
            b'"__NONFINITE_PROBABILITY__"',
            b"Infinity",
            1,
        )
    elif case == "overlap":
        test["indices"] = [TRAIN_IDS[0], *HELDOUT_IDS[1:]]
    elif case == "reordered":
        indices = oof["indices"]
        targets = oof["targets"]
        assert isinstance(indices, list)
        assert isinstance(targets, list)
        indices[0], indices[1] = indices[1], indices[0]
        targets[0], targets[1] = targets[1], targets[0]
    elif case == "stale_alignment":
        oof["alignment_fingerprint"] = "0" * 64
    elif case == "stale_coverage":
        oof["coverage"] = 0.5
    elif case == "target_digest":
        test["targets_sha256"] = "0" * 64
    elif case == "wrong_kind":
        payload["artifact_kind"] = "ensemble_result"
    elif case == "wrong_version":
        payload["prediction_artifact_schema_version"] = 99
    elif case == "wrong_width":
        probabilities = test["probabilities"]
        assert isinstance(probabilities, list)
        row = probabilities[0]
        assert isinstance(row, list)
        _ = row.pop()
    return canonical_file_bytes(payload)


@pytest.mark.parametrize(
    ("case", "expected_code"),
    (
        ("boolean_count", "type"),
        ("class_mapping", "class"),
        ("duplicate", "order"),
        ("extra", "fields"),
        ("legacy", "unsupported_schema_version"),
        ("malformed_json", "json"),
        ("missing", "fields"),
        ("nan", "json_constant"),
        ("nonfinite_probability", "json_constant"),
        ("overlap", "overlap"),
        ("reordered", "order"),
        ("stale_alignment", "alignment"),
        ("stale_coverage", "coverage"),
        ("target_digest", "target_digest"),
        ("wrong_kind", "artifact_kind"),
        ("wrong_version", "unsupported_schema_version"),
        ("wrong_width", "probability_width"),
    ),
)
def test_strict_codec_rejects_malformed_synthetic_nonclaim_sidecars(
    tmp_path: Path,
    case: MalformedCase,
    expected_code: str,
) -> None:
    with TemporaryDirectory(dir=tmp_path) as directory:
        campaign = _write_synthetic_codec_campaign(Path(directory))
        path = campaign.sidecars[0]
        payload = parse_json_value(path.read_text(encoding="utf-8"))
        assert is_json_object(payload)
        _ = path.write_bytes(_mutate_payload(payload, case))
        output = campaign.root / "output.json"
        with pytest.raises(PredictionContractError) as raised:
            loaded = load_prediction_artifact(path)
            _ = output.write_text(str(loaded), encoding="utf-8")
        assert raised.value.code == expected_code
        assert not output.exists()


@pytest.mark.parametrize(
    "invalid_path",
    (
        "../escape.json",
        "/tmp/escape.json",
        "C:\\escape.json",
        "prediction_artifacts/renamed.json",
    ),
)
def test_protocol_rejects_unapproved_member_paths(
    tmp_path: Path,
    invalid_path: str,
) -> None:
    raw = OmegaConf.to_container(OmegaConf.load(PROTOCOL_PATH), resolve=True)
    value = parse_json_value(json.dumps(raw, allow_nan=False))
    assert is_json_object(value)
    members = value["members"]
    assert isinstance(members, list)
    first = members[0]
    assert isinstance(first, dict)
    first["artifact_path"] = invalid_path
    path = tmp_path / "protocol.yaml"
    _ = OmegaConf.save(OmegaConf.create(value), path)
    with pytest.raises(PredictionContractError):
        _ = load_three_w_protocol(path)


def test_symbolic_link_output_is_rejected_without_target_mutation(
    tmp_path: Path,
) -> None:
    inputs, delayed = _runtime_inputs()
    evaluation = run_nonclaim_pipeline(inputs, delayed, "3" * 64)
    target = tmp_path / "target.json"
    _ = target.write_text("unchanged", encoding="utf-8")
    output = tmp_path / "ensemble.json"
    os.symlink(target, output)
    with pytest.raises(PredictionContractError) as raised:
        _ = write_ensemble_evaluation(output, evaluation)
    assert raised.value.code == "nofollow"
    assert target.read_text(encoding="utf-8") == "unchanged"
