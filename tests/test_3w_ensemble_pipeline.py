from __future__ import annotations

import hashlib
from typing import final

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import Dataset
from typing_extensions import override

from offshore_dl.evaluation import (
    ensemble_runtime,
    metrics,
    three_w_delayed_targets,
)
from offshore_dl.evaluation.ensemble_runtime import (
    ExactOOFStacker,
    FeatureRows,
    compute_ensemble_probabilities,
    evaluate_ensemble_probabilities,
)
from offshore_dl.evaluation.three_w_campaign_registry import member_spec
from offshore_dl.evaluation.three_w_claim_pipeline import run_nonclaim_pipeline
from offshore_dl.evaluation.three_w_identity import (
    canonical_json_bytes,
    partition_alignment,
)
from offshore_dl.evaluation.three_w_prediction_contract import (
    CLASS_LABELS,
    REQUIRED_MEMBER_NAMES,
    AlignedMemberProbabilities,
    ConfusionMatrix,
    DelayedTargets,
    EncodedMemberTargets,
    EnsembleInputs,
    EnsemblePredictionRun,
    PredictionContractError,
    ProbabilityRows,
    ThreeWBenchmarkWitness,
    ThreeWFoldWitness,
    ThreeWPredictionMaterial,
)
from offshore_dl.evaluation.three_w_split_authority import (
    FoldIndices,
    ThreeWProducerPlan,
)
from offshore_dl.models.dummy import DummyModel
from offshore_dl.training.experiment import ExperimentRunner

DATASET_DIGEST = "4" * 64
SPLIT_DIGEST = "5" * 64
OOF_IDS = (11, 12, 13, 14, 15)
OOF_TARGETS = (0, 1, 2, 3, 4)
HELDOUT_IDS = (21, 22, 23)


@final
class _ChronologyDataset(
    Dataset[tuple[torch.Tensor, int, dict[str, str]]],
):
    def __init__(self, events: list[str]) -> None:
        self._events: list[str] = events
        self._targets: tuple[int, ...] = (0, 1, 0, 1, 0, 1, 0, 1)

    def __len__(self) -> int:
        return len(self._targets)

    @override
    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict[str, str]]:
        self._events.append(f"labeled:{index}")
        return self._features(index), self._targets[index], self._metadata(index)

    def prediction_item(
        self,
        index: int,
    ) -> tuple[torch.Tensor, dict[str, str]]:
        self._events.append(f"prediction:{index}")
        return self._features(index), self._metadata(index)

    def target_item(self, index: int) -> int:
        self._events.append(f"target:{index}")
        return self._targets[index]

    @staticmethod
    def _features(index: int) -> torch.Tensor:
        return torch.tensor([[float(index)], [float(index + 1)]])

    @staticmethod
    def _metadata(index: int) -> dict[str, str]:
        return {"instance_id": f"instance-{index}"}


def _probability(
    winner: int,
    member_offset: int,
    *,
    heldout: bool,
) -> tuple[float, ...]:
    selected = (winner + member_offset) % len(CLASS_LABELS)
    high = 0.82 if heldout else 0.91
    low = 0.02 if heldout else 0.01
    return tuple(high if column == selected else low for column in CLASS_LABELS)


def _inputs() -> EnsembleInputs:
    members = tuple(
        AlignedMemberProbabilities(
            name,
            member_spec(name).model_identity,
            f"prediction_artifacts/{name}.prediction.v3.json",
            hashlib.sha256(name.encode()).hexdigest(),
            f"{name}.json",
            hashlib.sha256(f"source:{name}".encode()).hexdigest(),
            tuple(
                _probability(target, offset, heldout=False)
                for target in OOF_TARGETS
            ),
            tuple(
                _probability(target, offset, heldout=True)
                for target in (0, 1, 2)
            ),
        )
        for offset, name in enumerate(REQUIRED_MEMBER_NAMES)
    )
    return EnsembleInputs(
        CLASS_LABELS,
        OOF_IDS,
        OOF_TARGETS,
        HELDOUT_IDS,
        members,
    )


def _delayed(targets: tuple[int, ...] = (0, 1, 2)) -> DelayedTargets:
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
    return DelayedTargets(
        DATASET_DIGEST,
        SPLIT_DIGEST,
        CLASS_LABELS,
        HELDOUT_IDS,
        tuple(
            EncodedMemberTargets(name, document, digest, alignment)
            for name in REQUIRED_MEMBER_NAMES
        ),
    )


def _expected_oof_features(inputs: EnsembleInputs) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(
            value
            for member in inputs.members
            for value in member.oof_probabilities[row]
        )
        for row in range(len(inputs.oof_ids))
    )


def test_pipeline_fits_stacker_once_on_exact_oof_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = _inputs()
    observed: list[
        tuple[
            tuple[tuple[float, ...], ...],
            tuple[int, ...],
            tuple[int, ...],
        ]
    ] = []
    original = ensemble_runtime.ExactOOFStacker.fit

    def recording_fit(
        self: ExactOOFStacker,
        features: FeatureRows,
        targets: tuple[int, ...],
        labels: tuple[int, ...],
    ) -> None:
        observed.append((features, targets, labels))
        original(self, features, targets, labels)

    monkeypatch.setattr(ensemble_runtime.ExactOOFStacker, "fit", recording_fit)
    prediction_run = compute_ensemble_probabilities(inputs)
    assert observed == [
        (_expected_oof_features(inputs), OOF_TARGETS, CLASS_LABELS)
    ]
    assert all(0.82 not in row for row in observed[0][0])
    assert len(prediction_run.probabilities.stacking) == len(HELDOUT_IDS)


def test_pipeline_completes_all_probabilities_before_decoding_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    original_compute = ensemble_runtime.compute_ensemble_probabilities
    original_decode = three_w_delayed_targets.decode_delayed_targets

    def compute(inputs: EnsembleInputs) -> EnsemblePredictionRun:
        result = original_compute(inputs)
        assert len(result.probabilities.stacking) == len(inputs.heldout_ids)
        assert len(result.probabilities.majority) == len(inputs.heldout_ids)
        assert len(result.probabilities.soft) == len(inputs.heldout_ids)
        events.append("all_probabilities")
        return result

    def decode(delayed: DelayedTargets) -> tuple[int, ...]:
        events.append("targets")
        return original_decode(delayed)

    monkeypatch.setattr(ensemble_runtime, "compute_ensemble_probabilities", compute)
    monkeypatch.setattr(three_w_delayed_targets, "decode_delayed_targets", decode)
    evaluation = run_nonclaim_pipeline(_inputs(), _delayed(), "6" * 64)
    assert events == ["all_probabilities", "targets"]
    assert evaluation.execution_kind == "synthetic_qa"


def test_ordinary_runner_predicts_before_heldout_target_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    original_forward = DummyModel.forward

    def recording_forward(self: DummyModel, x: torch.Tensor) -> torch.Tensor:
        events.append("forward")
        return original_forward(self, x)

    monkeypatch.setattr(DummyModel, "forward", recording_forward)

    sample_ids = tuple(range(100, 108))
    folds = (
        FoldIndices(0, (4, 5, 6), (1, 2, 3)),
        FoldIndices(1, (1, 2, 3), (4, 5, 6)),
    )
    fold_witnesses = (
        ThreeWFoldWitness(0, (104, 105, 106), (101, 102, 103)),
        ThreeWFoldWitness(1, (101, 102, 103), (104, 105, 106)),
    )
    witness = ThreeWBenchmarkWitness(
        1,
        "1" * 64,
        "2" * 64,
        "3" * 64,
        42,
        0.25,
        "stratified_group",
        2,
        "stratified_group",
        CLASS_LABELS,
        sample_ids[1:7],
        (sample_ids[0], sample_ids[7]),
        fold_witnesses,
    )
    plan = ThreeWProducerPlan(
        witness,
        sample_ids,
        tuple(f"instance-{index}" for index in range(len(sample_ids))),
        tuple(range(1, 7)),
        (1, 0, 1, 0, 1, 0),
        (0, 7),
        folds,
    )
    runner = ExperimentRunner(
        model_class=DummyModel,
        dataset=_ChronologyDataset(events),
        cv_strategy=object(),
        cfg=OmegaConf.create(
            {
                "training": {
                    "batch_size": 3,
                    "max_epochs": 1,
                    "early_stopping_patience": 2,
                    "gradient_clip_val": 0.0,
                    "scheduler": None,
                }
            }
        ),
        model_kwargs={
            "task": "classification",
            "n_vars": 1,
            "n_classes": 10,
        },
    )
    result = runner.run_nested(
        np.arange(1, 7, dtype=np.int64),
        np.asarray((0, 7), dtype=np.int64),
        use_mlflow=False,
        prediction_plan=plan,
    )
    material = result.get("prediction_material")
    assert isinstance(material, ThreeWPredictionMaterial)
    assert tuple(fold.identities for fold in material.folds) == (
        (101, 102, 103),
        (104, 105, 106),
    )
    assert material.heldout.identities == (100, 107)
    assert all(f"labeled:{index}" not in events for index in (0, 7))
    prediction_positions = [
        events.index(f"prediction:{index}") for index in (0, 7)
    ]
    target_positions = [events.index(f"target:{index}") for index in (0, 7)]
    final_forward = max(
        position for position, event in enumerate(events) if event == "forward"
    )
    assert max(prediction_positions) < final_forward < min(target_positions)


def test_fit_failure_never_decodes_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_reads: list[str] = []

    def fail_fit(
        self: ExactOOFStacker,
        features: FeatureRows,
        targets: tuple[int, ...],
        labels: tuple[int, ...],
    ) -> None:
        del self, features, targets, labels
        raise RuntimeError("fit sentinel")

    def record_target_read(_delayed: DelayedTargets) -> tuple[int, ...]:
        target_reads.append("targets")
        return ()

    monkeypatch.setattr(ensemble_runtime.ExactOOFStacker, "fit", fail_fit)
    monkeypatch.setattr(
        three_w_delayed_targets,
        "decode_delayed_targets",
        record_target_read,
    )
    with pytest.raises(RuntimeError, match="fit sentinel"):
        _ = run_nonclaim_pipeline(_inputs(), _delayed(), "6" * 64)
    assert target_reads == []


def test_probability_failure_never_decodes_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fit_calls: list[str] = []
    target_reads: list[str] = []
    original_fit = ensemble_runtime.ExactOOFStacker.fit

    def fit(
        self: ExactOOFStacker,
        features: FeatureRows,
        targets: tuple[int, ...],
        labels: tuple[int, ...],
    ) -> None:
        fit_calls.append("fit")
        original_fit(self, features, targets, labels)

    def fail_probability(
        self: ExactOOFStacker,
        features: FeatureRows,
    ) -> ProbabilityRows:
        del self, features
        raise RuntimeError("probability sentinel")

    def record_target_read(_delayed: DelayedTargets) -> tuple[int, ...]:
        target_reads.append("targets")
        return ()

    monkeypatch.setattr(ensemble_runtime.ExactOOFStacker, "fit", fit)
    monkeypatch.setattr(
        ensemble_runtime.ExactOOFStacker,
        "predict_proba",
        fail_probability,
    )
    monkeypatch.setattr(
        three_w_delayed_targets,
        "decode_delayed_targets",
        record_target_read,
    )
    with pytest.raises(RuntimeError, match="probability sentinel"):
        _ = run_nonclaim_pipeline(_inputs(), _delayed(), "6" * 64)
    assert fit_calls == ["fit"]
    assert target_reads == []


def test_same_exact_members_feed_stacking_majority_and_soft() -> None:
    inputs = _inputs()
    prediction_run = compute_ensemble_probabilities(inputs)
    matrices = tuple(member.heldout_probabilities for member in inputs.members)
    expected_soft = tuple(
        tuple(
            sum(matrix[row][column] for matrix in matrices) / len(matrices)
            for column in range(len(CLASS_LABELS))
        )
        for row in range(len(HELDOUT_IDS))
    )
    expected_majority: list[tuple[float, ...]] = []
    for row in range(len(HELDOUT_IDS)):
        counts = [0] * len(CLASS_LABELS)
        for matrix in matrices:
            winner = max(
                range(len(CLASS_LABELS)),
                key=lambda column: matrix[row][column],
            )
            counts[winner] += 1
        expected_majority.append(tuple(count / len(matrices) for count in counts))
    assert tuple(member.name for member in inputs.members) == REQUIRED_MEMBER_NAMES
    assert prediction_run.probabilities.soft == expected_soft
    assert prediction_run.probabilities.majority == tuple(expected_majority)
    assert len(prediction_run.probabilities.stacking) == len(HELDOUT_IDS)


def test_declared_absent_classes_reach_every_metric_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[tuple[int, ...]] = []
    original = metrics.declared_classification_summary

    def recording_summary(
        predictions: tuple[int, ...],
        targets: tuple[int, ...],
        labels: tuple[int, ...],
    ) -> tuple[float, ConfusionMatrix]:
        observed.append(labels)
        return original(predictions, targets, labels)

    monkeypatch.setattr(
        metrics,
        "declared_classification_summary",
        recording_summary,
    )
    evaluation = run_nonclaim_pipeline(_inputs(), _delayed(), "6" * 64)
    assert observed == [CLASS_LABELS, CLASS_LABELS, CLASS_LABELS]
    for method in (evaluation.stacking, evaluation.majority, evaluation.soft):
        assert method.class_labels == CLASS_LABELS
        assert len(method.confusion_matrix) == 10
        assert all(len(row) == 10 for row in method.confusion_matrix)
        assert method.confusion_matrix[9] == (0,) * 10


def test_heldout_label_mutation_changes_only_evaluation() -> None:
    inputs = _inputs()
    prediction_run = compute_ensemble_probabilities(inputs)
    first = evaluate_ensemble_probabilities(
        inputs,
        prediction_run,
        (0, 1, 2),
        "synthetic_qa",
        "6" * 64,
    )
    second = evaluate_ensemble_probabilities(
        inputs,
        prediction_run,
        (2, 2, 2),
        "synthetic_qa",
        "6" * 64,
    )
    assert first.fitted_state_sha256 == second.fitted_state_sha256
    assert first.stacking.probabilities == second.stacking.probabilities
    assert first.majority.probabilities == second.majority.probabilities
    assert first.soft.probabilities == second.soft.probabilities
    assert (
        first.stacking.macro_f1,
        first.majority.macro_f1,
        first.soft.macro_f1,
    ) != (
        second.stacking.macro_f1,
        second.majority.macro_f1,
        second.soft.macro_f1,
    )


def test_target_semantic_mismatch_is_delayed_until_after_probabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    original_compute = ensemble_runtime.compute_ensemble_probabilities

    def compute(inputs: EnsembleInputs) -> EnsemblePredictionRun:
        result = original_compute(inputs)
        events.append("probabilities_complete")
        return result

    stale = _delayed()
    changed_targets = (2, 1, 0)
    changed_document = canonical_json_bytes(list(changed_targets)).decode()
    changed_digest = hashlib.sha256(changed_document.encode()).hexdigest()
    changed = DelayedTargets(
        stale.dataset_fingerprint,
        stale.split_fingerprint,
        stale.class_labels,
        stale.heldout_ids,
        tuple(
            EncodedMemberTargets(
                member.member_name,
                changed_document,
                changed_digest,
                member.test_alignment_fingerprint,
            )
            for member in stale.members
        ),
    )
    monkeypatch.setattr(
        ensemble_runtime,
        "compute_ensemble_probabilities",
        compute,
    )
    with pytest.raises(PredictionContractError) as raised:
        _ = run_nonclaim_pipeline(_inputs(), changed, "6" * 64)
    assert raised.value.code == "alignment"
    assert events == ["probabilities_complete"]


@pytest.mark.parametrize(
    "mutation",
    ("missing", "extra", "duplicate", "reordered", "nonfinite", "row_count"),
)
def test_invalid_member_inputs_fail_before_target_decode(
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    base = _inputs()
    members = list(base.members)
    if mutation == "missing":
        _ = members.pop()
    elif mutation == "extra":
        members.append(members[-1])
    elif mutation == "duplicate":
        members[1] = members[0]
    elif mutation == "reordered":
        members[0], members[1] = members[1], members[0]
    elif mutation == "nonfinite":
        member = members[0]
        rows = list(member.heldout_probabilities)
        rows[0] = (float("nan"), *rows[0][1:])
        members[0] = AlignedMemberProbabilities(
            member.name,
            member.model_identity,
            member.artifact_relative_path,
            member.artifact_sha256,
            member.source_hpo_relative_path,
            member.source_hpo_sha256,
            member.oof_probabilities,
            tuple(rows),
        )
    else:
        member = members[0]
        members[0] = AlignedMemberProbabilities(
            member.name,
            member.model_identity,
            member.artifact_relative_path,
            member.artifact_sha256,
            member.source_hpo_relative_path,
            member.source_hpo_sha256,
            member.oof_probabilities,
            member.heldout_probabilities[:-1],
        )
    inputs = EnsembleInputs(
        base.class_labels,
        base.oof_ids,
        base.oof_targets,
        base.heldout_ids,
        tuple(members),
    )
    target_reads: list[str] = []

    def record_target_read(_delayed: DelayedTargets) -> tuple[int, ...]:
        target_reads.append("targets")
        return ()

    monkeypatch.setattr(
        three_w_delayed_targets,
        "decode_delayed_targets",
        record_target_read,
    )
    with pytest.raises((PredictionContractError, ValueError)):
        _ = run_nonclaim_pipeline(inputs, _delayed(), "6" * 64)
    assert target_reads == []
