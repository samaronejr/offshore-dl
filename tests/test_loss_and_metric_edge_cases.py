"""Focused regressions for loss/classifier edge cases."""

from __future__ import annotations

from collections.abc import Callable

import optuna
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from offshore_dl.evaluation.aggregation import (
    CV_DISPERSION_DEFINITION,
    AggregationContractError,
    FoldResult,
    JsonValue,
)
from offshore_dl.models.base import FocalLoss
from offshore_dl.models.dummy import DummyModel
from offshore_dl.models.lstm import LSTMModel
from offshore_dl.training.optuna_objective import ObjectiveTrial, OptunaObjective
from offshore_dl.training.optuna_trial_metrics import TrialAttributeValue


class _InspectableOptunaObjective(OptunaObjective):
    def fold_callback(
        self,
        trial: ObjectiveTrial,
        planned_fold_count: int | None = None,
    ) -> Callable[[int, list[FoldResult]], None]:
        return self._make_fold_callback(trial, planned_fold_count)


def test_callback_rejects_missing_planned_coverage_before_pruner_calls() -> None:
    # Given: one valid fold reaches a callback with no independently proved plan.
    class SpyTrial:
        def __init__(self) -> None:
            self.reports: list[tuple[float, int]] = []
            self.should_prune_calls: int = 0
            self.user_attrs: dict[str, TrialAttributeValue] = {}

        def report(self, value: float, step: int) -> None:
            self.reports.append((value, step))

        def should_prune(self) -> bool:
            self.should_prune_calls += 1
            return False

        def set_user_attr(self, key: str, value: TrialAttributeValue) -> None:
            self.user_attrs[key] = value

    objective = _InspectableOptunaObjective(
        model_class=DummyModel,
        dataset=list(range(8)),
        cv_strategy=object(),
        base_cfg=OmegaConf.create({}),
        model_kwargs={"task": "classification", "n_vars": 3, "n_classes": 2},
        primary_metric="f1_macro",
    )
    trial = SpyTrial()
    callback = objective.fold_callback(trial)

    # When: the callback attempts to evaluate that otherwise valid fold.
    raised: AggregationContractError | None = None
    try:
        callback(0, [{"metrics": {"f1_macro": 0.75}}])
    except AggregationContractError as error:
        raised = error

    # Then: structural failure precedes reporting and no 1/1 proof is invented.
    assert (
        None if raised is None else raised.field,
        trial.reports,
        trial.should_prune_calls,
        trial.user_attrs.get("planned_fold_count"),
        trial.user_attrs.get("observed_fold_count"),
    ) == ("planned_fold_count", [], 0, None, None)


def test_weighted_focal_loss_uses_unweighted_true_class_probability() -> None:
    logits = torch.tensor([[2.0, -1.0], [0.25, 1.25]], dtype=torch.float32)
    targets = torch.tensor([0, 1])
    weights = torch.tensor([10.0, 0.5])
    gamma = 2.0

    actual = FocalLoss(gamma=gamma, weight=weights, reduction="none")(logits, targets)

    unweighted_ce = F.cross_entropy(logits, targets, reduction="none")
    weighted_ce = F.cross_entropy(logits, targets, weight=weights, reduction="none")
    expected = (1.0 - torch.exp(-unweighted_ce)).pow(gamma) * weighted_ce

    torch.testing.assert_close(actual, expected)


def test_label_smoothing_reaches_base_classifier_loss() -> None:
    model = LSTMModel(
        task="classification",
        n_vars=3,
        n_classes=4,
        hidden_size=8,
        num_layers=1,
        bidirectional=False,
        label_smoothing=0.2,
    )

    assert isinstance(model._loss_fn, nn.CrossEntropyLoss)
    assert model._loss_fn.label_smoothing == 0.2


@pytest.mark.parametrize(
    "invalid_value",
    [float("nan"), float("inf"), True],
    ids=["nan", "inf", "bool"],
)
def test_invalid_objective_intermediate_prunes_without_reporting(
    invalid_value: JsonValue,
) -> None:
    # Given: the declared F1 fold value is invalid while validation loss is finite.
    class SpyTrial:
        def __init__(self) -> None:
            self.reports: list[tuple[float, int]] = []
            self.should_prune_calls: int = 0
            self.user_attrs: dict[str, TrialAttributeValue] = {}

        def report(self, value: float, step: int) -> None:
            self.reports.append((value, step))

        def should_prune(self) -> bool:
            self.should_prune_calls += 1
            return False

        def set_user_attr(self, key: str, value: TrialAttributeValue) -> None:
            self.user_attrs[key] = value

    objective = _InspectableOptunaObjective(
        model_class=DummyModel,
        dataset=list(range(8)),
        cv_strategy=object(),
        base_cfg=OmegaConf.create({}),
        model_kwargs={"task": "classification", "n_vars": 3, "n_classes": 2},
        primary_metric="f1_macro",
    )
    trial = SpyTrial()
    callback = objective.fold_callback(trial, planned_fold_count=1)

    # When: the callback evaluates the invalid declared model outcome.
    with pytest.raises(optuna.TrialPruned, match="f1_macro"):
        callback(
            0,
            [
                {
                    "metrics": {"f1_macro": invalid_value},
                    "history": {"final_val_loss": 0.25},
                }
            ],
        )

    # Then: neither the invalid value nor validation loss reaches the pruner.
    assert trial.reports == []
    assert trial.should_prune_calls == 0


@pytest.mark.parametrize(
    ("malformed_aggregate", "expected_code"),
    [
        (
            {"cv_aggregate_schema_version": 1, "mae_mean": 0.5},
            "unsupported_schema_version",
        ),
        (
            {
                "cv_aggregate_schema_version": 2,
                "cv_dispersion_definition": dict(CV_DISPERSION_DEFINITION),
                "mae_mean": 0.5,
            },
            "missing_sibling_fields",
        ),
    ],
    ids=["wrong-schema", "malformed-family"],
)
def test_malformed_objective_aggregate_is_fail_not_pruned(
    monkeypatch: pytest.MonkeyPatch,
    malformed_aggregate: dict[str, JsonValue],
    expected_code: str,
) -> None:
    # Given: a runner emits a numeric objective under the wrong aggregate schema.
    class MalformedRunner:
        def __init__(self, **_kwargs: JsonValue) -> None:
            pass

        def run(self, use_mlflow: bool = False) -> dict[str, JsonValue]:
            del use_mlflow
            return {"aggregate": malformed_aggregate}

    class AttributeTrial:
        def report(self, value: float, step: int) -> None:
            del value, step

        def should_prune(self) -> bool:
            return False

        def set_user_attr(self, key: str, value: TrialAttributeValue) -> None:
            del key, value

    monkeypatch.setattr(
        "offshore_dl.training.experiment.ExperimentRunner",
        MalformedRunner,
    )
    objective = OptunaObjective(
        model_class=DummyModel,
        dataset=list(range(8)),
        cv_strategy=object(),
        base_cfg=OmegaConf.create({}),
        model_kwargs={"task": "forecasting"},
        primary_metric="mae",
    )

    # When: the malformed aggregate crosses the objective boundary.
    with pytest.raises(AggregationContractError) as raised:
        _ = objective(AttributeTrial())

    # Then: structural failure is ordinary and can never look like pruning.
    assert raised.value.code == expected_code
    assert not isinstance(raised.value, optuna.TrialPruned)
