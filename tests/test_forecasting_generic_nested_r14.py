from __future__ import annotations

import numpy as np
from omegaconf import OmegaConf
from typing import TYPE_CHECKING, Protocol

from offshore_dl.evaluation.cv import GroupedExpandingWindowCV
from offshore_dl.training.experiment import ExperimentRunner
from tests.forecasting_r14_support import (
    GroupedForecastDataset,
    RecordingForecastModel,
)
from offshore_dl.utils.serialization import JsonValue


class _RunNested(Protocol):
    def __call__(
        self,
        runner: ExperimentRunner,
        train_pool: np.ndarray[tuple[int], np.dtype[np.int64]],
        test_indices: np.ndarray[tuple[int], np.dtype[np.int64]],
        *,
        use_mlflow: bool,
    ) -> dict[str, JsonValue]: ...


if TYPE_CHECKING:
    execute_nested: _RunNested
else:
    execute_nested = getattr(ExperimentRunner, "run_nested")


def test_actual_nested_forecasting_result_has_heldout_evidence_without_fit_leakage(
) -> None:
    # Given: an actual runner with grouped forecasting samples and a disjoint holdout.
    dataset = GroupedForecastDataset()
    groups = np.repeat(np.arange(2), 8)
    train_pool = np.array([*range(6), *range(8, 14)])
    test_indices = np.array([6, 7, 14, 15])
    runner = ExperimentRunner(
        model_class=RecordingForecastModel,
        dataset=dataset,
        cv_strategy=GroupedExpandingWindowCV(
            groups=groups,
            n_splits=1,
            min_train_ratio=0.5,
            gap=0,
        ),
        cfg=OmegaConf.create(
            {
                "training": {
                    "batch_size": 4,
                    "max_epochs": 1,
                    "early_stopping_patience": 1,
                    "gradient_clip_val": 0.0,
                    "scheduler": None,
                }
            }
        ),
        model_kwargs={"task": "forecasting", "n_vars": 1, "horizon": 1},
    )
    RecordingForecastModel.instances.clear()

    # When: the real nested evaluator executes.
    result = execute_nested(runner, train_pool, test_indices, use_mlflow=False)

    # Then: held-out evidence is explicit and no fitted model consumed test rows.
    assert result["test_metrics"]
    assert result["n_train"] == len(train_pool)
    assert result["n_test"] == len(test_indices)
    cv_fold_results = result["cv_fold_results"]
    assert isinstance(cv_fold_results, list)
    assert result["n_cv_folds"] == len(cv_fold_results) == 1
    np.testing.assert_array_equal(result["test_indices"], test_indices)
    assert set(train_pool).isdisjoint(test_indices)
    assert RecordingForecastModel.instances
    assert all(
        set(model.fit_indices).isdisjoint(test_indices)
        for model in RecordingForecastModel.instances
    )
