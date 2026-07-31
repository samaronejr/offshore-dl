from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

from offshore_dl.evaluation.metrics import MetricRegistry
from scripts import run_ganymede_chronos_finetune, run_ganymede_ensemble
from tests.forecasting_final_result_r15_support import (
    SyntheticForecastingDataset,
    SyntheticHoldout,
)


def install_chronos_boundary(
    monkeypatch: pytest.MonkeyPatch,
    dataset: SyntheticForecastingDataset,
    test_metrics: Mapping[str, float],
) -> None:
    def data_available() -> None:
        return None

    def dataset_factory(
        *_args: object,
        **_kwargs: object,
    ) -> SyntheticForecastingDataset:
        return dataset

    def make_holdout(_dataset: object) -> SyntheticHoldout:
        return SyntheticHoldout()

    def support_status() -> dict[str, object]:
        return {}

    def finetune_inputs(
        *_args: object,
        **_kwargs: object,
    ) -> tuple[list[dict[str, object]], None, list[dict[str, object]]]:
        return ([{"target": [1.0]}], None, [])

    def fit_backend(**_kwargs: object) -> None:
        return None

    def predict(
        *_args: object,
        **_kwargs: object,
    ) -> tuple[np.ndarray, np.ndarray, None, None]:
        return np.ones((1, 7)), np.ones((1, 7)), None, None

    def mase_context(*_args: object) -> tuple[None, None, None]:
        return None, None, None

    def seasonal_period(_dataset: object) -> int:
        return 1

    def compute_metrics(
        *_args: object,
        **_kwargs: object,
    ) -> dict[str, float]:
        return dict(test_metrics)

    monkeypatch.setattr(
        run_ganymede_chronos_finetune,
        "_check_ganymede_data_available",
        data_available,
    )
    monkeypatch.setattr(
        run_ganymede_chronos_finetune, "GanymedeDataset", dataset_factory
    )
    monkeypatch.setattr(
        run_ganymede_chronos_finetune, "_make_holdout", make_holdout
    )
    monkeypatch.setattr(
        run_ganymede_chronos_finetune, "_get_support_status", support_status
    )
    monkeypatch.setattr(
        run_ganymede_chronos_finetune,
        "_build_finetune_inputs",
        finetune_inputs,
    )
    monkeypatch.setattr(
        run_ganymede_chronos_finetune, "_fit_direct_backend", fit_backend
    )
    monkeypatch.setattr(
        run_ganymede_chronos_finetune, "_predict_test_windows", predict
    )
    monkeypatch.setattr(
        run_ganymede_chronos_finetune, "_collect_mase_context", mase_context
    )
    monkeypatch.setattr(
        run_ganymede_chronos_finetune,
        "_resolve_dataset_mase_seasonal_period",
        seasonal_period,
    )
    monkeypatch.setattr(MetricRegistry, "compute", staticmethod(compute_metrics))


def install_ensemble_boundary(
    monkeypatch: pytest.MonkeyPatch,
    dataset: SyntheticForecastingDataset,
    test_metrics: Mapping[str, float],
) -> None:
    bundle_index = {"model_a": 1.0, "model_b": 2.0}

    def dataset_factory(
        *_args: object,
        **_kwargs: object,
    ) -> SyntheticForecastingDataset:
        return dataset

    def resolve_bundle(
        model_name: str,
        **_kwargs: object,
    ) -> tuple[dict[str, object], None]:
        value = bundle_index[model_name]
        return (
            {
                "model": model_name,
                "source": "synthetic",
                "train_indices": np.array([0, 1]),
                "train_predictions": np.full((2, 7), value),
                "train_targets": np.ones((2, 7)),
                "test_indices": np.array([2]),
                "test_predictions": np.full((1, 7), value),
                "test_targets": np.ones((1, 7)),
            },
            None,
        )

    def mase_context(
        *_args: object,
    ) -> tuple[None, None, None, None, None, SyntheticForecastingDataset]:
        return None, None, None, None, None, dataset

    def compute_metrics(
        *_args: object,
        **_kwargs: object,
    ) -> dict[str, float]:
        return dict(test_metrics)

    monkeypatch.setattr(
        run_ganymede_ensemble, "GanymedeDataset", dataset_factory
    )
    monkeypatch.setattr(
        run_ganymede_ensemble, "_resolve_model_bundle", resolve_bundle
    )
    monkeypatch.setattr(
        run_ganymede_ensemble, "_mase_context_for_indices", mase_context
    )
    monkeypatch.setattr(MetricRegistry, "compute", staticmethod(compute_metrics))
