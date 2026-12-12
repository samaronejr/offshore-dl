from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from offshore_dl.evaluation.scalar_metric import (
    is_json_object,
    parse_json_value,
)
from offshore_dl.models import tirex_classifier
from scripts import run_optuna_hpo


class _TinyDataset:
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict[str, str]]:
        return torch.zeros((2, 2)), index % 2, {"instance_id": f"event-{index}"}


class _TinyHoldout:
    def __init__(self, **_kwargs: str | float | NDArray[np.generic]) -> None:
        pass

    def split(
        self,
        _n_samples: int,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        return np.array([0, 1, 2]), np.array([3])


class _NoTrainRandomForest:
    classes_: NDArray[np.int64]
    max_features: Literal["sqrt", "log2"] | int | float | None

    def __init__(self, **_kwargs: str | float | bool | None) -> None:
        self.classes_ = np.asarray([0, 1], dtype=np.int64)
        self.max_features = "sqrt"

    def set_params(
        self,
        *,
        max_features: Literal["sqrt", "log2"] | float | None,
    ) -> _NoTrainRandomForest:
        self.max_features = max_features
        return self

    def fit(
        self,
        _features: NDArray[np.generic],
        _labels: NDArray[np.generic],
    ) -> _NoTrainRandomForest:
        return self

    def predict(self, features: NDArray[np.generic]) -> NDArray[np.int64]:
        return np.zeros(len(features), dtype=np.int64)

    def predict_proba(self, features: NDArray[np.generic]) -> NDArray[np.float64]:
        return np.tile(np.array([[0.75, 0.25]]), (len(features), 1))


class _FiveFoldTinyCv:
    def __init__(self, **_kwargs: int | NDArray[np.generic]) -> None:
        pass

    def get_splits(
        self,
        _n_samples: int,
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        return [
            (np.array([0, 1]), np.array([2]))
            for _fold_index in range(5)
        ]


def test_random_forest_uses_exact_stage1_accounting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Given: a bounded real RF producer with five trial and final folds.
    monkeypatch.setattr(
        run_optuna_hpo,
        "_load_3w_feature_dataset_for_hpo",
        _TinyDataset,
    )
    monkeypatch.setattr(run_optuna_hpo, "HoldoutSplitter", _TinyHoldout)
    monkeypatch.setattr(
        run_optuna_hpo,
        "StratifiedGroupKFoldSKLearn",
        _FiveFoldTinyCv,
    )
    monkeypatch.setattr(
        tirex_classifier,
        "_RANDOM_FOREST_CONSTRUCTOR",
        _NoTrainRandomForest,
    )
    monkeypatch.setitem(sys.modules, "mlflow", None)

    # When: explicit Stage-1 mode executes the custom RF Optuna path.
    result = run_optuna_hpo.run_3w_rf_hpo(
        n_trials=30,
        device="cpu",
        campaign_id="stage1-rf",
        storage_dir=tmp_path / "storage",
        trial_folds=5,
        final_eval=True,
        stage1_claim=True,
    )

    # Then: RF uses the same exact global and sole-writer accounting contract.
    payload = parse_json_value(json.dumps(result, allow_nan=False))
    assert is_json_object(payload)
    hpo = payload.get("hpo")
    assert is_json_object(hpo)
    assert hpo["n_trials_total"] == 30
    assert hpo["n_trials_started_this_run"] == 30
    assert hpo["n_trials_foreign_started_during_run"] == 0
    assert hpo["n_trials_running"] == 0
    assert hpo["n_trials_waiting"] == 0
    split = payload.get("split_metadata")
    assert is_json_object(split)
    assert split["n_trial_folds"] == 5
    assert split["n_cv_folds"] == 5
