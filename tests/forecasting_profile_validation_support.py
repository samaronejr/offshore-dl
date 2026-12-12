from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from typing_extensions import override

from offshore_dl.data.forecasting_well_selection import ContractValue
from offshore_dl.evaluation.cv import ExpandingWindowCV
from offshore_dl.evaluation.scalar_metric import parse_json_value
from offshore_dl.training.experiment import NestedRunResult
from tests.forecasting_final_result_r15_support import (
    ForecastingProductionModule,
    SyntheticForecastingDataset,
    SyntheticRunner,
    empty_split_metadata,
    synthetic_dataset,
    synthetic_experiment_builder,
    synthetic_holdout,
)
from tests.test_forecasting_repair_profiles_a2 import _fit as fit_a2
from tests.test_forecasting_repair_profiles_a2 import _TwoWellDataset
from tests.test_forecasting_repair_profiles_a3 import (
    HELDOUT,
    TRAIN,
    _A3Dataset,
    _runner,
)
from tests.test_forecasting_repair_profiles_a3 import _fit as fit_a3

LAUNCHERS = (
    "scripts/run_production_ganymede.py",
    "scripts/run_production_spe_berg.py",
    "scripts/run_production_volve.py",
    "scripts/run_production_inner_mongolia.py",
)


class _MaskedA3Dataset(_A3Dataset):
    @override
    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, str | int | torch.Tensor]]:
        features, target, metadata = super().__getitem__(index)
        return features, target, {**metadata, "observed_target_mask": torch.isfinite(target)}


def real_forecasting_result() -> NestedRunResult:
    runner = _runner(_MaskedA3Dataset())
    runner.cv_strategy = ExpandingWindowCV(n_splits=1, min_train_ratio=0.5)
    return runner.run_nested(np.asarray(TRAIN), np.asarray(HELDOUT), use_mlflow=False)


def a2_preprocessing_metadata() -> dict[str, ContractValue]:
    return fit_a2(_TwoWellDataset()).metadata()


def a3_preprocessing_metadata() -> dict[str, ContractValue]:
    return fit_a3(_A3Dataset()).metadata()


def publish_screening_artifact(
    monkeypatch: pytest.MonkeyPatch,
    output_root: Path,
    module: ForecastingProductionModule,
    dataset_class_name: str,
) -> dict[str, ContractValue]:
    dataset = synthetic_dataset(module)
    runner = SyntheticRunner(dataset)
    monkeypatch.setattr(
        "offshore_dl.run_experiment.build_experiment",
        synthetic_experiment_builder(runner, module),
    )
    monkeypatch.setattr(module, dataset_class_name, SyntheticForecastingDataset)
    monkeypatch.setattr(module, "_make_holdout", synthetic_holdout)
    monkeypatch.setattr(module, "_split_metadata", empty_split_metadata)
    monkeypatch.setattr(module, "RESULTS_DIR", output_root)
    monkeypatch.setattr(
        module,
        "CAMPAIGN_METADATA",
        {
            "claim_grade": False,
            "screening_only": True,
            "promotion_allowed": False,
            "nonclaim_reason": "screening_only",
        },
    )
    _ = module.run_trained_model(
        "lstm", 7, "multi_well", None, 1, "cpu", use_mlflow=False
    )
    path = output_root / "lstm" / f"{dataset.selection.dataset_name}_h7_multi_well.json"
    payload = parse_json_value(path.read_text())
    assert isinstance(payload, dict)
    return payload
