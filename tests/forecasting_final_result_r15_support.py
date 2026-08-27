from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray
from omegaconf import DictConfig
from typing_extensions import override

from offshore_dl.analysis.forecasting_audit import collect_result_rows
from offshore_dl.data.forecasting_artifact_contract import ForecastingSplitIdentity
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ExperimentDatasetOptions,
    ForecastingWellSelection,
    build_forecasting_artifact_contract,
    resolve_forecasting_result_identity,
    resolve_forecasting_well_selection,
)
from offshore_dl.evaluation.cv import GroupedExpandingWindowCV
from offshore_dl.evaluation.scalar_metric import parse_json_value
from offshore_dl.training.experiment import NestedRunResult
from offshore_dl.utils.serialization import JsonValue
from scripts import aggregate_forecasting_results
from scripts import run_production_ganymede
from scripts import run_production_inner_mongolia
from scripts import run_production_spe_berg
from scripts import run_production_volve


class ForecastingProductionModule(Protocol):
    DATASET_CONFIG: DictConfig

    def run_trained_model(
        self,
        model_name: str,
        horizon: int,
        mode: str,
        well: str | None,
        max_epochs: int | None,
        device: str,
        *,
        use_mlflow: bool,
    ) -> NestedRunResult: ...


class SyntheticExperimentBuilder(Protocol):
    def __call__(
        self,
        model_name: str,
        dataset_name: str,
        max_epochs: int | None = None,
        batch_size: int | None = None,
        device: str = "cpu",
        dataset_kwargs: ExperimentDatasetOptions | None = None,
        preprocessing_profile: str | None = None,
    ) -> tuple[SyntheticRunner, DictConfig]: ...


ProductionWriter = tuple[ForecastingProductionModule, str, str]
PRODUCTION_WRITERS: Final[tuple[ProductionWriter, ...]] = (
    (run_production_ganymede, "ganymede", "GanymedeDataset"),
    (run_production_spe_berg, "spe_berg", "SPEBergDataset"),
    (run_production_volve, "volve", "VolveDataset"),
    (run_production_inner_mongolia, "inner_mongolia", "InnerMongoliaDataset"),
)
VALID_ALTERNATE_EVIDENCE: Final[tuple[dict[str, ContractValue], ...]] = (
    {"kind": "ensemble_stack", "model_count": 2},
    {
        "kind": "chronos_finetune",
        "checkpoint_directory": "/synthetic/checkpoint",
    },
)


@dataclass(frozen=True, slots=True)
class SyntheticForecastingDataset:
    selection: ForecastingWellSelection
    horizon: int
    split_identity: ForecastingSplitIdentity

    def __len__(self) -> int:
        return 4

    def get_metadata(self) -> dict[str, ContractValue]:
        return {
            **self.selection.metadata(),
            **self.split_identity.metadata(),
            "well_counts": {well: 1 for well in self.selection.selected_wells},
            "length": len(self.selection.selected_wells),
        }


class SyntheticRunner:
    def __init__(self, dataset: SyntheticForecastingDataset) -> None:
        self.dataset: SyntheticForecastingDataset = dataset
        self.cfg: None = None
        self.cv_strategy: GroupedExpandingWindowCV = GroupedExpandingWindowCV(
            groups=np.zeros(len(dataset), dtype=np.int64),
            n_splits=1,
            min_train_ratio=0.5,
            gap=0,
        )

    def run(self, *, use_mlflow: bool) -> dict[str, JsonValue]:
        assert not use_mlflow
        return self._result()

    def run_nested(
        self,
        *,
        train_pool: NDArray[np.int64],
        test_indices: NDArray[np.int64],
        use_mlflow: bool,
    ) -> dict[str, JsonValue]:
        assert len(train_pool) == 3
        assert len(test_indices) == 1
        assert not use_mlflow
        return self._result()

    def _model_shape_metadata(self) -> dict[str, ContractValue]:
        return {"parameter_count": 1}

    def _result(self) -> dict[str, JsonValue]:
        horizon = self.dataset.horizon
        first_row: list[JsonValue] = [1.0] * horizon
        second_row: list[JsonValue] = [2.0] * horizon
        heldout_row: list[JsonValue] = [3.0] * horizon
        fold: dict[str, JsonValue] = {
            "fold_idx": 0,
            "metrics": {"mae": 1.0},
            "sample_indices": [0, 1],
            "instance_ids": [0, 1],
            "predictions": [first_row, second_row],
            "targets": [first_row, second_row],
            "history": {"best_epoch": 0},
            "cost": {},
            "mase_seasonal_period": 1,
            "target_normalization_metadata": None,
            "preprocessing_metadata": None,
            "model_shape_metadata": {"parameter_count": 1},
        }
        return {
            "status": "ok",
            "test_metrics": {"mae": 1.0},
            "aggregate": {"mae_mean": 1.0, "mae_std": 0.0},
            "fold_results": [],
            "cost": {},
            "experiment_name": "synthetic",
            "model_shape_metadata": {"parameter_count": 1},
            "n_folds": 1,
            "n_train": 3,
            "n_test": 1,
            "n_cv_folds": 1,
            "cv_fold_results": [fold],
            "test_indices": [3],
            "test_predictions": [heldout_row],
            "test_targets": [heldout_row],
        }

    def result(self) -> dict[str, JsonValue]:
        return self._result()


class NonReusableCvRunner(SyntheticRunner):
    @override
    def _result(self) -> dict[str, JsonValue]:
        result = super()._result()
        result["result_evidence"] = {"kind": "ensemble_stack", "model_count": 2}
        return result


class SyntheticHoldout:
    @staticmethod
    def split(
        _size: int,
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        return np.array([0, 1, 2]), np.array([3])


def synthetic_experiment_builder(
    runner: SyntheticRunner,
    module: ForecastingProductionModule,
) -> SyntheticExperimentBuilder:
    def build_experiment(
        model_name: str,
        dataset_name: str,
        max_epochs: int | None = None,
        batch_size: int | None = None,
        device: str = "cpu",
        dataset_kwargs: ExperimentDatasetOptions | None = None,
        preprocessing_profile: str | None = None,
    ) -> tuple[SyntheticRunner, DictConfig]:
        _ = (
            model_name,
            dataset_name,
            max_epochs,
            batch_size,
            device,
            dataset_kwargs,
            preprocessing_profile,
        )
        return runner, module.DATASET_CONFIG

    return build_experiment


def synthetic_holdout(_dataset: SyntheticForecastingDataset) -> SyntheticHoldout:
    return SyntheticHoldout()


def empty_split_metadata(
    _dataset: SyntheticForecastingDataset,
    *,
    n_train: int,
    n_test: int,
    n_cv_folds: int,
) -> dict[str, ContractValue]:
    _ = (n_train, n_test, n_cv_folds)
    return {}


def synthetic_dataset(
    module: ForecastingProductionModule,
    horizon: int = 7,
) -> SyntheticForecastingDataset:
    selection = resolve_forecasting_well_selection(
        module.DATASET_CONFIG,
        "multi_well",
        None,
    )
    split_identity = ForecastingSplitIdentity(
        selection.dataset_name,
        selection.selection_fingerprint,
        selection.well_mode,
        selection.selected_wells,
        "a" * 64,
        "b" * 64,
        tuple((well, "c" * 64) for well in selection.selected_wells),
        90,
        horizon,
        0,
        False,
    )
    return SyntheticForecastingDataset(selection, horizon, split_identity)


def assert_strict_consumers(
    results_root: Path,
    dataset_name: str,
    artifact_path: Path,
) -> None:
    aggregate_rows = aggregate_forecasting_results.collect_rows(results_root)
    audit_rows = collect_result_rows(results_root)
    assert len(aggregate_rows) == 1
    assert len(audit_rows) == 1
    payload = artifact_path.read_text()
    parsed = parse_json_value(payload)
    assert isinstance(parsed, dict)
    identity = resolve_forecasting_result_identity(
        PRODUCTION_WRITERS[
            tuple(name for _module, name, _class_name in PRODUCTION_WRITERS).index(
                dataset_name
            )
        ][0].DATASET_CONFIG,
        parsed,
        artifact_path,
    )
    assert identity.selection.dataset_name == dataset_name
    assert identity.horizon == 7
    contract = build_forecasting_artifact_contract(identity.selection, 7)
    assert contract.validate_existing(parsed, artifact_path) == contract.metadata()


synthetic_ganymede_dataset = synthetic_dataset
