from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Never, Protocol

import numpy as np
import pytest
from numpy.typing import NDArray
from omegaconf import DictConfig
from typing_extensions import override

from offshore_dl.data.forecasting_artifact_contract import (
    ContractValue,
    ForecastingArtifactContract,
    SelectionMetadata,
)
from offshore_dl.data.forecasting_split_identity import ForecastingSplitIdentity
from offshore_dl.data.forecasting_well_selection import ForecastingWellSelection
from offshore_dl.utils.serialization import SerializableInput
from scripts import run_ganymede_lightgbm, run_production_ganymede
from tests.forecasting_r14_support import (
    SyntheticForecastingDataset,
    synthetic_forecasting_dataset,
)


class RunHorizon(Protocol):
    def __call__(
        self,
        cfg_path: str,
        horizon: int,
        max_samples: int | None,
        output_dir: Path,
        /,
    ) -> dict[str, ContractValue]: ...


if TYPE_CHECKING:
    run_lightgbm_horizon: RunHorizon
else:
    run_lightgbm_horizon = getattr(run_ganymede_lightgbm, "run_horizon")


class OneFoldCv:
    def __init__(
        self,
        *,
        groups: NDArray[np.int64],
        n_splits: int,
        min_train_ratio: float,
        gap: int,
    ) -> None:
        _ = (groups, n_splits, min_train_ratio, gap)

    @staticmethod
    def get_splits(
        _size: int,
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        return [(np.array([0, 1]), np.array([2]))]


class OuterHoldout:
    def __init__(
        self,
        *,
        test_ratio: float,
        groups: NDArray[np.int64],
        gap: int,
    ) -> None:
        _ = (test_ratio, groups, gap)

    @staticmethod
    def split(size: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        return np.arange(size - 1), np.array([size - 1])


class EmptyOuterHoldout(OuterHoldout):
    @staticmethod
    @override
    def split(size: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        _ = size
        return np.array([], dtype=np.int64), np.array([0])


class NoFoldCv(OneFoldCv):
    @staticmethod
    @override
    def get_splits(
        _size: int,
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        return []


class CountMismatchedSplits:
    def __iter__(
        self,
    ) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        return iter([(np.array([0, 1]), np.array([2]))])

    def __len__(self) -> int:
        return 2


class CountMismatchedCv:
    def __init__(
        self,
        *,
        groups: NDArray[np.int64],
        n_splits: int,
        min_train_ratio: float,
        gap: int,
    ) -> None:
        _ = (groups, n_splits, min_train_ratio, gap)

    @staticmethod
    def get_splits(_size: int) -> CountMismatchedSplits:
        return CountMismatchedSplits()


class AmbiguousArtifactContract:
    def __init__(self, contract: ForecastingArtifactContract) -> None:
        self._contract: ForecastingArtifactContract = contract
        self.filename: str = contract.filename

    def validate(
        self,
        dataset_metadata: Mapping[str, ContractValue],
        payload: dict[str, ContractValue],
        output_path: str | Path,
    ) -> SelectionMetadata:
        payload["result_evidence"] = {"kind": "ensemble_stack", "model_count": 2}
        return self._contract.validate(dataset_metadata, payload, output_path)

    def complete_result_payload(
        self,
        payload: dict[str, SerializableInput],
        dataset_metadata: Mapping[str, ContractValue],
        output_path: str | Path,
    ) -> dict[str, ContractValue]:
        payload["result_evidence"] = {"kind": "ensemble_stack", "model_count": 2}
        return self._contract.complete_result_payload(
            payload, dataset_metadata, output_path
        )


@dataclass(frozen=True, slots=True)
class FeatureImportanceModel:
    feature_importances_: NDArray[np.float64]

    def predict(self, values: NDArray[np.float32]) -> NDArray[np.float32]:
        return np.ones(len(values), dtype=np.float32)


def lightgbm_data() -> run_ganymede_lightgbm.SupervisedData:
    dataset = synthetic_forecasting_dataset(run_production_ganymede)
    wells = dataset.selection.selected_wells
    sample_meta: list[run_ganymede_lightgbm.SampleMeta] = [
        {
            "well_name": well,
            "well_idx": index,
            "start_idx": index,
            "input_end": index,
            "target_start": index,
            "target_end": index + 7,
        }
        for index, well in enumerate(wells)
    ]
    return run_ganymede_lightgbm.SupervisedData(
        X=np.ones((len(wells), 2), dtype=np.float32),
        y=np.ones((len(wells), 7), dtype=np.float32),
        groups=np.arange(len(wells), dtype=np.int64),
        feature_names=["a", "b"],
        sample_meta=sample_meta,
    )


def install_valid_lightgbm_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SyntheticForecastingDataset, run_ganymede_lightgbm.SupervisedData]:
    dataset = synthetic_forecasting_dataset(run_production_ganymede)
    supervised = lightgbm_data()

    def load_config(_base: str, _dataset: str) -> DictConfig:
        return run_production_ganymede.DATASET_CONFIG

    def load_frames(
        _processed_dir: Path,
        _selection: ForecastingWellSelection,
    ) -> list[Never]:
        return []

    def split_identity(
        cfg: DictConfig,
        processed_dir: Path,
        selection: ForecastingWellSelection,
        *,
        input_window: int,
        horizon: int,
        gap: int,
        filter_shutdowns: bool,
    ) -> ForecastingSplitIdentity:
        _ = (
            cfg,
            processed_dir,
            selection,
            input_window,
            horizon,
            gap,
            filter_shutdowns,
        )
        return dataset.split_identity

    def build_supervised(
        wells: list[Never],
        *,
        target_col: str,
        input_window: int,
        horizon: int,
        gap: int,
        max_samples: int | None,
    ) -> run_ganymede_lightgbm.SupervisedData:
        _ = (wells, target_col, input_window, horizon, gap, max_samples)
        return supervised

    def evaluate(
        data: run_ganymede_lightgbm.SupervisedData,
        train_idx: NDArray[np.int64],
        eval_idx: NDArray[np.int64],
        params: dict[str, float | int],
        mase_seasonal_period: int,
    ) -> tuple[dict[str, float], list[FeatureImportanceModel]]:
        _ = (data, train_idx, eval_idx, params, mase_seasonal_period)
        return {"mae": 1.0}, [
            FeatureImportanceModel(np.ones(2)) for _ in range(7)
        ]

    monkeypatch.setattr(run_ganymede_lightgbm, "load_merged_config", load_config)
    monkeypatch.setattr(run_ganymede_lightgbm, "load_selected_well_frames", load_frames)
    monkeypatch.setattr(
        run_ganymede_lightgbm,
        "build_forecasting_dataset_split_identity",
        split_identity,
    )
    monkeypatch.setattr(run_ganymede_lightgbm, "_build_supervised_data", build_supervised)
    monkeypatch.setattr(run_ganymede_lightgbm, "GroupedTemporalHoldoutSplitter", OuterHoldout)
    monkeypatch.setattr(run_ganymede_lightgbm, "GroupedExpandingWindowCV", OneFoldCv)
    monkeypatch.setattr(run_ganymede_lightgbm, "_evaluate_split", evaluate)
    return dataset, supervised
