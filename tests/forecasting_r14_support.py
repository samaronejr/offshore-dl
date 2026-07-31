from __future__ import annotations

from typing import NotRequired, TypeAlias, TypedDict

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import Dataset
from typing_extensions import override

from offshore_dl.data.forecasting_split_identity import ForecastingSplitIdentity
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingWellSelection,
)
from offshore_dl.models.base import BaseModel
from scripts import run_production_ganymede
from tests.forecasting_final_result_r15_support import (
    SyntheticForecastingDataset as SyntheticForecastingDataset,
    synthetic_dataset,
)

synthetic_forecasting_dataset = synthetic_dataset


class ForecastSampleMetadata(TypedDict):
    index: int
    well_id: str
    target_start: int
    well_name: NotRequired[str]


class ForecastBatchMetadata(TypedDict):
    index: torch.Tensor
    well_id: list[str]
    target_start: torch.Tensor
    well_name: NotRequired[list[str]]


ForecastSample: TypeAlias = tuple[
    torch.Tensor,
    torch.Tensor,
    ForecastSampleMetadata,
]
ForecastBatch: TypeAlias = tuple[
    torch.Tensor,
    torch.Tensor,
    ForecastBatchMetadata,
]


class GroupedForecastDataset(Dataset[ForecastSample]):
    def __len__(self) -> int:
        return 16

    @override
    def __getitem__(self, index: int) -> ForecastSample:
        value = float(index + 1)
        return (
            torch.full((2, 1), value),
            torch.tensor([value]),
            {
                "index": index,
                "well_id": f"well-{index // 8}",
                "target_start": index % 8,
            },
        )


class GovernedForecastDataset(Dataset[ForecastSample]):
    def __init__(self, heldout_target_offset: float = 0.0) -> None:
        contract_dataset = synthetic_forecasting_dataset(
            run_production_ganymede,
            horizon=1,
        )
        self.selection: ForecastingWellSelection = contract_dataset.selection
        self.horizon: int = 1
        self.split_identity: ForecastingSplitIdentity = type(
            contract_dataset.split_identity
        )(
            self.selection.dataset_name,
            self.selection.selection_fingerprint,
            self.selection.well_mode,
            self.selection.selected_wells,
            "a" * 64,
            "b" * 64,
            tuple((well, "c" * 64) for well in self.selection.selected_wells),
            2,
            self.horizon,
            1,
            False,
        )
        self.samples_per_well: int = 8
        self.heldout_target_offset: float = heldout_target_offset

    def __len__(self) -> int:
        return len(self.selection.selected_wells) * self.samples_per_well

    @override
    def __getitem__(self, index: int) -> ForecastSample:
        well_index, local_index = divmod(index, self.samples_per_well)
        value = float(index + 1)
        target_value = value + (self.heldout_target_offset if local_index >= 6 else 0.0)
        return (
            torch.full((2, 1), value),
            torch.tensor([target_value]),
            {
                "index": index,
                "well_id": self.selection.selected_wells[well_index],
                "well_name": self.selection.selected_wells[well_index],
                "target_start": local_index,
            },
        )

    def get_metadata(self) -> dict[str, ContractValue]:
        return {
            **self.selection.metadata(),
            **self.split_identity.metadata(),
            "well_counts": {
                well: self.samples_per_well for well in self.selection.selected_wells
            },
            "length": len(self),
        }


class RecordingForecastModel(BaseModel):
    instances: list[RecordingForecastModel] = []

    def __init__(self, task: str, n_vars: int, horizon: int) -> None:
        super().__init__(task=task, n_vars=n_vars)
        self.horizon: int = horizon
        self.weight: nn.Parameter = nn.Parameter(torch.tensor(0.0))
        self.fit_indices: list[int] = []
        type(self).instances.append(self)

    @override
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -1, : self.horizon] * self.weight

    @override
    def training_step(self, batch: ForecastBatch) -> torch.Tensor:
        indices = np.asarray(batch[2]["index"].detach().cpu(), dtype=np.int64)
        self.fit_indices.extend(indices)
        predictions = self.forward(batch[0])
        return torch.mean((predictions - batch[1]) ** 2)

    @override
    def configure_optimizers(
        self,
        cfg: DictConfig | None = None,
    ) -> torch.optim.Optimizer:
        _ = cfg
        return torch.optim.SGD(self.parameters(), lr=0.001)
