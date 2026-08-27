from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import TypedDict

from offshore_dl.data.forecasting_well_policy import WellMode


class ExperimentDatasetOptions(TypedDict, total=False):
    filter_shutdowns: bool
    horizon: int
    input_window: int
    max_instances_per_class: int
    mode: str
    well_name: str


class ForecastingRunSpec(TypedDict):
    model: str
    horizon: int
    mode: WellMode
    well: str | None
    is_fm: bool
    is_tree: bool


class ForecastingLauncherNamespace(argparse.Namespace):
    campaign_id: str | None
    device: str
    dry_run: bool
    evaluation_track: str | None
    horizons: list[int] | None
    max_epochs: int | None
    max_samples: int | None
    models: list[str]
    modes: list[list[str]] | None
    no_mlflow: bool
    preprocessing_profile: str | None
    results_dir: str
    screening_only: bool
    skip_existing: bool
    wells: list[list[str]] | None

    def __init__(self, models: Sequence[str], results_dir: str) -> None:
        super().__init__()
        self.campaign_id = None
        self.device = "cuda"
        self.dry_run = False
        self.evaluation_track = None
        self.horizons = None
        self.max_epochs = None
        self.max_samples = None
        self.models = list(models)
        self.modes = None
        self.no_mlflow = False
        self.preprocessing_profile = None
        self.results_dir = results_dir
        self.screening_only = False
        self.skip_existing = False
        self.wells = None


class ExperimentCliNamespace(argparse.Namespace):
    batch_size: int | None
    campaign_id: str | None
    dataset: list[str]
    device: str
    evaluation_track: str | None
    horizon: int | None
    max_epochs: int | None
    max_instances: int | None
    mode: list[str] | None
    model: str
    no_mlflow: bool
    output_dir: str
    preprocessing_profile: str | None
    screening_only: bool
    well: list[str] | None

    def __init__(self, output_dir: str) -> None:
        super().__init__()
        self.batch_size = None
        self.campaign_id = None
        self.dataset = []
        self.device = "cpu"
        self.evaluation_track = None
        self.horizon = None
        self.max_epochs = None
        self.max_instances = None
        self.mode = None
        self.model = ""
        self.no_mlflow = False
        self.output_dir = output_dir
        self.preprocessing_profile = None
        self.screening_only = False
        self.well = None
