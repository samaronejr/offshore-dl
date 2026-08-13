from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.datasets import ThreeWDataset
from offshore_dl.data.missingness import MissingnessLayout, add_missingness_indicators
from offshore_dl.data.preprocess_3w import preprocess_3w
from offshore_dl.data.transforms import causal_forward_fill
from offshore_dl.evaluation.cv import TemporalSplitCV
from offshore_dl.models.dummy import DummyModel
from offshore_dl.training.experiment import ExperimentRunner
from offshore_dl.utils.config import load_merged_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _threew_config(root: Path, *, n_classes: int = 2) -> DictConfig:
    cfg = load_merged_config(
        PROJECT_ROOT / "configs/base.yaml",
        PROJECT_ROOT / "configs/data/3w.yaml",
    )
    OmegaConf.update(cfg, "data.paths.raw", str(root / "raw"))
    OmegaConf.update(cfg, "data.paths.processed", str(root / "processed"))
    OmegaConf.update(cfg, "data.n_classes", n_classes)
    OmegaConf.update(cfg, "data.preprocessing.window_size", 2)
    OmegaConf.update(cfg, "data.preprocessing.window_stride", 2)
    OmegaConf.update(cfg, "data.preprocessing.cache_in_memory", False)
    return cfg


def _write_raw_instance(
    cfg: DictConfig,
    *,
    class_id: int,
    name: str,
    values: list[float],
) -> None:
    sensor = str(cfg.data.sensor_columns[0])
    path = Path(cfg.data.paths.raw) / str(class_id) / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-08-01", periods=len(values), freq="s"),
            sensor: values,
            "class": [class_id] * len(values),
        }
    ).to_parquet(path, index=False)


def _write_governed_processed_instance(
    cfg: DictConfig,
    *,
    class_id: int,
    name: str,
    values: list[float],
) -> None:
    sensors = tuple(str(column) for column in cfg.data.sensor_columns)
    sensor = sensors[0]
    frame = pd.DataFrame({sensor: values})
    profiled = add_missingness_indicators(frame, expected_columns=list(sensors))
    profiled = causal_forward_fill(profiled, limit=300, columns=[sensor])
    layout = MissingnessLayout(sensors)
    path = Path(cfg.data.paths.processed) / str(class_id) / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    profiled.loc[:, layout.ordered_columns].to_parquet(path, index=False)


class _RecordingThreeWDataset(ThreeWDataset):
    def __init__(self, config: DictConfig) -> None:
        self.imputer_fit_calls: list[tuple[int, ...]] = []
        super().__init__(config=config)

    def fit_input_imputer_for_samples(self, sample_indices: list[int]) -> None:
        self.imputer_fit_calls.append(tuple(sample_indices))
        super().fit_input_imputer_for_samples(sample_indices)


def test_preprocess_3w_output_is_consumable_under_governed_schema(
    tmp_path: Path,
) -> None:
    cfg = _threew_config(tmp_path, n_classes=1)
    _write_raw_instance(
        cfg,
        class_id=0,
        name="governed",
        values=[0.0, np.nan, 2.0, 3.0],
    )
    layout = MissingnessLayout(tuple(str(column) for column in cfg.data.sensor_columns))

    stats = preprocess_3w(cfg)
    processed_path = Path(cfg.data.paths.processed) / "0" / "governed.parquet"
    processed = pd.read_parquet(processed_path)
    dataset = ThreeWDataset(config=cfg)

    assert stats["errors"] == []
    feature_width = len(layout.ordered_columns)
    assert tuple(processed.columns[:feature_width]) == layout.ordered_columns
    assert tuple(processed.columns[feature_width:]) == ("class",)
    assert processed["class"].tolist() == [0, 0, 0, 0]
    assert dataset.feature_schema.ordered_feature_names == layout.ordered_columns
    assert len(dataset) == 2

    measured_zero = processed.iloc[0]
    explicit_missing = processed.iloc[1]
    absent_sensor = layout.base_columns[1]
    measured_sensor = layout.base_columns[0]
    assert measured_zero[measured_sensor] == 0.0
    assert measured_zero[f"{measured_sensor}__was_missing"] == 0.0
    assert measured_zero[f"{measured_sensor}__was_absent"] == 0.0
    assert explicit_missing[f"{measured_sensor}__was_missing"] == 1.0
    assert explicit_missing[f"{measured_sensor}__was_absent"] == 0.0
    assert processed[f"{absent_sensor}__was_missing"].eq(0.0).all()
    assert processed[f"{absent_sensor}__was_absent"].eq(1.0).all()


def test_threew_runner_fits_imputer_without_heldout_sentinel(
    tmp_path: Path,
) -> None:
    cfg = _threew_config(tmp_path)
    for class_id, name, value in (
        (0, "00_train", 1.0),
        (0, "01_train", 2.0),
        (1, "02_train", 3.0),
        (1, "03_train", 4.0),
    ):
        _write_governed_processed_instance(
            cfg,
            class_id=class_id,
            name=name,
            values=[value, value],
        )
    _write_governed_processed_instance(
        cfg,
        class_id=1,
        name="04_heldout_sentinel",
        values=[1000.0, np.nan],
    )
    dataset = _RecordingThreeWDataset(cfg)
    runner = ExperimentRunner(
        model_class=DummyModel,
        dataset=dataset,
        cv_strategy=TemporalSplitCV(train_ratio=0.75),
        cfg=cfg,
        model_kwargs={"task": "classification", "n_classes": 2},
    )

    _ = runner.run_nested(
        train_pool=np.arange(4, dtype=np.int64),
        test_indices=np.asarray([4], dtype=np.int64),
        use_mlflow=False,
    )

    assert dataset.imputer_fit_calls == [(0, 1, 2), (0, 1, 2, 3)]
    channel = dataset.imputation_metadata[0]
    assert channel["fill_value"] == pytest.approx(2.5)
    assert channel["fill_value"] != pytest.approx(0.0)
    assert channel["fill_value"] != pytest.approx(3.0)

    heldout, target, _metadata = dataset[4]
    width = len(dataset.missingness_layout.base_columns)
    assert target == 1
    assert heldout[0, 0].item() == pytest.approx(1000.0)
    assert heldout[1, 0].item() == pytest.approx(2.5)
    assert heldout[0, width].item() == 0.0
    assert heldout[0, 2 * width].item() == 0.0
    assert heldout[1, width].item() == 1.0
    assert heldout[1, 2 * width].item() == 0.0
    assert torch.isfinite(heldout).all()
