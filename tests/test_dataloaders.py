from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from offshore_dl.data.dataloaders import BalancedBatchSampler
from offshore_dl.data.preprocess_cdf import preprocess_cdf
from offshore_dl.data.preprocess_inner_mongolia import preprocess_inner_mongolia


def test_cdf_preprocess_uses_neutral_fill_for_leading_nan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, pd.DataFrame] = {}

    raw = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="D"),
            "well_id": ["well-a", "well-a", "well-a"],
            "sensor": [np.nan, 7.0, 9.0],
        }
    )

    def fake_to_parquet(self: pd.DataFrame, path: Path) -> None:
        captured["df"] = self.copy()

    monkeypatch.setattr(pd, "read_csv", lambda _path: raw)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", fake_to_parquet)

    cfg = OmegaConf.create(
        {
            "data": {
                "paths": {"raw": str(tmp_path / "raw.csv"), "processed": str(tmp_path)},
                "timestamp_column": "timestamp",
                "well_column": "well_id",
                "sensor_columns": ["sensor"],
                "column_renames": {},
            }
        }
    )

    preprocess_cdf(cfg)

    assert captured["df"]["sensor"].tolist() == [0.0, 7.0, 9.0]


def test_inner_mongolia_preprocess_uses_neutral_fill_for_leading_liquid_level(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, pd.DataFrame] = {}
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "well-a.xlsx").touch()
    index = pd.date_range("2024-01-01", periods=3, freq="D", name="date")
    production = pd.DataFrame(
        {"daily_gas_volume_1e4m3": [10.0, 11.0, 12.0]},
        index=index,
    )
    liquid_level = pd.DataFrame(
        {"liquid_level_severity": [3]},
        index=pd.DatetimeIndex([index[1]], name="date"),
    )

    def fake_to_parquet(self: pd.DataFrame, path: Path) -> None:
        captured["df"] = self.copy()

    monkeypatch.setattr(
        "offshore_dl.data.preprocess_inner_mongolia._read_production_sheet",
        lambda _path: production.copy(),
    )
    monkeypatch.setattr(
        "offshore_dl.data.preprocess_inner_mongolia._read_liquid_level_sheet",
        lambda _path: liquid_level.copy(),
    )
    monkeypatch.setattr(pd.DataFrame, "to_parquet", fake_to_parquet)

    cfg = OmegaConf.create(
        {
            "data": {
                "paths": {"raw": str(raw_dir), "processed": str(tmp_path / "processed")},
                "preprocessing": {
                    "shutdown_zero_days": 2,
                    "ema_columns": [],
                    "ema_windows": [],
                    "log_transform_columns": [],
                    "log_eps": 1e-6,
                    "min_production_days": 1,
                    "shutdown_column": "missing_shutdown_column",
                },
            }
        }
    )

    preprocess_inner_mongolia(cfg)

    assert captured["df"]["liquid_level_severity"].tolist() == [0.0, 3.0, 3.0]


def test_balanced_sampler_repeats_order_with_same_seed() -> None:
    labels = [0] * 20 + [1] * 20 + [2] * 20

    first = list(BalancedBatchSampler(labels, batch_size=6, seed=123))
    second = list(BalancedBatchSampler(labels, batch_size=6, seed=123))

    assert first == second


def test_balanced_sampler_changes_order_with_different_seed() -> None:
    labels = [0] * 20 + [1] * 20 + [2] * 20

    first = list(BalancedBatchSampler(labels, batch_size=6, seed=123))
    second = list(BalancedBatchSampler(labels, batch_size=6, seed=124))

    assert first != second
