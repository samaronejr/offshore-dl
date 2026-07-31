from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import (
    TYPE_CHECKING,
    Final,
    Literal,
    Protocol,
    Self,
)

import numpy as np
from numpy.typing import NDArray
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.preprocess_ganymede import preprocess_ganymede
from offshore_dl.data.preprocess_inner_mongolia import preprocess_inner_mongolia
from offshore_dl.data.preprocess_spe_berg import preprocess_spe_berg
from offshore_dl.data.preprocess_volve import preprocess_volve
from offshore_dl.utils.config import load_merged_config
from tests.forecasting_preprocessing_support import config as forecasting_config

PROJECT_ROOT: Final = Path(__file__).resolve().parent.parent
ForecastingName = Literal["ganymede", "spe_berg", "volve", "inner_mongolia"]
_ConfigScalar = str | int | float | bool | None
_ConfigValue = _ConfigScalar | Sequence[_ConfigScalar]
_CdfStatValue = int | str | Sequence[str] | Mapping[str, float]


if TYPE_CHECKING:
    class _ExcelWriter(Protocol):
        def __enter__(self) -> Self: ...

        def __exit__(
            self,
            *exc: type[BaseException] | BaseException | TracebackType | None,
        ) -> None: ...

    class _DataFrame(Protocol):
        def set_index(self, keys: str, /) -> _DataFrame: ...

        def to_csv(self, path: Path, /, *, index: bool) -> None: ...

        def to_excel(
            self,
            writer: _ExcelWriter,
            /,
            *,
            sheet_name: str,
            index: bool = True,
            header: bool = True,
            startrow: int = 0,
        ) -> None: ...

        def to_parquet(self, path: Path, /, *, index: bool) -> None: ...

    class _DateRange(Protocol):
        def __call__(
            self, start: str, /, *, periods: int, freq: str
        ) -> Sequence[datetime]: ...

    class _Timedelta(Protocol):
        def __call__(self, *, days: int) -> timedelta: ...

    _FrameCell = _ConfigScalar | np.float64 | datetime
    _FrameColumn = float | Sequence[_FrameCell] | NDArray[np.float64]
    _FrameInput = (
        Mapping[str | int, _FrameColumn]
        | Sequence[Mapping[str, _ConfigScalar]]
    )

    _data_frame: Callable[[_FrameInput], _DataFrame]
    _date_range: _DateRange
    _excel_writer: Callable[[Path], _ExcelWriter]
    _preprocess_cdf: Callable[[DictConfig], Mapping[str, _CdfStatValue]]
    _select_config: Callable[[DictConfig, str], _ConfigValue]
    _timedelta: _Timedelta
    _timestamp: Callable[[str], datetime]
else:
    import pandas as _pandas

    from offshore_dl.data.preprocess_cdf import preprocess_cdf as _preprocess_cdf

    _data_frame = _pandas.DataFrame
    _date_range = _pandas.date_range
    _excel_writer = _pandas.ExcelWriter
    _select_config = OmegaConf.select
    _timedelta = _pandas.Timedelta
    _timestamp = _pandas.Timestamp


def config_string(cfg: DictConfig, key: str) -> str:
    value = _select_config(cfg, key)
    if not isinstance(value, str):
        raise AssertionError(f"{key} must be a string")
    return value


def config_path(cfg: DictConfig, key: str) -> Path:
    value = _select_config(cfg, key)
    if not isinstance(value, str):
        raise AssertionError(f"{key} must be a path string")
    return Path(value)


def config_ints(cfg: DictConfig, key: str) -> tuple[int, ...]:
    value = _select_config(cfg, key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise AssertionError(f"{key} must be an integer sequence")
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise AssertionError(f"{key} must contain only integers")
    return tuple(
        item for item in value if isinstance(item, int) and not isinstance(item, bool)
    )


def config_strings(cfg: DictConfig, key: str) -> tuple[str, ...]:
    value = _select_config(cfg, key)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise AssertionError(f"{key} must be a string sequence")
    if any(not isinstance(item, str) for item in value):
        raise AssertionError(f"{key} must contain only strings")
    return tuple(item for item in value if isinstance(item, str))


def _base_config(name: str) -> DictConfig:
    return load_merged_config(
        PROJECT_ROOT / "configs" / "base.yaml",
        PROJECT_ROOT / "configs" / "data" / f"{name}.yaml",
    )


def threew_config(root: Path) -> DictConfig:
    cfg = _base_config("3w")
    processed = root / "processed" / "3w"
    OmegaConf.update(cfg, "data.paths.processed", str(processed))
    sensors = list(config_strings(cfg, "data.sensor_columns"))
    for class_id, prefix in ((0, "real"), (1, "SIMULATED"), (7, "DRAWN")):
        frame = _data_frame(
            {
                "timestamp": _date_range("2020-01-01", periods=100, freq="s"),
                **{
                    column: np.arange(100, dtype=np.float64) + class_id
                    for column in sensors
                },
            }
        )
        path = processed / str(class_id) / f"{prefix}_{class_id}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
    return cfg


def cdf_config(root: Path) -> DictConfig:
    cfg = _base_config("cdf")
    raw = root / "raw" / "cdf.csv"
    processed = root / "processed" / "cdf"
    OmegaConf.update(cfg, "data.paths.raw", str(raw))
    OmegaConf.update(cfg, "data.paths.processed", str(processed))
    sensors = list(config_strings(cfg, "data.sensor_columns"))
    frame = _data_frame(
        {
            "timestamp": _date_range("2020-01-01", periods=100, freq="h"),
            "PH (CBM) 1st Stage Poly Eff Dev": np.nan,
            **{
                column: np.arange(100, dtype=np.float64) + index
                for index, column in enumerate(sensors)
            },
        }
    )
    raw.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(raw, index=False)
    _ = _preprocess_cdf(cfg)
    return cfg


def forecasting_dataset_config(root: Path, name: ForecastingName) -> DictConfig:
    cfg = forecasting_config(PROJECT_ROOT / "configs", name, root)
    if name != "ganymede":
        OmegaConf.update(
            cfg,
            "data.preprocessing_contract.separate_log1p_feature.enabled",
            False,
        )
        OmegaConf.update(
            cfg,
            "data.preprocessing_contract.separate_log1p_feature.source_column",
            None,
        )
        OmegaConf.update(
            cfg,
            "data.preprocessing_contract.separate_log1p_feature.output_column",
            None,
        )
    match name:
        case "ganymede":
            _write_ganymede(cfg)
            _ = preprocess_ganymede(cfg)
        case "spe_berg":
            _write_spe_berg(cfg)
            _ = preprocess_spe_berg(cfg)
        case "volve":
            _write_volve(cfg)
            _ = preprocess_volve(cfg)
        case "inner_mongolia":
            _write_inner_mongolia(cfg)
            _ = preprocess_inner_mongolia(cfg)
    return cfg


def _policy_wells(cfg: DictConfig) -> tuple[str, ...]:
    return config_strings(
        cfg, "data.preprocessing_contract.well_policy.eligible_wells"
    )


def _write_ganymede(cfg: DictConfig) -> None:
    rows = 120
    values: list[dict[str, str | float]] = []
    for well_index, well in enumerate(_policy_wells(cfg)):
        for day in range(rows):
            values.append(
                {
                    "DAYTIME": str(
                        _timestamp("2020-01-01") + _timedelta(days=day)
                    ),
                    "WELLNAME": well,
                    **{
                        column: float(day + well_index + 1)
                        for column in config_strings(cfg, "data.feature_columns")
                    },
                }
            )
    raw = config_path(cfg, "data.paths.raw")
    raw.parent.mkdir(parents=True, exist_ok=True)
    _data_frame(values).to_csv(raw, index=False)


def _write_spe_berg(cfg: DictConfig) -> None:
    raw = config_path(cfg, "data.paths.raw")
    columns = {
        "Time (Days)": "days",
        "Gas Volume": "MMscf",
        "Oil Volume": "stb",
        "Water Volume": "stb",
        "Gas Lift Inj Volume": "MMscf",
        "Choke Size": "in",
        "Casing Pressure": "psia",
        "Tubing Pressure": "psia",
        "Active Pressure": "psia",
        "Line Pressure": "psia",
        "Calculated Sandface Pressure": "psia",
    }
    static = _data_frame(
        {
            "Feature": [
                "# Stages",
                "Lateral Length (ft)",
                "TVD (ft)",
                "Porosity",
                "Gas Saturation",
                "Initial Pressure Estimate (psi)",
            ],
            "Value": [1.0] * 6,
        }
    ).set_index("Feature")
    for well in _policy_wells(cfg):
        rows = 249 if well == "well_11" else 181
        frame = _data_frame(
            {
                column: [unit, *np.arange(1, rows + 1, dtype=np.float64)]
                for column, unit in columns.items()
            }
        )
        path = raw / f"dataset_1_{well}.xlsx"
        path.parent.mkdir(parents=True, exist_ok=True)
        with _excel_writer(path) as writer:
            frame.to_excel(writer, sheet_name="Production Data", index=False)
            static.to_excel(writer, sheet_name="Well Data")


def _write_volve(cfg: DictConfig) -> None:
    values: list[dict[str, str | float]] = []
    for well_index, well in enumerate(_policy_wells(cfg)):
        rows = 160 if well == "NO_15_9-F-5_AH" else 181
        raw_well = well.replace("NO_15_9-", "NO 15/9-").replace("_", " ")
        for day in range(rows):
            values.append(
                {
                    "DATEPRD": str(
                        _timestamp("2020-01-01") + _timedelta(days=day)
                    ),
                    "FLOW_KIND": "production",
                    "WELL_BORE_CODE": raw_well,
                    **{
                        column: float(day + well_index + 1)
                        for column in config_strings(
                            cfg,
                            "data.preprocessing_contract.causal_features.ema.columns",
                        )
                    },
                }
            )
    for day in range(181):
        values.append(
            {
                "DATEPRD": str(
                    _timestamp("2020-01-01") + _timedelta(days=day)
                ),
                "FLOW_KIND": "injection",
                "WELL_BORE_CODE": "NO 15/9-F-4 AH",
                **{
                    column: float(day + 1)
                    for column in config_strings(
                        cfg,
                        "data.preprocessing_contract.causal_features.ema.columns",
                    )
                },
            }
        )
    path = (
        config_path(cfg, "data.paths.raw")
        / "Volve production data.xlsx"
        / "Volve production data.xlsx"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with _excel_writer(path) as writer:
        _data_frame(values).to_excel(
            writer, sheet_name="Daily Production Data", index=False
        )


def _write_inner_mongolia(cfg: DictConfig) -> None:
    raw = config_path(cfg, "data.paths.raw")
    well_rows = [
        (well, 180 if well == "57-14X" else 181)
        for well in _policy_wells(cfg)
    ]
    well_rows.append(("56-14X", 177))
    for well, rows in well_rows:
        dates = _date_range("2020-01-01", periods=rows, freq="D")
        frame = _data_frame(
            {0: dates, **{column: 1.0 for column in range(1, 24)}}
        )
        path = raw / f"{well}.xlsx"
        path.parent.mkdir(parents=True, exist_ok=True)
        with _excel_writer(path) as writer:
            frame.to_excel(writer, sheet_name="production", index=False, header=False, startrow=2)
            _data_frame({0: dates, 1: ["携液生产"] * rows}).to_excel(
                writer, sheet_name="liquid", index=False, header=False, startrow=1
            )
