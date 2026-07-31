from __future__ import annotations

import os
import sys
from pathlib import Path
from collections.abc import Callable
from typing import Final, Protocol, TypedDict, cast, final

import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.forecasting_artifact_consumer import (
    load_forecasting_artifact_for_consumer,
)
from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_split_identity import ForecastingSplitIdentity
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingWellSelection,
    build_forecasting_artifact_contract,
    resolve_forecasting_well_selection,
)
from offshore_dl.evaluation.scalar_metric import is_json_object, parse_json_value
from scripts import (
    run_production_ganymede,
    run_production_inner_mongolia,
    run_production_spe_berg,
    run_production_volve,
)
from scripts.sweep_utils import EvalResult, SplitMetadata


class _DirectResult(TypedDict):
    status: str
    claim_grade: bool
    nonclaim_reason: str
    max_samples: int
    n_test: int
    split_metadata: SplitMetadata


class _ProductionLauncher(Protocol):
    DATASET_CONFIG: DictConfig
    __file__: str | None
    __dict__: dict[str, object]

    def main(self) -> None: ...


_RunDirect = Callable[[str, int, int | None], _DirectResult]

LAUNCHERS: Final = (
    (run_production_ganymede, "GanymedeDataset"),
    (run_production_spe_berg, "SPEBergDataset"),
    (run_production_volve, "VolveDataset"),
    (run_production_inner_mongolia, "InnerMongoliaDataset"),
)

@final
class _Holdout:
    def split(self, _count: int) -> tuple[np.ndarray, np.ndarray]:
        return np.array([0, 1]), np.array([2, 3])


@final
class _InnerCv:
    def get_splits(self, _count: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(np.array([0]), np.array([1]))]


@final
class _Model:
    def __init__(
        self,
        *,
        task: str,
        n_vars: int,
        horizon: int,
        window_size: int,
        target_channel: int,
    ) -> None:
        assert (task, n_vars, horizon, window_size, target_channel) == (
            "forecasting",
            1,
            7,
            90,
            0,
        )


@final
class _Dataset:
    n_vars: Final = 1
    _target_col_idx: Final = 0
    horizon: Final = 7
    input_window: Final = 90
    gap: Final = 0
    _samples: Final = ((0, 0), (0, 1), (0, 2), (0, 3))

    def __init__(self, selection: ForecastingWellSelection) -> None:
        self.selection: ForecastingWellSelection = selection
        self.split_identity: ForecastingSplitIdentity = ForecastingSplitIdentity(
            selection.dataset_name,
            selection.selection_fingerprint,
            selection.well_mode,
            selection.selected_wells,
            "a" * 64,
            "b" * 64,
            tuple((well, "c" * 64) for well in selection.selected_wells),
            90,
            7,
            0,
            False,
        )
        self.cfg: DictConfig = OmegaConf.create(
            {
                "data": {
                    "cv_gap_policy": "explicit",
                    "cv_gap": 0,
                    "forecasting": {"mase_seasonal_period": 1},
                }
            }
        )

    def __len__(self) -> int:
        return 4

    def get_metadata(self) -> dict[str, ContractValue]:
        return {
            **self.selection.metadata(),
            **self.split_identity.metadata(),
            "well_counts": {well: 1 for well in self.selection.selected_wells},
            "length": len(self.selection.selected_wells),
        }


@pytest.mark.parametrize(("launcher", "dataset_attribute"), LAUNCHERS)
@pytest.mark.parametrize("failure", (None, "temp_fsync", "replace", "parent_fsync"))
def test_each_direct_fm_cap_is_explicitly_nonclaim(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    launcher: object,
    dataset_attribute: str,
    failure: str | None,
) -> None:
    production = cast(_ProductionLauncher, launcher)
    run_direct = cast(_RunDirect, production.__dict__["_run_fm_multi_well"])
    selection = resolve_forecasting_well_selection(
        production.DATASET_CONFIG, "multi_well", None
    )
    dataset = _Dataset(selection)

    def dataset_factory(
        _config_path: str,
        *,
        horizon: int,
        mode: str,
        filter_shutdowns: bool,
    ) -> _Dataset:
        assert (horizon, mode, filter_shutdowns) == (7, "multi_well", False)
        return dataset

    def evaluate(
        _model: _Model,
        _dataset: _Dataset,
        indices: np.ndarray,
        *,
        max_samples: int | None,
        train_idx: np.ndarray,
    ) -> EvalResult:
        assert len(train_idx) >= 1
        selected = indices[:max_samples]
        return {
            "metrics": {"mae": 1.0},
            "sample_indices": selected,
            "predictions": np.ones((len(selected), 7)),
            "targets": np.ones((len(selected), 7)),
            "mase_seasonal_period": 1,
        }

    def model_factory(_name: str) -> type[_Model]:
        return _Model

    def holdout_factory(_dataset: object) -> _Holdout:
        return _Holdout()

    def cv_factory(_dataset: object, _pool: object) -> _InnerCv:
        return _InnerCv()

    def aggregate(_folds: object) -> dict[str, float]:
        return {"mae_mean": 1.0}

    monkeypatch.setattr(launcher, dataset_attribute, dataset_factory)
    monkeypatch.setattr(launcher, "_load_fm_class", model_factory)
    monkeypatch.setattr(launcher, "_make_holdout", holdout_factory)
    monkeypatch.setattr(launcher, "_make_inner_cv", cv_factory)
    monkeypatch.setattr(launcher, "_zero_shot_evaluate", evaluate)
    monkeypatch.setattr(launcher, "_aggregate", aggregate)
    results_root = tmp_path / selection.dataset_name
    monkeypatch.setattr(launcher, "RESULTS_DIR", results_root)

    real_fsync = os.fsync
    fsync_calls = 0

    def fault_fsync(descriptor: int) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        if failure == "temp_fsync" and fsync_calls == 1:
            raise OSError("synthetic temp fsync")
        if failure == "parent_fsync" and fsync_calls == 2:
            raise OSError("synthetic parent fsync")
        real_fsync(descriptor)

    if failure in {"temp_fsync", "parent_fsync"}:
        monkeypatch.setattr(os, "fsync", fault_fsync)
    elif failure == "replace":
        def fail_replace(
            _source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            _target: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            *,
            src_dir_fd: int | None = None,
            dst_dir_fd: int | None = None,
        ) -> None:
            _ = (src_dir_fd, dst_dir_fd)
            raise OSError("synthetic replace")

        monkeypatch.setattr(os, "replace", fail_replace)

    artifact = build_forecasting_artifact_contract(selection, 7)
    path = results_root / "chronos" / artifact.filename
    if failure is not None:
        with pytest.raises(OSError, match="synthetic"):
            _ = run_direct("chronos", 7, 1)
        assert tuple(path.parent.glob(f".{path.name}.*.tmp")) == ()
        if failure == "parent_fsync":
            assert path.exists()
        else:
            assert not results_root.exists()
        return

    result = run_direct("chronos", 7, 1)

    published = parse_json_value(path.read_text())
    assert is_json_object(published)
    nonclaim, _identity = load_forecasting_artifact_for_consumer(
        production.DATASET_CONFIG, path
    )
    assert result["status"] == "diagnostic"
    assert result["claim_grade"] is False
    assert result["nonclaim_reason"] == "max_samples"
    assert result["max_samples"] == 1
    assert result["n_test"] == 1
    assert result["split_metadata"]["n_test"] == 1
    assert published["status"] == "diagnostic"
    assert published["claim_grade"] is False
    assert published["nonclaim_reason"] == "max_samples"
    assert published["max_samples"] == 1
    assert published["n_test"] == 1
    for key in ("test_indices", "test_predictions", "test_targets"):
        value = nonclaim[key]
        assert isinstance(value, list)
        assert len(value) == 1
    with pytest.raises(FeatureSchemaContractError):
        _ = artifact.validate_existing(nonclaim, path)


@pytest.mark.parametrize(("launcher", "_dataset_attribute"), LAUNCHERS)
def test_each_launcher_summary_reports_capped_run_as_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    launcher: object,
    _dataset_attribute: str,
) -> None:
    production = cast(_ProductionLauncher, launcher)
    selection = resolve_forecasting_well_selection(
        production.DATASET_CONFIG,
        "multi_well",
        None,
    )
    results_root = tmp_path / selection.dataset_name

    def diagnostic_run(
        model_name: str,
        horizon: int,
        max_samples: int | None = None,
    ) -> dict[str, object]:
        assert (model_name, horizon, max_samples) == ("chronos", 7, 1)
        return {
            "status": "diagnostic",
            "claim_grade": False,
            "nonclaim_reason": "max_samples",
            "max_samples": 1,
            "test_metrics": {"mae": 1.0},
        }

    monkeypatch.setattr(launcher, "_run_fm_multi_well", diagnostic_run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(Path(production.__file__ or "launcher.py")),
            "--models",
            "chronos",
            "--horizons",
            "7",
            "--modes",
            "multi_well",
            "--max-samples",
            "1",
            "--results-dir",
            str(results_root),
            "--no-mlflow",
        ],
    )

    production.main()

    summaries = tuple(results_root.rglob("summary_production_*.json"))
    assert len(summaries) == 1
    summary = parse_json_value(summaries[0].read_text())
    assert isinstance(summary, list) and len(summary) == 1
    entry = summary[0]
    assert is_json_object(entry)
    assert entry["status"] == "diagnostic"
    assert entry["claim_grade"] is False
    assert entry["nonclaim_reason"] == "max_samples"
    output = capsys.readouterr().out
    assert "OK: 0" in output
    assert "Diagnostic: 1" in output
