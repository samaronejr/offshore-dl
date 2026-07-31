from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Final, Protocol, cast, final

import pytest
from omegaconf import DictConfig

from offshore_dl.data.forecasting_split_identity import ForecastingSplitIdentity
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingWellSelection,
    build_forecasting_artifact_contract,
    resolve_forecasting_well_selection,
)
from scripts import (
    run_production_inner_mongolia,
    run_production_spe_berg,
    run_production_volve,
)


class _ProductionLauncher(Protocol):
    DATASET_CONFIG: DictConfig
    __file__: str | None

    def main(self) -> None: ...

    def atomic_write_text(
        self,
        path: Path,
        text: str,
        *,
        encoding: str = "utf-8",
    ) -> None: ...


LAUNCHERS: Final = (
    (run_production_spe_berg, "SPEBergDataset"),
    (run_production_volve, "VolveDataset"),
    (run_production_inner_mongolia, "InnerMongoliaDataset"),
)


@final
class _Dataset:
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

    def get_metadata(self) -> dict[str, ContractValue]:
        return {
            **self.selection.metadata(),
            **self.split_identity.metadata(),
            "well_counts": {well: 1 for well in self.selection.selected_wells},
            "length": len(self.selection.selected_wells),
        }


@pytest.mark.parametrize(("launcher", "dataset_attribute"), LAUNCHERS)
@pytest.mark.parametrize("preexisting", (False, True))
def test_unavailable_stub_writer_is_atomic_on_replace_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    launcher: object,
    dataset_attribute: str,
    preexisting: bool,
) -> None:
    production = cast(_ProductionLauncher, launcher)
    selection = resolve_forecasting_well_selection(
        production.DATASET_CONFIG, "multi_well", None
    )
    dataset = _Dataset(selection)

    def dataset_factory(
        _config_path: str,
        *,
        horizon: int,
        mode: str,
        well_name: object = None,
        filter_shutdowns: bool,
    ) -> _Dataset:
        assert (horizon, mode, well_name, filter_shutdowns) == (
            7,
            "multi_well",
            None,
            False,
        )
        return dataset

    def unavailable(
        _model: str, _horizon: int, *, max_samples: int | None
    ) -> object:
        assert max_samples is None
        raise ImportError("synthetic unavailable foundation model")

    def fail_replace(
        _source: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        _target: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
    ) -> None:
        _ = (src_dir_fd, dst_dir_fd)
        raise OSError("synthetic unavailable-stub replace")

    results_root = tmp_path / selection.dataset_name
    artifact = build_forecasting_artifact_contract(selection, 7)
    target = results_root / "timesfm" / artifact.filename
    original = b"existing unavailable artifact\n"
    if preexisting:
        target.parent.mkdir(parents=True)
        _ = target.write_bytes(original)

    monkeypatch.setattr(launcher, dataset_attribute, dataset_factory)
    monkeypatch.setattr(launcher, "_run_fm_multi_well", unavailable)
    monkeypatch.setattr(launcher, "RESULTS_DIR", results_root)
    monkeypatch.setattr(os, "replace", fail_replace)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(Path(production.__file__ or "launcher.py")),
            "--models",
            "timesfm",
            "--horizons",
            "7",
            "--modes",
            "multi_well",
            "--results-dir",
            str(results_root),
            "--no-mlflow",
        ],
    )

    with pytest.raises(OSError, match="unavailable-stub replace"):
        production.main()

    assert tuple(results_root.rglob("*.tmp")) == ()
    if preexisting:
        assert target.read_bytes() == original
    else:
        assert not results_root.exists()


@pytest.mark.parametrize(("launcher", "dataset_attribute"), LAUNCHERS)
@pytest.mark.parametrize("preexisting", (False, True))
def test_unavailable_stub_publication_failure_cannot_report_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    launcher: object,
    dataset_attribute: str,
    preexisting: bool,
) -> None:
    production = cast(_ProductionLauncher, launcher)
    selection = resolve_forecasting_well_selection(
        production.DATASET_CONFIG, "multi_well", None
    )
    dataset = _Dataset(selection)

    def dataset_factory(
        _config_path: str,
        *,
        horizon: int,
        mode: str,
        well_name: object = None,
        filter_shutdowns: bool,
    ) -> _Dataset:
        assert (horizon, mode, well_name, filter_shutdowns) == (
            7,
            "multi_well",
            None,
            False,
        )
        return dataset

    def unavailable(
        _model: str, _horizon: int, *, max_samples: int | None
    ) -> object:
        assert max_samples is None
        raise ImportError("synthetic unavailable foundation model")

    results_root = tmp_path / selection.dataset_name
    artifact = build_forecasting_artifact_contract(selection, 7)
    target = results_root / "timesfm" / artifact.filename
    original = b"existing unavailable artifact\n"
    if preexisting:
        target.parent.mkdir(parents=True)
        _ = target.write_bytes(original)

    real_writer = production.atomic_write_text

    def fail_only_unavailable_stub(
        path: Path,
        text: str,
        *,
        encoding: str = "utf-8",
    ) -> None:
        if path == target:
            raise OSError("selective unavailable-stub publication")
        real_writer(path, text, encoding=encoding)

    monkeypatch.setattr(launcher, dataset_attribute, dataset_factory)
    monkeypatch.setattr(launcher, "_run_fm_multi_well", unavailable)
    monkeypatch.setattr(launcher, "atomic_write_text", fail_only_unavailable_stub)
    monkeypatch.setattr(launcher, "RESULTS_DIR", results_root)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(Path(production.__file__ or "launcher.py")),
            "--models",
            "timesfm",
            "--horizons",
            "7",
            "--modes",
            "multi_well",
            "--results-dir",
            str(results_root),
            "--no-mlflow",
        ],
    )

    with pytest.raises(OSError, match="selective unavailable-stub publication"):
        production.main()

    assert tuple(results_root.rglob("*.tmp")) == ()
    assert tuple(results_root.rglob("summary_production_*.json")) == ()
    if preexisting:
        assert target.read_bytes() == original
    else:
        assert not results_root.exists()
