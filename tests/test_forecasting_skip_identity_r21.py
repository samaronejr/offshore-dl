from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Final, Protocol, cast, final

import pytest
from omegaconf import DictConfig

from offshore_dl.data.feature_schema import FeatureSchemaContractError
from offshore_dl.data.forecasting_split_identity import (
    ContractValue,
    ForecastingSplitIdentity,
)
from offshore_dl.data.preprocessing_schema import validate_preprocessing_config
from offshore_dl.data.forecasting_well_selection import (
    ForecastingWellSelection,
    build_forecasting_artifact_contract,
    resolve_forecasting_well_selection,
)
from offshore_dl.utils.serialization import make_serializable
from scripts import (
    run_production_ganymede,
    run_production_inner_mongolia,
    run_production_spe_berg,
    run_production_volve,
)

LAUNCHERS: Final = (
    (run_production_ganymede, "GanymedeDataset"),
    (run_production_spe_berg, "SPEBergDataset"),
    (run_production_volve, "VolveDataset"),
    (run_production_inner_mongolia, "InnerMongoliaDataset"),
)


class _ProductionLauncher(Protocol):
    DATASET_CONFIG: DictConfig
    __file__: str | None

    def main(self) -> None: ...


def _split(
    selection: ForecastingWellSelection,
    horizon: int,
    preprocessing: str,
) -> ForecastingSplitIdentity:
    return ForecastingSplitIdentity(
        selection.dataset_name,
        selection.selection_fingerprint,
        selection.well_mode,
        selection.selected_wells,
        preprocessing,
        "b" * 64,
        tuple((well, "c" * 64) for well in selection.selected_wells),
        90,
        horizon,
        0,
        False,
    )


def _complete_payload(
    selection: ForecastingWellSelection,
    split: ForecastingSplitIdentity,
    path: Path,
) -> dict[str, ContractValue]:
    artifact = build_forecasting_artifact_contract(selection, 7)
    well_counts: dict[str, ContractValue] = {
        well: 1 for well in selection.selected_wells
    }
    metadata: dict[str, ContractValue] = {
        **selection.metadata(),
        **split.metadata(),
        "well_counts": well_counts,
        "length": len(selection.selected_wells),
    }
    return artifact.complete_result_payload(
        {
            "status": "ok",
            "test_metrics": {"mae": 1.0},
            "n_train": 1,
            "n_test": 1,
            "test_indices": make_serializable([0]),
            "test_predictions": make_serializable([[0.0] * 7]),
            "test_targets": make_serializable([[1.0] * 7]),
            "n_cv_folds": 0,
            "cv_fold_results": [],
            "result_evidence": {"kind": "ensemble_stack", "model_count": 1},
        },
        metadata,
        path,
    )


@pytest.mark.parametrize(("launcher", "dataset_name"), LAUNCHERS)
@pytest.mark.parametrize("stale", (False, True))
def test_each_launcher_compares_skip_against_current_split_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    launcher: object,
    dataset_name: str,
    stale: bool,
) -> None:
    production = cast(_ProductionLauncher, launcher)
    cfg = production.DATASET_CONFIG
    preprocessing = validate_preprocessing_config(cfg)
    policy = preprocessing.forecasting_policy
    assert policy is not None
    well = policy.eligible_wells[0]
    selection = resolve_forecasting_well_selection(cfg, "per_well", well)
    stored_split = _split(selection, 7, "a" * 64)
    current_split = _split(selection, 7, "d" * 64 if stale else "a" * 64)
    artifact = build_forecasting_artifact_contract(selection, 7)
    results_root = tmp_path / selection.dataset_name
    path = results_root / "lstm" / artifact.filename
    path.parent.mkdir(parents=True)
    _ = path.write_text(json.dumps(_complete_payload(selection, stored_split, path)))
    original = path.read_bytes()

    @final
    class CurrentDataset:
        def __init__(
            self,
            _config_path: str,
            *,
            horizon: int,
            mode: str,
            well_name: str | None = None,
            filter_shutdowns: bool,
        ) -> None:
            assert (horizon, mode, well_name, filter_shutdowns) == (
                7,
                "per_well",
                well,
                False,
            )
            self.split_identity: ForecastingSplitIdentity = current_split

    monkeypatch.setattr(launcher, dataset_name, CurrentDataset)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(Path(production.__file__ or "launcher.py")),
            "--models",
            "lstm",
            "--horizons",
            "7",
            "--modes",
            "per_well",
            "--wells",
            well,
            "--results-dir",
            str(results_root),
            "--skip-existing",
        ],
    )

    if stale:
        with pytest.raises(FeatureSchemaContractError):
            production.main()
        assert path.read_bytes() == original
        assert tuple(results_root.rglob("summary_production_*.json")) == ()
    else:
        production.main()
        assert path.read_bytes() == original
