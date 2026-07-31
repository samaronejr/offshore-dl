from __future__ import annotations

import sys
from pathlib import Path

import pytest

from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from tests.forecasting_well_selection_r2_support import config, well_policy
from tests.forecasting_production_r6_support import (
    ProductionLauncherCase,
    disable_production_seed,
    install_production_run_failure,
    production_argv,
)


def assert_plan_collision_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: ProductionLauncherCase,
    dry_run: bool,
) -> None:
    eligible, _excluded = well_policy(config(case.dataset_name))
    output_root = tmp_path / case.dataset_name / str(dry_run)
    disable_production_seed(monkeypatch, case)
    install_production_run_failure(
        monkeypatch, case, AssertionError("production execution reached")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        production_argv(
            case,
            output_root,
            eligible[0],
            models=("lstm", "lstm"),
            horizons=(7, 7),
            dry_run=dry_run,
        ),
    )

    with pytest.raises(PreprocessingContractError) as raised:
        case.main()

    assert raised.value.code == "well_selection"
    assert "final output collision" in raised.value.detail
    assert eligible[0] in raised.value.detail
    assert not output_root.exists()


def assert_unique_plan_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: ProductionLauncherCase,
) -> None:
    eligible, _excluded = well_policy(config(case.dataset_name))
    output_root = tmp_path / case.dataset_name
    disable_production_seed(monkeypatch, case)
    monkeypatch.setattr(
        sys,
        "argv",
        production_argv(
            case,
            output_root,
            eligible[0],
            models=("lstm", "deeponet"),
            horizons=(7, 14),
            modes=("multi_well", "per_well"),
            dry_run=True,
        ),
    )

    case.main()

    assert "Total runs: 8" in capsys.readouterr().out
    assert not output_root.exists()
