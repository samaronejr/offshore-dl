from __future__ import annotations

import sys
from pathlib import Path

import pytest

from offshore_dl.evaluation.scalar_metric import parse_json_value
from tests.forecasting_production_r6_support import (
    PRODUCTION_LAUNCHERS,
    ProductionLauncherCase,
    disable_production_seed,
    install_production_run_failure,
    production_argv,
)
from tests.forecasting_well_selection_r2_support import config, well_policy


@pytest.mark.parametrize(
    "launcher",
    PRODUCTION_LAUNCHERS,
    ids=tuple(case.dataset_name for case in PRODUCTION_LAUNCHERS),
)
def test_production_ordinary_runtime_failure_remains_recoverable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    launcher: ProductionLauncherCase,
) -> None:
    eligible, _excluded = well_policy(config(launcher.dataset_name))
    output_root = tmp_path / launcher.dataset_name
    disable_production_seed(monkeypatch, launcher)
    install_production_run_failure(
        monkeypatch, launcher, RuntimeError("recoverable training failure")
    )
    monkeypatch.setattr(
        sys, "argv", production_argv(launcher, output_root, eligible[0])
    )

    launcher.main()

    summary = output_root / "lstm" / f"summary_production_{launcher.dataset_name}.json"
    payload = parse_json_value(summary.read_text())
    assert isinstance(payload, list) and len(payload) == 1
    status = payload[0]
    assert isinstance(status, dict) and status.get("status") == "error"
    assert "COMPLETE" in capsys.readouterr().out
