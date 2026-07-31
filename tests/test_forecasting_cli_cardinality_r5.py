from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Final, Literal

import pytest

from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from offshore_dl.run_experiment import main as experiment_main
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_production_r6_support import (
    PRODUCTION_LAUNCHERS,
    ProductionLauncherCase,
)
from tests.forecasting_production_plan_r15_support import (
    assert_plan_collision_before_execution,
    assert_unique_plan_paths,
)
from tests.forecasting_well_selection_r2_support import (
    LAUNCHERS,
    config,
    well_policy,
)

ModeOccurrenceCase = Literal["same"]
INVALID_MODE_OCCURRENCES: Final[
    tuple[tuple[ModeOccurrenceCase, tuple[str, ...]], ...]
] = (("same", ("per_well", "per_well")),)


def _launcher(
    script: str,
    results_dir: Path,
    well: str,
    *extra: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            script,
            "--models",
            "lstm",
            "--horizons",
            "7",
            *extra,
            "--wells",
            well,
            "--results-dir",
            str(results_dir),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=False,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=30,
    )


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
@pytest.mark.parametrize(("_case_name", "modes"), INVALID_MODE_OCCURRENCES)
@pytest.mark.parametrize("dry_run", (False, True))
def test_launchers_reject_lossy_repeated_mode_occurrences_before_io(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
    _case_name: ModeOccurrenceCase,
    modes: tuple[str, ...],
    dry_run: bool,
) -> None:
    eligible, _excluded = well_policy(config(dataset_name))
    result_dir = tmp_path / f"{dataset_name}-{dry_run}-{modes[0]}-{modes[1]}"
    mode_args = tuple(item for mode in modes for item in ("--modes", mode))
    dry_args = ("--dry-run",) if dry_run else ()

    completed = _launcher(script, result_dir, eligible[0], *mode_args, *dry_args)

    combined = completed.stdout + completed.stderr
    assert completed.returncode != 0, combined
    assert "well_selection:" in combined
    assert all(well in combined for well in eligible)
    assert not result_dir.exists()


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
@pytest.mark.parametrize(
    "modes",
    (("multi_well", "per_well"), ("per_well", "multi_well")),
)
def test_launchers_canonicalize_equivalent_distinct_mode_occurrences(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
    modes: tuple[str, str],
) -> None:
    eligible, _excluded = well_policy(config(dataset_name))
    result_dir = tmp_path / dataset_name

    mode_args = tuple(item for mode in modes for item in ("--modes", mode))
    completed = _launcher(script, result_dir, eligible[0], *mode_args, "--dry-run")

    combined = completed.stdout + completed.stderr
    assert completed.returncode == 0, combined
    assert "Total runs: 2" in combined
    assert "multi_well" in combined
    assert "per_well" in combined
    assert f"well={eligible[0]}" in combined
    assert not result_dir.exists()


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
def test_launchers_reject_well_when_only_multi_well_is_requested(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
) -> None:
    eligible, _excluded = well_policy(config(dataset_name))
    result_dir = tmp_path / dataset_name

    completed = _launcher(
        script,
        result_dir,
        eligible[0],
        "--modes",
        "multi_well",
        "--dry-run",
    )

    combined = completed.stdout + completed.stderr
    assert completed.returncode != 0, combined
    assert "well_selection:" in combined
    assert all(well in combined for well in eligible)
    assert not result_dir.exists()


@pytest.mark.parametrize(
    "mode_args",
    (
        ("--mode", "per_well", "--mode", "per_well"),
        ("--mode", "multi_well", "--mode", "per_well"),
        ("--mode", "per_well", "--mode", "multi_well"),
    ),
)
def test_generic_cli_rejects_repeated_mode_occurrences_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    mode_args: tuple[str, ...],
) -> None:
    called: list[bool] = []

    def capture_producer(**_kwargs: object) -> dict[str, object]:
        called.append(True)
        return {}

    monkeypatch.setattr("offshore_dl.run_experiment.run_and_save", capture_producer)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "offshore_dl.run_experiment",
            "--model",
            "random_forest",
            "--dataset",
            "ganymede",
            *mode_args,
            "--well",
            "49/22-Z01Z",
        ],
    )

    with pytest.raises(PreprocessingContractError) as raised:
        experiment_main()

    assert raised.value.code == "well_selection"
    eligible, _excluded = well_policy(config("ganymede"))
    assert all(well in str(raised.value) for well in eligible)
    assert called == []


@pytest.mark.parametrize(
    "dataset_occurrences",
    (
        ("ganymede", "ganymede"),
        ("ganymede", "spe_berg"),
        ("spe_berg", "ganymede"),
    ),
)
def test_generic_cli_rejects_repeated_dataset_occurrences_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    dataset_occurrences: tuple[DatasetName, DatasetName],
) -> None:
    called: list[bool] = []

    def capture_producer(**_kwargs: object) -> dict[str, object]:
        called.append(True)
        return {}

    diagnostic_dataset, final_dataset = dataset_occurrences
    final_eligible, _excluded = well_policy(config(final_dataset))
    dataset_args = tuple(
        item
        for dataset_name in dataset_occurrences
        for item in ("--dataset", dataset_name)
    )
    monkeypatch.setattr("offshore_dl.run_experiment.run_and_save", capture_producer)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "offshore_dl.run_experiment",
            "--model",
            "random_forest",
            *dataset_args,
            "--mode",
            "per_well",
            "--well",
            final_eligible[0],
        ],
    )

    with pytest.raises(PreprocessingContractError) as raised:
        experiment_main()

    assert raised.value.code == "well_selection"
    diagnostic_eligible, _excluded = well_policy(config(diagnostic_dataset))
    assert all(well in str(raised.value) for well in diagnostic_eligible)
    assert called == []


@pytest.mark.parametrize("dry_run", (False, True))
@pytest.mark.parametrize(
    "launcher",
    PRODUCTION_LAUNCHERS,
    ids=tuple(case.dataset_name for case in PRODUCTION_LAUNCHERS),
)
def test_production_plan_rejects_duplicate_final_output_path_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    launcher: ProductionLauncherCase,
    dry_run: bool,
) -> None:
    assert_plan_collision_before_execution(tmp_path, monkeypatch, launcher, dry_run)


@pytest.mark.parametrize(
    "launcher",
    PRODUCTION_LAUNCHERS,
    ids=tuple(case.dataset_name for case in PRODUCTION_LAUNCHERS),
)
def test_production_plan_preserves_unique_model_horizon_well_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    launcher: ProductionLauncherCase,
) -> None:
    assert_unique_plan_paths(tmp_path, monkeypatch, capsys, launcher)
