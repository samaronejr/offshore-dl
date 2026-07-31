from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Final, Literal, Never, TypeAlias

import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from tests.forecasting_fixture_files import DatasetName
from tests import forecasting_production_r6_support as r6_support
from tests.forecasting_preprocessing_support import (
    DATASETS,
    MODULE_NAMES,
    SOURCE_A,
    config as preprocessing_config,
    invoke_preprocessor,
)
from tests.forecasting_well_selection_r2_support import (
    LAUNCHERS,
    config,
    well_policy,
)

OccurrenceCase: TypeAlias = Literal[
    "same",
    "distinct",
    "empty",
    "invalid_valid",
    "valid_invalid",
    "empty_valid",
    "valid_empty",
]
OCCURRENCE_CASES: Final[tuple[OccurrenceCase, ...]] = (
    "same",
    "distinct",
    "empty",
    "invalid_valid",
    "valid_invalid",
    "empty_valid",
    "valid_empty",
)
PORTABLE_UNSAFE_WELLS: Final[tuple[str, ...]] = (
    "CON",
    "con.txt",
    "CON .txt",
    "ＣＯＮ.txt",
    "PRN",
    "AUX",
    "NUL.log",
    "COM1",
    "com9.txt",
    "LPT1",
    "lpt9.log",
    "bad<well",
    "bad>well",
    'bad"well',
    "bad|well",
    "bad?well",
    "bad*well",
    "control\x01well",
    "trailing.",
    "trailing ",
)
PORTABLE_COLLISIONS: Final[tuple[tuple[str, str], ...]] = (
    ("CaseWell", "casewell"),
    ("Straße", "STRASSE"),
    ("KWell", "Kwell"),
)


def _occurrences(
    case_name: OccurrenceCase,
    eligible: tuple[str, ...],
) -> tuple[tuple[str, ...], ...]:
    valid = eligible[0]
    invalid = "NOT_A_CONFIGURED_WELL"
    match case_name:
        case "same":
            return ((valid,), (valid,))
        case "distinct":
            return ((valid,), (eligible[1],))
        case "empty":
            return ((),)
        case "invalid_valid":
            return ((invalid,), (valid,))
        case "valid_invalid":
            return ((valid,), (invalid,))
        case "empty_valid":
            return ((), (valid,))
        case "valid_empty":
            return ((valid,), ())


def _run_launcher_occurrences(
    script: str,
    results_dir: Path,
    occurrences: tuple[tuple[str, ...], ...],
    *,
    dry_run: bool,
) -> subprocess.CompletedProcess[str]:
    command = [
        sys.executable,
        script,
        "--models",
        "lstm",
        "--horizons",
        "7",
        "--modes",
        "per_well",
    ]
    for occurrence in occurrences:
        command.extend(("--wells", *occurrence))
    command.extend(("--results-dir", str(results_dir)))
    if dry_run:
        command.append("--dry-run")
    return subprocess.run(
        command,
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        check=False,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        timeout=30,
    )


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
@pytest.mark.parametrize("case_name", OCCURRENCE_CASES)
@pytest.mark.parametrize("dry_run", (False, True))
def test_launcher_rejects_every_non_singular_wells_occurrence_shape_before_io(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
    case_name: OccurrenceCase,
    dry_run: bool,
) -> None:
    cfg = config(dataset_name)
    eligible, _excluded = well_policy(cfg)
    result_dir = tmp_path / f"{dataset_name}-{case_name}-{dry_run}"

    completed = _run_launcher_occurrences(
        script,
        result_dir,
        _occurrences(case_name, eligible),
        dry_run=dry_run,
    )

    combined = completed.stdout + completed.stderr
    assert completed.returncode != 0, combined
    assert "well_selection:" in combined
    assert all(well in combined for well in eligible)
    assert not result_dir.exists()


def _configure_population(cfg: DictConfig, wells: tuple[str, ...]) -> None:
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy",
        {
            "allowed_modes": ["multi_well", "per_well"],
            "mode": "multi_well",
            "eligible_wells": list(wells),
            "selected_wells": list(wells),
            "excluded_wells": [],
        },
        merge=False,
    )


def _install_io_tripwire(
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
) -> None:
    def unexpected_io(
        *_args: str | Path,
        **_kwargs: str | int | bool | None,
    ) -> Never:
        raise AssertionError("preprocessor performed I/O before well validation")

    module_name = MODULE_NAMES[dataset]
    monkeypatch.setattr(f"{module_name}.Path", unexpected_io)
    monkeypatch.setattr(f"{module_name}.pd.read_csv", unexpected_io)
    monkeypatch.setattr(f"{module_name}.pd.read_excel", unexpected_io)
    for reader_name in {
        "ganymede": (),
        "spe_berg": ("_read_production_data", "_read_static_features"),
        "volve": (),
        "inner_mongolia": ("_read_production_sheet", "_read_liquid_level_sheet"),
    }[dataset]:
        monkeypatch.setattr(f"{module_name}.{reader_name}", unexpected_io)


def _assert_preprocessor_rejects_before_io(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
    wells: tuple[str, ...],
) -> None:
    cfg = preprocessing_config(configs_dir, dataset, tmp_path)
    _configure_population(cfg, wells)
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", SOURCE_A)
    _install_io_tripwire(monkeypatch, dataset)

    with pytest.raises(PreprocessingContractError) as raised:
        _ = invoke_preprocessor(dataset, cfg)

    assert raised.value.code == "well_selection"
    assert not (tmp_path / "processed").exists()


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("unsafe_well", PORTABLE_UNSAFE_WELLS)
def test_preprocessors_reject_nonportable_final_artifact_names_before_io(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
    unsafe_well: str,
) -> None:
    _assert_preprocessor_rejects_before_io(
        configs_dir,
        tmp_path,
        monkeypatch,
        dataset,
        (unsafe_well,),
    )


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("aliases", PORTABLE_COLLISIONS)
def test_preprocessors_reject_windows_normalized_filename_aliases_before_io(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
    aliases: tuple[str, str],
) -> None:
    _assert_preprocessor_rejects_before_io(
        configs_dir,
        tmp_path,
        monkeypatch,
        dataset,
        aliases,
    )


@pytest.mark.parametrize("dataset", ("spe_berg", "volve", "inner_mongolia"))
def test_non_ganymede_preprocessors_reject_slash_identifiers_before_io(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
) -> None:
    _assert_preprocessor_rejects_before_io(
        configs_dir,
        tmp_path,
        monkeypatch,
        dataset,
        ("a/b",),
    )


@pytest.mark.parametrize(
    "case", r6_support.CONTRACT_FAILURE_CASES, ids=r6_support.CONTRACT_FAILURE_IDS
)
def test_production_contract_failure_escapes_run_handler_without_summary_or_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: r6_support.ContractFailureCase,
) -> None:
    r6_support.assert_contract_failure_escapes(
        tmp_path, monkeypatch, capsys, case.launcher, case.mismatch_field
    )
