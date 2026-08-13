from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Never, TypeAlias

import pytest

from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingArtifactContract,
)
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from scripts import run_production_ganymede
from scripts import run_production_inner_mongolia
from scripts import run_production_spe_berg
from scripts import run_production_volve
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_well_selection_r2_support import config, well_policy

DuplicateArtifactCase: TypeAlias = Literal[
    "well_mode",
    "selected_wells",
    "split_fingerprint",
    "well",
    "output_path",
    "campaign_selected_wells",
    "unrelated",
]
DUPLICATE_ARTIFACT_CASES: Final[tuple[DuplicateArtifactCase, ...]] = (
    "well_mode",
    "selected_wells",
    "split_fingerprint",
    "well",
    "output_path",
    "campaign_selected_wells",
    "unrelated",
)
CONTRACT_MISMATCH_FIELDS: Final[tuple[str, ...]] = (
    "dataset_well_mode_selected_wells",
    "split_fingerprint",
    "well_counts_length",
    "filename",
)


@dataclass(frozen=True, slots=True)
class ProductionLauncherCase:
    dataset_name: DatasetName
    module_name: str
    script: str
    main: Callable[[], None]


PRODUCTION_LAUNCHERS: Final[tuple[ProductionLauncherCase, ...]] = (
    ProductionLauncherCase(
        "ganymede",
        "scripts.run_production_ganymede",
        "scripts/run_production_ganymede.py",
        run_production_ganymede.main,
    ),
    ProductionLauncherCase(
        "spe_berg",
        "scripts.run_production_spe_berg",
        "scripts/run_production_spe_berg.py",
        run_production_spe_berg.main,
    ),
    ProductionLauncherCase(
        "volve",
        "scripts.run_production_volve",
        "scripts/run_production_volve.py",
        run_production_volve.main,
    ),
    ProductionLauncherCase(
        "inner_mongolia",
        "scripts.run_production_inner_mongolia",
        "scripts/run_production_inner_mongolia.py",
        run_production_inner_mongolia.main,
    ),
)


@dataclass(frozen=True, slots=True)
class ContractFailureCase:
    launcher: ProductionLauncherCase
    mismatch_field: str


CONTRACT_FAILURE_CASES: Final[tuple[ContractFailureCase, ...]] = tuple(
    ContractFailureCase(launcher, field)
    for launcher in PRODUCTION_LAUNCHERS
    for field in CONTRACT_MISMATCH_FIELDS
)
CONTRACT_FAILURE_IDS: Final[tuple[str, ...]] = tuple(
    f"{case.launcher.dataset_name}-{case.mismatch_field}"
    for case in CONTRACT_FAILURE_CASES
)


def duplicate_artifact_bytes(
    contract: ForecastingArtifactContract,
    output_path: Path,
    case_name: DuplicateArtifactCase,
) -> bytes:
    split_contract: dict[str, ContractValue] = {
        "dataset_name": contract.selection.dataset_name,
        "selection_fingerprint": contract.selection.selection_fingerprint,
        "horizon": contract.horizon,
        "data_fingerprint": "a" * 64,
        "preprocessing_fingerprint": "b" * 64,
    }
    split_fingerprint = hashlib.sha256(
        json.dumps(split_contract, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()
    metadata = contract.metadata(
        {
            **split_contract,
            "split_contract": split_contract,
            "split_fingerprint": split_fingerprint,
        }
    )
    members: list[str] = []
    stale_values = {
        "well_mode": "multi_well",
        "selected_wells": ["stale-well"],
        "split_fingerprint": "stale-fingerprint",
    }
    for name in ("well_mode", "selected_wells", "split_fingerprint"):
        if case_name == name:
            members.append(f"{json.dumps(name)}:{json.dumps(stale_values[name])}")
        members.append(f"{json.dumps(name)}:{json.dumps(metadata[name])}")
    selected_well = contract.selection.selected_wells[0]
    if case_name == "well":
        members.extend(('"well":"stale-well"', f'"well":{json.dumps(selected_well)}'))
    if case_name == "output_path":
        members.extend(
            ('"output_path":"stale.json"', f'"output_path":{json.dumps(str(output_path))}')
        )
    if case_name == "campaign_selected_wells":
        campaign_members = [
            f'"well_mode":{json.dumps(metadata["well_mode"])}',
            '"selected_wells":["stale-well"]',
            f'"selected_wells":{json.dumps(metadata["selected_wells"])}',
            f'"split_fingerprint":{json.dumps(metadata["split_fingerprint"])}',
        ]
        members.append(f'"campaign":{{{",".join(campaign_members)}}}')
    if case_name == "unrelated":
        members.extend(('"aggregate":1', '"aggregate":2'))
    return f'{{{",".join(members)}}}'.encode()


def production_argv(
    case: ProductionLauncherCase,
    output_root: Path,
    selected_well: str,
    *,
    models: Sequence[str] = ("lstm",),
    horizons: Sequence[int] = (7,),
    modes: Sequence[str] = ("per_well",),
    dry_run: bool = False,
) -> list[str]:
    argv = [
        case.script,
        "--models",
        *models,
        "--horizons",
        *(str(horizon) for horizon in horizons),
    ]
    for mode in modes:
        argv.extend(("--modes", mode))
    argv.extend(("--wells", selected_well, "--results-dir", str(output_root)))
    if dry_run:
        argv.append("--dry-run")
    return argv


def disable_production_seed(
    monkeypatch: pytest.MonkeyPatch,
    case: ProductionLauncherCase,
) -> None:
    def ignore_seed(_seed: int) -> None:
        return None

    monkeypatch.setattr(f"{case.module_name}.set_global_seed", ignore_seed)


def install_production_run_failure(
    monkeypatch: pytest.MonkeyPatch,
    case: ProductionLauncherCase,
    failure: Exception,
) -> None:
    def fail_run(*_args: object, **_kwargs: object) -> Never:
        raise failure

    monkeypatch.setattr(f"{case.module_name}._run_trained_model", fail_run)


def assert_contract_failure_escapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: ProductionLauncherCase,
    mismatch_field: str,
) -> None:
    eligible, _excluded = well_policy(config(case.dataset_name))
    output_root = tmp_path / case.dataset_name / mismatch_field
    failure = PreprocessingContractError(
        "well_selection_mismatch",
        f"{case.dataset_name}.{mismatch_field}",
        "injected producer mismatch",
    )
    disable_production_seed(monkeypatch, case)
    install_production_run_failure(monkeypatch, case, failure)
    monkeypatch.setattr(
        sys,
        "argv",
        production_argv(case, output_root, eligible[0]),
    )

    with pytest.raises(PreprocessingContractError) as raised:
        case.main()

    captured = capsys.readouterr()
    assert raised.value is failure
    assert "COMPLETE" not in captured.out + captured.err
    assert not output_root.exists()
