from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Literal, Never, TypeAlias

import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.forecasting_launcher_selection import (
    validate_existing_forecasting_artifact,
)
from offshore_dl.data.forecasting_well_selection import (
    ContractValue,
    ForecastingWellSelection,
    build_forecasting_artifact_contract,
    resolve_forecasting_well_selection,
)
from offshore_dl.data.preprocessing_schema import PreprocessingContractError
from offshore_dl.data.forecasting_split_identity import ForecastingSplitIdentity
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_preprocessing_support import (
    MODULE_NAMES,
    SOURCE_A,
    config as preprocessing_config,
    invoke_preprocessor,
)
from tests.forecasting_well_selection_r2_support import (
    LAUNCHERS,
    config,
    run_launcher,
    well_policy,
)

LauncherRequest: TypeAlias = Literal["multiple", "explicit_empty"]
ArtifactMutation: TypeAlias = Literal[
    "malformed_campaign",
    "stale_campaign_selection",
    "stale_output_path",
    "stale_well",
]


@pytest.mark.parametrize(("dataset_name", "script"), LAUNCHERS)
@pytest.mark.parametrize("request_kind", ("multiple", "explicit_empty"))
@pytest.mark.parametrize("dry_run", (False, True))
def test_launcher_rejects_non_singular_per_well_request_before_output(
    tmp_path: Path,
    dataset_name: DatasetName,
    script: str,
    request_kind: LauncherRequest,
    dry_run: bool,
) -> None:
    # Given: a public per-well CLI request that does not name exactly one well.
    cfg = config(dataset_name)
    eligible, _excluded = well_policy(cfg)
    wells = eligible[:2] if request_kind == "multiple" else ()
    result_dir = tmp_path / f"{dataset_name}-{request_kind}-{dry_run}"
    extra = ("--dry-run",) if dry_run else ()

    # When: the real launcher parses the request in normal or dry-run mode.
    completed = run_launcher(script, result_dir, wells, *extra)

    # Then: the shared typed boundary lists eligible IDs before any output.
    combined = completed.stdout + completed.stderr
    assert completed.returncode != 0, combined
    assert "well_selection:" in combined
    assert all(well in combined for well in eligible)
    assert not result_dir.exists()


def _set_well_policy(
    cfg: DictConfig,
    *,
    mode: str,
    eligible: list[str],
    selected: list[str],
) -> None:
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy",
        {
            "allowed_modes": ["multi_well", "per_well"],
            "mode": mode,
            "eligible_wells": eligible,
            "selected_wells": selected,
            "excluded_wells": [],
        },
        merge=False,
    )


def _install_preprocessor_io_tripwires(
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
) -> tuple[list[str], list[str]]:
    real_path = Path
    path_calls: list[str] = []
    reader_calls: list[str] = []

    def tracked_path(value: str | Path) -> Path:
        path_calls.append(str(value))
        return real_path(value)

    def unexpected_reader(*_args: object, **_kwargs: object) -> Never:
        reader_calls.append("called")
        raise AssertionError("preprocessor performed I/O before well validation")

    module_name = MODULE_NAMES[dataset]
    monkeypatch.setattr(f"{module_name}.Path", tracked_path)
    monkeypatch.setattr(f"{module_name}.pd.read_csv", unexpected_reader)
    monkeypatch.setattr(f"{module_name}.pd.read_excel", unexpected_reader)
    for reader_name in {
        "ganymede": (),
        "spe_berg": ("_read_production_data", "_read_static_features"),
        "volve": (),
        "inner_mongolia": ("_read_production_sheet", "_read_liquid_level_sheet"),
    }[dataset]:
        monkeypatch.setattr(f"{module_name}.{reader_name}", unexpected_reader)
    return path_calls, reader_calls


@pytest.mark.parametrize(
    "dataset",
    ("ganymede", "spe_berg", "volve", "inner_mongolia"),
)
def test_direct_preprocessor_rejects_traversal_well_before_any_io(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
) -> None:
    # Given: a direct preprocessing config whose only well traverses a path.
    cfg = preprocessing_config(configs_dir, dataset, tmp_path)
    _set_well_policy(
        cfg,
        mode="per_well",
        eligible=["../escape"],
        selected=["../escape"],
    )
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", SOURCE_A)
    path_calls, reader_calls = _install_preprocessor_io_tripwires(monkeypatch, dataset)

    # When: the real public preprocessor is invoked.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = invoke_preprocessor(dataset, cfg)

    # Then: shared well-selection validation precedes path construction and I/O.
    assert raised.value.code == "well_selection"
    assert path_calls == []
    assert reader_calls == []
    assert not (tmp_path / "processed").exists()


def test_ganymede_preprocessor_rejects_non_injective_well_projection_before_io(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: distinct well IDs would both project to a_b.parquet.
    cfg = preprocessing_config(configs_dir, "ganymede", tmp_path)
    _set_well_policy(
        cfg,
        mode="multi_well",
        eligible=["a/b", "a_b"],
        selected=["a/b", "a_b"],
    )
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", SOURCE_A)
    path_calls, reader_calls = _install_preprocessor_io_tripwires(
        monkeypatch, "ganymede"
    )

    # When: the real Ganymede preprocessor parses the configured population.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = invoke_preprocessor("ganymede", cfg)

    # Then: ambiguous sanitization is rejected before path or output I/O.
    assert raised.value.code == "well_selection"
    assert path_calls == []
    assert reader_calls == []
    assert not (tmp_path / "processed").exists()


def test_volve_preprocessor_rejects_ambiguous_sanitized_identifiers_before_io(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: distinct IDs would collapse under Volve's former space sanitizer.
    cfg = preprocessing_config(configs_dir, "volve", tmp_path)
    _set_well_policy(
        cfg,
        mode="multi_well",
        eligible=["a b", "a_b"],
        selected=["a b", "a_b"],
    )
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", SOURCE_A)
    path_calls, reader_calls = _install_preprocessor_io_tripwires(monkeypatch, "volve")

    # When: the real preprocessor parses the configured population.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = invoke_preprocessor("volve", cfg)

    # Then: ambiguous sanitization is rejected before path or output I/O.
    assert raised.value.code == "well_selection"
    assert path_calls == []
    assert reader_calls == []
    assert not (tmp_path / "processed").exists()


@pytest.mark.parametrize(("dataset_name", "_script"), LAUNCHERS)
@pytest.mark.parametrize(
    "mutation",
    (
        "malformed_campaign",
        "stale_campaign_selection",
        "stale_output_path",
        "stale_well",
    ),
)
def test_existing_artifact_rejects_each_contradictory_selection_observable(
    tmp_path: Path,
    dataset_name: DatasetName,
    _script: str,
    mutation: ArtifactMutation,
) -> None:
    # Given: an exact artifact path whose payload has one contradictory observer.
    cfg = config(dataset_name)
    eligible, _excluded = well_policy(cfg)
    selection = resolve_forecasting_well_selection(cfg, "per_well", eligible[0])
    contract = build_forecasting_artifact_contract(selection, 7)
    artifact_path = tmp_path / dataset_name / contract.filename
    artifact_path.parent.mkdir(parents=True)
    payload: dict[str, ContractValue] = {**contract.metadata()}
    match mutation:
        case "malformed_campaign":
            payload["campaign"] = "not-a-mapping"
        case "stale_campaign_selection":
            payload["campaign"] = {
                **contract.metadata(),
                "selected_wells": [eligible[1]],
            }
        case "stale_output_path":
            payload["output_path"] = str(
                artifact_path.with_name(f"stale-{contract.filename}")
            )
        case "stale_well":
            payload["well"] = eligible[1]
    original = json.dumps(payload, sort_keys=True)
    _ = artifact_path.write_text(original)

    # When: the public skip-existing validator inspects the payload.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = validate_existing_forecasting_artifact(
            artifact_path, contract, _unreachable_current_identity
        )

    # Then: no duplicate observable can contradict the expected selection.
    assert raised.value.code == "well_selection_mismatch"
    assert artifact_path.read_text() == original


def test_forecasting_well_selection_rejects_illegal_mode_during_construction() -> None:
    # Given: a valid selection whose replacement carries an unrecognized mode.
    valid = ForecastingWellSelection("ganymede", "per_well", ("49/22-Z01Z",))

    # When: dataclass construction reaches __post_init__ with that runtime value.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = replace(valid, **{"well_mode": "cross_field"})

    # Then: no illegal mode can reach filename-token dispatch.
    assert raised.value.code == "well_selection"


def _unreachable_current_identity() -> ForecastingSplitIdentity:
    pytest.fail("contradictory artifact must reject before current split discovery")
