from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Final, Never

import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.forecasting_well_selection import (
    ForecastingWellSelection,
    forecasting_well_artifact_stem,
    resolve_forecasting_well_selection,
)
from offshore_dl.data.forecasting_preprocessing_policy import JsonValue
from offshore_dl.data.preprocessing_schema import (
    PreprocessingContractError,
    validate_preprocessing_config,
)
from offshore_dl.run_experiment import main as experiment_main
from tests.forecasting_fixture_files import DatasetName
from tests.forecasting_preprocessing_support import (
    DATASETS,
    MODULE_NAMES,
    SOURCE_A,
    config as preprocessing_config,
    invoke_preprocessor,
)
from tests.forecasting_well_selection_r2_support import (
    config,
    well_policy,
)

UNSAFE_WELL_IDS: Final = (
    "C:\\outside",
    "C:/outside",
    "\\\\server\\share",
    "/absolute",
    "../escape",
    "a/../b",
    "a\\b",
    "a:b",
    "\x00well",
    ".",
    "..",
)


def _configure_population(cfg: DictConfig, well: str) -> None:
    OmegaConf.update(
        cfg,
        "data.preprocessing_contract.well_policy",
        {
            "allowed_modes": ["multi_well", "per_well"],
            "mode": "per_well",
            "eligible_wells": [well],
            "selected_wells": [well],
            "excluded_wells": [],
        },
        merge=False,
    )


def _install_io_tripwire(
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
) -> None:
    def unexpected_io(*_args: str | Path, **_kwargs: str | int | bool | None) -> Never:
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


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("unsafe_well", UNSAFE_WELL_IDS)
def test_runtime_selection_rejects_cross_platform_path_identifiers(
    dataset: DatasetName,
    unsafe_well: str,
) -> None:
    # Given: an unsafe path-shaped identifier and the real eligible population.
    cfg = config(dataset)
    eligible, _excluded = well_policy(cfg)

    # When: the shared runtime selection boundary resolves one exact well.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = resolve_forecasting_well_selection(cfg, "per_well", unsafe_well)

    # Then: the typed diagnostic is deterministic and lists every eligible ID.
    assert raised.value.code == "well_selection"
    assert all(well in str(raised.value) for well in eligible)


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("unsafe_well", UNSAFE_WELL_IDS)
def test_runtime_value_object_rejects_cross_platform_path_identifiers(
    dataset: DatasetName,
    unsafe_well: str,
) -> None:
    # Given: a direct runtime selection carrying a path-shaped identifier.
    # When: the immutable selection value object parses the population.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = ForecastingWellSelection(dataset, "per_well", (unsafe_well,))

    # Then: no unsafe identifier can reach filename/path projection.
    assert raised.value.code == "well_selection"


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("unsafe_well", UNSAFE_WELL_IDS)
def test_direct_preprocessor_rejects_portable_path_hazards_before_io(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
    unsafe_well: str,
) -> None:
    # Given: an unsafe configured population and I/O tripwires at the preprocessor.
    cfg = preprocessing_config(configs_dir, dataset, tmp_path)
    _configure_population(cfg, unsafe_well)
    monkeypatch.setenv("OFFSHORE_DL_SOURCE_COMMIT", SOURCE_A)
    _install_io_tripwire(monkeypatch, dataset)

    # When: the real direct preprocessing entry point parses its config.
    with pytest.raises(PreprocessingContractError) as raised:
        _ = invoke_preprocessor(dataset, cfg)

    # Then: shared well validation fails before raw/output path or reader access.
    assert raised.value.code == "well_selection"
    assert not (tmp_path / "processed").exists()


def test_ganymede_slash_identifier_projects_to_one_portable_root_child(
    configs_dir: Path,
    tmp_path: Path,
) -> None:
    # Given: a legitimate slash-bearing Ganymede identifier.
    cfg = preprocessing_config(configs_dir, "ganymede", tmp_path)
    _configure_population(cfg, "a/b")

    # When: config and artifact projection use the shared boundary.
    contract = validate_preprocessing_config(cfg)
    stem = forecasting_well_artifact_stem("ganymede", "a/b")

    # Then: the identifier remains exact while both platform paths stay in-root.
    assert contract.forecasting_policy is not None
    assert contract.forecasting_policy.selected_wells == ("a/b",)
    assert stem == "a_b"
    filename = f"{stem}.parquet"
    posix_root = PurePosixPath("/processed")
    windows_root = PureWindowsPath("C:/processed")
    assert (posix_root / filename).relative_to(posix_root).parts == (filename,)
    assert (windows_root / filename).relative_to(windows_root).parts == (filename,)


@pytest.mark.parametrize(
    ("mode", "well_args", "accepted"),
    (
        ("per_well", (), False),
        ("per_well", ("--well", "49/22-Z01Z"), True),
        (
            "per_well",
            ("--well", "49/22-Z01Z", "--well", "49/22-Z01Z"),
            False,
        ),
        (
            "per_well",
            ("--well", "49/22-Z01Z", "--well", "49/22-Z02Z"),
            False,
        ),
        ("per_well", ("--well",), False),
        ("multi_well", (), True),
        ("multi_well", ("--well", "49/22-Z01Z"), False),
        (
            "multi_well",
            ("--well", "49/22-Z01Z", "--well", "49/22-Z01Z"),
            False,
        ),
        (
            "multi_well",
            ("--well", "49/22-Z01Z", "--well", "49/22-Z02Z"),
            False,
        ),
        ("multi_well", ("--well",), False),
    ),
)
def test_generic_cli_preserves_exact_well_option_occurrence_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    well_args: tuple[str, ...],
    accepted: bool,
) -> None:
    # Given: every zero/one/repeated/empty occurrence shape at the public CLI.
    captured: dict[str, bool] = {}

    def capture_producer(**_kwargs: JsonValue) -> None:
        captured["called"] = True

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
            "--mode",
            mode,
            *well_args,
            "--output-dir",
            str(tmp_path / "results"),
        ],
    )

    # When: argparse and shared selection validation dispatch the request.
    if accepted:
        experiment_main()
    else:
        with pytest.raises(PreprocessingContractError) as raised:
            experiment_main()
        assert raised.value.code == "well_selection"
        eligible, _excluded = well_policy(config("ganymede"))
        assert all(well in str(raised.value) for well in eligible)

    # Then: exactly the valid zero/one occurrence forms reach the producer.
    assert captured.get("called", False) is accepted
    assert not (tmp_path / "results").exists()
