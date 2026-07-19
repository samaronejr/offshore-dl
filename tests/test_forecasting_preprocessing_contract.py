from __future__ import annotations

import copy
from collections.abc import Iterator
from pathlib import Path
from typing import Literal, Never, TypeAlias

import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.preprocessing_schema import (
    PreprocessingContractError,
    validate_preprocessing_config,
)
from offshore_dl.data.forecasting_preprocessing_policy import JsonObject
from tests.forecasting_preprocessing_support import (
    DATASETS,
    MODULE_NAMES,
    SOURCE_B,
    assert_manifest_matches_output,
    config,
    invoke_preprocessor,
    manifest_hash,
    run_synthetic,
)
from tests.forecasting_fixture_files import DatasetName, inspect_manifest

InvalidMutation: TypeAlias = Literal[
    "required_field",
    "unknown_mode",
    "unknown_well",
    "noncausal_fill",
    "malformed_profile",
]
IdentityMutation: TypeAlias = Literal["input", "config", "source"]


def _required_paths(node: JsonObject, prefix: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    for key, value in node.items():
        path = (*prefix, str(key))
        if isinstance(value, dict):
            yield from _required_paths(value, path)
        else:
            yield path


def _delete_path(node: JsonObject, path: tuple[str, ...]) -> None:
    parent = node
    for key in path[:-1]:
        child = parent[key]
        assert isinstance(child, dict)
        parent = child
    del parent[path[-1]]


def _config_with_contract(cfg: DictConfig, node: JsonObject) -> DictConfig:
    value = copy.deepcopy(cfg)
    OmegaConf.update(value, "data.preprocessing_contract", node, merge=False)
    return value


@pytest.mark.parametrize("dataset", DATASETS)
def test_checked_in_forecasting_configs_declare_every_todo13_decision(
    configs_dir: Path,
    dataset: DatasetName,
) -> None:
    # Given: one fully merged checked-in forecasting config.
    cfg = config(configs_dir, dataset, Path("fixture-root"))

    # When: the shared boundary parses the normalized Todo 13 policy.
    contract = validate_preprocessing_config(cfg)

    # Then: transforms, log policy, input identity, and well selection are explicit.
    assert contract.forecasting_policy is not None
    policy = contract.forecasting_policy
    assert policy.ema_windows
    assert policy.ema_columns
    assert policy.ema_adjust is False
    assert policy.rate_of_change_periods == 1
    assert policy.separate_log1p_epsilon > 0.0
    assert policy.mode in policy.allowed_modes
    assert policy.selected_wells
    assert set(policy.selected_wells) <= set(policy.eligible_wells)
    assert policy.input_format in {"csv", "xlsx"}
    assert policy.input_logical_identity_template


@pytest.mark.parametrize("dataset", DATASETS)
def test_every_declared_preprocessing_field_is_required(
    configs_dir: Path,
    dataset: DatasetName,
) -> None:
    # Given: every declared leaf in one normalized forecasting contract.
    original = config(configs_dir, dataset, Path("fixture-root"))
    original_node = validate_preprocessing_config(original).preprocessing_node
    paths = tuple(_required_paths(original_node))
    accepted: list[str] = []

    # When: each field is independently deleted and parsed at the shared boundary.
    for path in paths:
        node = copy.deepcopy(original_node)
        _delete_path(node, path)
        cfg = _config_with_contract(original, node)
        try:
            _ = validate_preprocessing_config(cfg)
        except PreprocessingContractError:
            continue
        accepted.append(".".join(path))

    # Then: no content-inferred default can replace an omitted declaration.
    assert accepted == []


def _make_invalid(
    cfg: DictConfig,
    mutation: InvalidMutation,
) -> tuple[DictConfig, str, str]:
    node = copy.deepcopy(validate_preprocessing_config(cfg).preprocessing_node)
    match mutation:
        case "required_field":
            target = node["target"]
            assert isinstance(target, dict)
            del target["unit"]
            return _config_with_contract(cfg, node), "fields", "target"
        case "unknown_mode":
            wells = node["well_policy"]
            assert isinstance(wells, dict)
            wells["mode"] = "cross_field"
            return _config_with_contract(cfg, node), "unknown_mode", "well_policy.mode"
        case "unknown_well":
            wells = node["well_policy"]
            assert isinstance(wells, dict)
            wells["selected_wells"] = ["unknown-well"]
            return _config_with_contract(cfg, node), "unknown_well", "well_policy.selected_wells"
        case "noncausal_fill":
            fill = node["bounded_causal_fill"]
            assert isinstance(fill, dict)
            fill["causal"] = False
            return _config_with_contract(cfg, node), "invalid_policy", "bounded_causal_fill.causal"
        case "malformed_profile":
            profile = node["missingness_profile"]
            assert isinstance(profile, dict)
            profile["name"] = ""
            return _config_with_contract(cfg, node), "invalid_text", "missingness_profile.name"


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize(
    "mutation",
    ("required_field", "unknown_mode", "unknown_well", "noncausal_fill", "malformed_profile"),
)
def test_each_preprocessor_rejects_invalid_config_before_any_io_or_mutation(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
    mutation: InvalidMutation,
) -> None:
    # Given: a malformed merged config and instrumented path/reader boundaries.
    original = config(configs_dir, dataset, tmp_path)
    cfg, expected_code, expected_field = _make_invalid(original, mutation)
    real_path = Path
    path_calls: list[str] = []
    reader_calls: list[str] = []

    def tracked_path(value: str | Path) -> Path:
        path_calls.append(str(value))
        return real_path(value)

    def tracked_reader(*_args: object, **_kwargs: object) -> Never:
        reader_calls.append("called")
        raise AssertionError("raw reader called before preprocessing config validation")

    module_name = MODULE_NAMES[dataset]
    monkeypatch.setattr(f"{module_name}.Path", tracked_path)
    monkeypatch.setattr(f"{module_name}.pd.read_csv", tracked_reader)
    monkeypatch.setattr(f"{module_name}.pd.read_excel", tracked_reader)
    reader_names = {
        "ganymede": (),
        "spe_berg": ("_read_production_data", "_read_static_features"),
        "volve": (),
        "inner_mongolia": ("_read_production_sheet", "_read_liquid_level_sheet"),
    }[dataset]
    for reader_name in reader_names:
        monkeypatch.setattr(f"{module_name}.{reader_name}", tracked_reader)

    # When: the public preprocessor is invoked.
    with pytest.raises(PreprocessingContractError) as caught:
        _ = invoke_preprocessor(dataset, cfg)

    # Then: the deterministic boundary error precedes path resolution and output.
    assert caught.value.code == expected_code
    assert caught.value.field == expected_field
    assert path_calls == []
    assert reader_calls == []
    assert not (tmp_path / "processed").exists()


@pytest.mark.parametrize("dataset", DATASETS)
def test_preprocessor_manifest_is_byte_stable_across_distinct_temp_parents(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: DatasetName,
) -> None:
    # Given: byte-identical logical inputs, config decisions, and source identity.
    first_parent = tmp_path / "one"
    first, input_bytes = run_synthetic(configs_dir, first_parent, monkeypatch, dataset)
    second, _ = run_synthetic(configs_dir, tmp_path / "two", monkeypatch, dataset)

    # When: both preprocessing runs emit their canonical manifests.
    first_payload = assert_manifest_matches_output(
        first,
        input_bytes,
        configs_dir,
        first_parent,
        dataset,
    )
    second_payload = inspect_manifest(second)

    # Then: bytes and hashes are host-path independent and describe real outputs.
    assert first == second
    assert manifest_hash(first) == manifest_hash(second)
    assert first_payload.ordered_feature_schema_hash == second_payload.ordered_feature_schema_hash


@pytest.mark.parametrize("mutation", ("input", "config", "source"))
def test_manifest_digest_changes_for_each_identity_mutation_without_stale_reuse(
    configs_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: IdentityMutation,
) -> None:
    # Given: one canonical Ganymede preprocessing run.
    parent = tmp_path / mutation
    baseline, _ = run_synthetic(configs_dir, parent, monkeypatch, "ganymede")

    # When: exactly one input, config, or source identity is changed on rerun.
    match mutation:
        case "input":
            changed, _ = run_synthetic(
                configs_dir,
                parent,
                monkeypatch,
                "ganymede",
                input_suffix=b"\n",
            )
        case "config":
            changed, _ = run_synthetic(
                configs_dir,
                parent,
                monkeypatch,
                "ganymede",
                max_gap=6,
            )
        case "source":
            changed, _ = run_synthetic(
                configs_dir,
                parent,
                monkeypatch,
                "ganymede",
                source_commit=SOURCE_B,
            )

    # Then: the overwritten manifest cannot reuse stale identity.
    assert manifest_hash(changed) != manifest_hash(baseline)
