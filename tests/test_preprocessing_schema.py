from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf

from offshore_dl.data.preprocessing_schema import (
    ImputationBatch,
    ImputationFitSpec,
    PreprocessingContractError,
    build_preprocessing_manifest,
    build_target_observation_metadata,
    fit_train_input_imputer,
    validate_preprocessing_config,
)
from offshore_dl.utils.config import load_merged_config


@pytest.mark.parametrize(
    (
        "dataset_name",
        "target_kind",
        "target_unit",
        "expected_preprocessing_profile_version",
    ),
    [
        ("3w", "classification", None, 2),
        ("ganymede", "physical_quantity", "MMSCF/day", 1),
        ("spe_berg", "physical_quantity", "MMscf/day", 1),
        ("volve", "physical_quantity", "Sm3/day", 1),
        ("inner_mongolia", "physical_quantity", "10^4 m3/day", 1),
    ],
)
def test_checked_in_preprocessing_contracts_are_complete(
    configs_dir: Path,
    dataset_name: str,
    target_kind: str,
    target_unit: str | None,
    expected_preprocessing_profile_version: int,
) -> None:
    # Given: one governed checked-in dataset configuration.
    cfg = load_merged_config(
        configs_dir / "base.yaml",
        configs_dir / "data" / f"{dataset_name}.yaml",
    )

    # When: the complete config is parsed before any data access.
    contract = validate_preprocessing_config(cfg)

    # Then: target identity, unit semantics, and profile versions are explicit.
    assert contract.dataset_name == dataset_name
    assert contract.target.kind.value == target_kind
    assert contract.target.unit == target_unit
    assert contract.preprocessing_schema_version == 1
    assert (
        contract.preprocessing_profile_version
        == expected_preprocessing_profile_version
    )
    assert contract.missingness_profile.version == 1
    if dataset_name == "3w":
        assert "categorical" in contract.target.semantics


@pytest.mark.parametrize(
    ("dataset_name", "field", "wrong_value"),
    [
        ("3w", "unit", "unitless"),
        ("3w", "semantics", "continuous physical regression target"),
        ("3w", "identity", "daily_gas_rate"),
        ("ganymede", "unit", "Sm3/day"),
        ("ganymede", "identity", "gas_volume_mmscf_daily"),
        ("spe_berg", "unit", "MMSCF/day"),
        ("spe_berg", "identity", "allocated_gas_volume_mmscf_daily"),
        ("volve", "unit", "m3/day"),
        ("volve", "identity", "daily_gas_volume_1e4m3"),
        ("inner_mongolia", "unit", "Sm3/day"),
        ("inner_mongolia", "identity", "bore_oil_volume_sm3_daily"),
    ],
)
def test_governed_target_contract_rejects_identity_unit_or_semantic_drift(
    configs_dir: Path,
    dataset_name: str,
    field: str,
    wrong_value: str,
) -> None:
    # Given: a governed config whose declared target identity has drifted.
    cfg = load_merged_config(
        configs_dir / "base.yaml",
        configs_dir / "data" / f"{dataset_name}.yaml",
    )
    cfg.data.preprocessing_contract.target[field] = wrong_value

    # When/Then: the pure config boundary rejects it before any raw I/O.
    with pytest.raises(PreprocessingContractError, match="target"):
        validate_preprocessing_config(cfg)


def test_malformed_contract_fails_before_reader_call(configs_dir: Path) -> None:
    # Given: a full config missing one required raw-target policy field.
    cfg = load_merged_config(
        configs_dir / "base.yaml",
        configs_dir / "data" / "ganymede.yaml",
    )
    del cfg.data.preprocessing_contract.raw_target_policy.observed_mask
    reader_calls = 0

    def load_after_validation() -> None:
        nonlocal reader_calls
        validate_preprocessing_config(cfg)
        reader_calls += 1

    # When: a caller validates before invoking its raw reader.
    with pytest.raises(PreprocessingContractError, match="observed_mask"):
        load_after_validation()

    # Then: validation fails closed before raw I/O can begin.
    assert reader_calls == 0


def _imputation_fixture() -> tuple[ImputationFitSpec, ImputationBatch]:
    values = np.asarray(
        [
            [0.0, np.nan],
            [2.0, np.nan],
            [4.0, np.nan],
            [1000.0, 500.0],
        ],
        dtype=np.float64,
    )
    missing = np.asarray(
        [
            [False, True],
            [False, False],
            [False, True],
            [False, False],
        ],
        dtype=np.bool_,
    )
    absent = np.asarray(
        [
            [False, False],
            [False, True],
            [False, False],
            [False, False],
        ],
        dtype=np.bool_,
    )
    batch = ImputationBatch(values=values, missing_mask=missing, absent_mask=absent)
    spec = ImputationFitSpec(
        batch=batch,
        train_indices=(0, 1, 2),
        feature_names=("measured_flow", "optional_sensor"),
    )
    return spec, batch


def test_train_input_imputation_preserves_three_states_and_fit_scope() -> None:
    # Given: measured zero, present-missing, absent, and held-out sentinels.
    spec, batch = _imputation_fixture()

    # When: finite medians are fit only on explicit training rows.
    imputer = fit_train_input_imputer(spec)
    transformed = imputer.transform(batch)

    # Then: held-out values cannot change medians and states remain distinct.
    assert imputer.channels[0].fill_value == 2.0
    assert transformed.values[0, 0] == 0.0
    assert not transformed.missing_indicators[0, 0]
    assert not transformed.absent_indicators[0, 0]
    assert transformed.missing_indicators[0, 1]
    assert not transformed.absent_indicators[0, 1]
    assert not transformed.missing_indicators[1, 1]
    assert transformed.absent_indicators[1, 1]
    assert imputer.channels[1].fill_value == 0.0
    assert imputer.channels[1].reason == "no_training_observation"
    assert transformed.values[0, 1] == 0.0
    assert transformed.values[1, 1] == 0.0


def test_unmarked_nonfinite_input_is_rejected() -> None:
    # Given: a NaN that has neither a missing nor absent indicator.
    batch = ImputationBatch(
        values=np.asarray([[np.nan]], dtype=np.float64),
        missing_mask=np.asarray([[False]], dtype=np.bool_),
        absent_mask=np.asarray([[False]], dtype=np.bool_),
    )
    spec = ImputationFitSpec(
        batch=batch,
        train_indices=(0,),
        feature_names=("pressure",),
    )

    # When/Then: the typed boundary rejects an unrepresented state.
    with pytest.raises(PreprocessingContractError, match="indicator"):
        fit_train_input_imputer(spec)


def test_target_metadata_and_manifest_are_deterministic_strict_json(
    configs_dir: Path,
) -> None:
    # Given: train-fitted input statistics and targets with two exclusions.
    cfg = load_merged_config(
        configs_dir / "base.yaml",
        configs_dir / "data" / "ganymede.yaml",
    )
    contract = validate_preprocessing_config(cfg)
    spec, _batch = _imputation_fixture()
    imputer = fit_train_input_imputer(spec)
    targets = np.asarray([0.0, np.nan, 3.0, np.inf], dtype=np.float64)

    # When: target metadata and the preprocessing manifest are constructed.
    target_metadata = build_target_observation_metadata(targets)
    first = build_preprocessing_manifest(contract, imputer, target_metadata)
    second = build_preprocessing_manifest(contract, imputer, target_metadata)

    # Then: targets remain unimputed and output is canonical strict JSON.
    assert target_metadata.observed_target_mask == (True, False, True, False)
    assert target_metadata.observed_count == 2
    assert target_metadata.excluded_count == 2
    assert np.isnan(targets[1])
    assert np.isinf(targets[3])
    assert first.canonical_json() == second.canonical_json()
    assert first.manifest_hash == second.manifest_hash
    payload = first.to_payload()
    json.dumps(payload, allow_nan=False, sort_keys=True)
    assert payload["target_exclusion_count"] == 2
    channels = payload["imputation_channels"]
    assert isinstance(channels, list)
    all_missing = channels[1]
    assert isinstance(all_missing, dict)
    assert all_missing["reason"] == "no_training_observation"


def test_contract_parser_rejects_noncausal_or_unbounded_fill(
    configs_dir: Path,
) -> None:
    # Given: copies of a valid config with unsafe fill declarations.
    cfg = load_merged_config(
        configs_dir / "base.yaml",
        configs_dir / "data" / "ganymede.yaml",
    )
    noncausal = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    unbounded = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    assert isinstance(noncausal, DictConfig)
    assert isinstance(unbounded, DictConfig)
    noncausal.data.preprocessing_contract.bounded_causal_fill.causal = False
    unbounded.data.preprocessing_contract.bounded_causal_fill.max_gap = None

    # When/Then: both unsafe variants fail at the pure config boundary.
    with pytest.raises(PreprocessingContractError, match="causal"):
        validate_preprocessing_config(noncausal)
    with pytest.raises(PreprocessingContractError, match="max_gap"):
        validate_preprocessing_config(unbounded)
