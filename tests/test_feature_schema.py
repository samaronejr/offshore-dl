from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields, replace
from pathlib import Path
from typing import Literal, NamedTuple, TypeAlias, assert_never

import pytest
import torch

from offshore_dl.data.feature_schema import (
    CheckpointMetadata,
    FeatureSchemaContractError,
    FeatureSchemaSpec,
    build_feature_schema,
)
from offshore_dl.training.trainer import Trainer


def _schema_spec() -> FeatureSchemaSpec:
    return FeatureSchemaSpec(
        base_feature_names=("pressure", "flow"), missing_indicator_features=("pressure", "flow"), absent_indicator_features=("pressure", "flow"),
        target_identity="daily_gas_rate", target_unit="MMSCF/day", preprocessing_schema_version=1,
        preprocessing_profile="daily_causal", preprocessing_profile_version=1,
        missingness_profile="forecasting_absent_missing", missingness_profile_version=1,
        imputation_policy="median_finite_observed_training_only",
        model_input_shape=(4, 6),
    )


def _schema_spec_with_unit(target_unit: str | None) -> FeatureSchemaSpec:
    assert "target_unit" in {field.name for field in fields(FeatureSchemaSpec)}
    return replace(_schema_spec(), target_unit=target_unit)


def _rehash_metadata(metadata: CheckpointMetadata) -> CheckpointMetadata:
    changed = copy.deepcopy(metadata)
    identity = {key: value for key, value in changed.items() if key not in {"checkpoint_schema_version", "feature_schema_hash"}}
    canonical = json.dumps(identity, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    changed["feature_schema_hash"] = hashlib.sha256(canonical.encode()).hexdigest()
    return changed


def _metadata_with_ordered_names(
    metadata: CheckpointMetadata,
    ordered_feature_names: list[str] | list[int],
) -> CheckpointMetadata:
    changed = copy.deepcopy(metadata)
    changed["ordered_feature_names"] = ordered_feature_names
    return _rehash_metadata(changed)


def test_feature_schema_includes_indicators_and_is_deterministic() -> None:
    # Given: ordered base features and both generated indicator families.
    spec = _schema_spec()

    # When: the feature identity is built twice.
    first = build_feature_schema(spec)
    second = build_feature_schema(spec)

    # Then: indicators are ordered, hashes are stable, and payload is strict JSON.
    assert first.ordered_feature_names == ("pressure", "flow", "pressure__was_missing", "flow__was_missing", "pressure__was_absent", "flow__was_absent")
    assert first.feature_schema_hash == second.feature_schema_hash
    assert first.to_payload() == second.to_payload()
    json.dumps(first.to_payload(), allow_nan=False, sort_keys=True)


def test_target_unit_changes_feature_hash_and_checkpoint_identity() -> None:
    # Given: otherwise identical physical-target schemas with distinct units.
    first = build_feature_schema(_schema_spec_with_unit("MMSCF/day"))
    changed = build_feature_schema(_schema_spec_with_unit("Sm3/day"))

    # When: their canonical identity and checkpoint metadata are compared.
    first_metadata = first.checkpoint_metadata()
    changed_metadata = changed.checkpoint_metadata()

    # Then: the unit is explicit and prevents hash aliasing.
    assert first_metadata["target_unit"] == "MMSCF/day"
    assert changed_metadata["target_unit"] == "Sm3/day"
    assert first.feature_schema_hash != changed.feature_schema_hash


@pytest.mark.parametrize(
    "changed_spec",
    [
        replace(_schema_spec(), base_feature_names=("flow", "pressure")),
        replace(_schema_spec(), target_identity="daily_oil_rate"),
        replace(_schema_spec(), target_unit="Sm3/day"),
        replace(_schema_spec(), preprocessing_schema_version=2),
        replace(_schema_spec(), preprocessing_profile_version=2),
        replace(_schema_spec(), missingness_profile="alternate_missingness"),
        replace(_schema_spec(), missingness_profile_version=2),
        replace(_schema_spec(), imputation_policy="different_policy"),
        replace(_schema_spec(), model_input_shape=(8, 6)),
    ],
)
def test_feature_schema_hash_changes_for_every_model_input_identity(
    changed_spec: FeatureSchemaSpec,
) -> None:
    # Given: one semantic identity change.
    original = build_feature_schema(_schema_spec())

    # When: the changed schema is hashed.
    changed = build_feature_schema(changed_spec)

    # Then: it cannot alias the original model-input identity.
    assert changed.feature_schema_hash != original.feature_schema_hash


def test_feature_schema_rejects_shape_or_indicator_drift() -> None:
    # Given: schemas whose declared width cannot match generated features.
    wrong_width = replace(_schema_spec(), model_input_shape=(4, 5))
    unknown_indicator = replace(
        _schema_spec(), missing_indicator_features=("pressure", "unknown")
    )

    # When/Then: both malformed schemas fail closed.
    with pytest.raises(FeatureSchemaContractError, match="model_input_shape"):
        build_feature_schema(wrong_width)
    with pytest.raises(FeatureSchemaContractError, match="indicator"):
        build_feature_schema(unknown_indicator)


@pytest.mark.parametrize(
    "base_feature_names",
    [(), ("", "flow"), ("   ", "flow"), ("pressure", "pressure"), ("pressure", 7)],
)
def test_feature_schema_construction_rejects_malformed_ordered_names(
    base_feature_names: tuple[str | int, ...],
) -> None:
    # Given: a construction request that cannot produce canonical ordered names.
    spec = replace(_schema_spec(), base_feature_names=base_feature_names)

    # When/Then: construction raises the typed schema boundary error.
    with pytest.raises(FeatureSchemaContractError, match="feature_names"):
        build_feature_schema(spec)


def test_matching_checkpoint_metadata_round_trip(tmp_path: Path) -> None:
    # Given: a model and its exact feature-schema metadata.
    schema = build_feature_schema(_schema_spec())
    metadata = schema.checkpoint_metadata()
    model = torch.nn.Linear(6, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    expected_weight = model.weight.detach().clone()

    # When: the checkpoint is saved and loaded with matching expected metadata.
    path = Trainer.save_checkpoint(model, optimizer, epoch=7, path=tmp_path, metadata=metadata)
    with torch.no_grad():
        model.weight.add_(1.0)
    epoch = Trainer.load_checkpoint(model, optimizer, path, expected_metadata=metadata)

    # Then: weights and epoch round-trip through weights_only-safe content.
    assert epoch == 7
    torch.testing.assert_close(model.weight, expected_weight)
    payload = torch.load(path, weights_only=True)
    json.dumps(payload["metadata"], allow_nan=False, sort_keys=True)


class LoadSpies(NamedTuple):
    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    calls: list[int]


@contextmanager
def _load_spies() -> Iterator[LoadSpies]:
    model = torch.nn.Linear(6, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    calls = [0, 0]

    def load_model(_state: object) -> None:
        calls[0] += 1

    def load_optimizer(_state: object) -> None:
        calls[1] += 1

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(model, "load_state_dict", load_model)
        monkeypatch.setattr(optimizer, "load_state_dict", load_optimizer)
        yield LoadSpies(model, optimizer, calls)


_MALFORMED_ORDERED_NAMES = [
    ["", "flow", "pressure__was_missing", "flow__was_missing", "pressure__was_absent", "flow__was_absent"],
    ["   ", "flow", "pressure__was_missing", "flow__was_missing", "pressure__was_absent", "flow__was_absent"],
    ["pressure", "pressure", "pressure__was_missing", "flow__was_missing", "pressure__was_absent", "flow__was_absent"],
    [7, 8, 9, 10, 11, 12],
]
CheckpointBoundary: TypeAlias = Literal["save", "stored", "expected"]


@pytest.mark.parametrize("boundary", ["save", "stored", "expected"])
@pytest.mark.parametrize("ordered_feature_names", _MALFORMED_ORDERED_NAMES)
def test_checkpoint_boundary_rejects_malformed_ordered_names_before_mutation(
    tmp_path: Path,
    boundary: CheckpointBoundary,
    ordered_feature_names: list[str] | list[int],
) -> None:
    # Given: self-consistent malformed names at one checkpoint trust boundary.
    metadata = build_feature_schema(_schema_spec()).checkpoint_metadata()
    malformed = _metadata_with_ordered_names(metadata, ordered_feature_names)
    model = torch.nn.Linear(6, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    match boundary:
        case "save":
            path = tmp_path / "checkpoint.pt"
        case "stored":
            path = Trainer.save_checkpoint(model, optimizer, 4, tmp_path, metadata=metadata)
            payload = torch.load(path, weights_only=True)
            payload["metadata"] = malformed
            torch.save(payload, path)
        case "expected":
            path = Trainer.save_checkpoint(model, optimizer, 4, tmp_path, metadata=metadata)
        case unreachable:
            assert_never(unreachable)

    # When: save or load parses the selected boundary independently of its hash.
    with _load_spies() as spies:
        with pytest.raises(FeatureSchemaContractError, match="ordered_feature_names"):
            match boundary:
                case "save":
                    Trainer.save_checkpoint(model, optimizer, 4, path, metadata=malformed)
                case "stored":
                    Trainer.load_checkpoint(spies.model, spies.optimizer, path)
                case "expected":
                    Trainer.load_checkpoint(spies.model, spies.optimizer, path, expected_metadata=malformed)
                case unreachable:
                    assert_never(unreachable)

        # Then: no model or optimizer state loader was reached.
        assert spies.calls == [0, 0]


def test_target_unit_mismatch_rejects_before_state_mutation(tmp_path: Path) -> None:
    # Given: valid stored and expected schemas that differ only by target unit.
    stored = build_feature_schema(_schema_spec_with_unit("MMSCF/day"))
    expected = build_feature_schema(_schema_spec_with_unit("Sm3/day"))
    model = torch.nn.Linear(6, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    path = Trainer.save_checkpoint(model, optimizer, 4, tmp_path, metadata=stored.checkpoint_metadata())
    with _load_spies() as spies:
        # When: checkpoint compatibility checks the expected target unit.
        with pytest.raises(FeatureSchemaContractError, match="target_unit"):
            Trainer.load_checkpoint(spies.model, spies.optimizer, path, expected_metadata=expected.checkpoint_metadata())

        # Then: neither state loader can mutate its consumer.
        assert spies.calls == [0, 0]


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("ordered_feature_names", ["flow", "pressure", "flow__was_missing", "pressure__was_missing", "flow__was_absent", "pressure__was_absent"]),
        ("target_identity", "daily_oil_rate"),
        ("preprocessing_profile_version", 2),
        ("missingness_profile_version", 2),
        ("model_input_shape", [8, 6]),
        ("feature_schema_hash", "0" * 64),
    ],
)
def test_checkpoint_mismatch_rejects_before_model_mutation(
    tmp_path: Path,
    field: str,
    replacement: str | int | list[str] | list[int],
) -> None:
    # Given: a checkpoint and an explicitly mismatched expected schema.
    metadata = build_feature_schema(_schema_spec()).checkpoint_metadata()
    source_model = torch.nn.Linear(6, 2)
    optimizer = torch.optim.SGD(source_model.parameters(), lr=0.1)
    path = Trainer.save_checkpoint(
        source_model,
        optimizer,
        epoch=3,
        path=tmp_path,
        metadata=metadata,
    )
    expected = copy.deepcopy(metadata)
    expected[field] = replacement
    expected = _rehash_metadata(expected)
    if field == "feature_schema_hash":
        expected[field] = replacement
    with _load_spies() as spies:
        # When: checkpoint loading validates the expected metadata contract.
        with pytest.raises(FeatureSchemaContractError, match=field):
            Trainer.load_checkpoint(spies.model, spies.optimizer, path, expected_metadata=expected)

        # Then: state loading was never allowed to mutate either consumer.
        assert spies.calls == [0, 0]


def test_explicit_expected_schema_rejects_legacy_checkpoint_before_mutation(
    tmp_path: Path,
) -> None:
    # Given: a legacy checkpoint saved through the unchanged positional call.
    model = torch.nn.Linear(6, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    path = Trainer.save_checkpoint(model, optimizer, 1, tmp_path)
    expected = build_feature_schema(_schema_spec()).checkpoint_metadata()

    with _load_spies() as spies:
        # When/Then: explicit expectations cannot use the legacy compatibility path.
        with pytest.raises(FeatureSchemaContractError, match="metadata"):
            Trainer.load_checkpoint(spies.model, spies.optimizer, path, expected_metadata=expected)
        assert spies.calls == [0, 0]


def test_legacy_positional_checkpoint_round_trip_still_works(tmp_path: Path) -> None:
    # Given: the historical positional save/load invocation with no metadata.
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    expected_weight = model.weight.detach().clone()
    Trainer.save_checkpoint(model, optimizer, 5, tmp_path)
    with torch.no_grad():
        model.weight.add_(1.0)

    # When: the historical positional load call is used.
    epoch = Trainer.load_checkpoint(model, optimizer, tmp_path)

    # Then: its return epoch and state restoration remain compatible.
    assert epoch == 5
    torch.testing.assert_close(model.weight, expected_weight)
