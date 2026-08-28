"""Typed constants and specification parsing for forecasting repair selection."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypeAlias

from typing_extensions import override

from ..evaluation.scalar_metric import JsonObject, JsonValue, parse_json_value

Scenario: TypeAlias = tuple[str, int, str, str]
Cell: TypeAlias = tuple[str, str, Scenario]
QuantileMethod: TypeAlias = Literal["linear"]
PROFILE_MAP: Final = {
    "F0": "A0_current_baseline",
    "F1": "A1_missing_robust",
    "F2": "A2_per_well_robust",
    "F3": "A3_log_target",
}
PROFILE_LABEL: Final = {value: key for key, value in PROFILE_MAP.items()}
CANDIDATES: Final = ("F1", "F2", "F3")
MODELS: Final = ("lstm", "patchtst")
SELECTION_PROVENANCE: Final = {"stored_grouped_train", "stored_train_flat"}
DRIFT_FIELDS: Final = (
    "dataset",
    "horizon",
    "mode",
    "selected_wells",
    "selection_fingerprint",
    "data_fingerprint",
    "preprocessing_fingerprint",
    "split_contract",
    "split_fingerprint",
    "test_indices",
    "test_targets",
    "raw_test_targets",
    "source_commit",
)


@dataclass(frozen=True, slots=True)
class SelectionInputError(ValueError):
    detail: str

    @override
    def __str__(self) -> str:
        return self.detail


@dataclass(frozen=True, slots=True)
class SelectionRow:
    profile: str
    model: str
    scenario: Scenario
    mae: float
    rmse: float
    mase: float
    values: JsonObject
    path: Path
    sha256: str


@dataclass(frozen=True, slots=True)
class SelectionSpec:
    scenarios: tuple[Scenario, ...]
    g50_min: float
    g90_min: float
    mae_max: float
    epsilon: float
    opposite_pairs_min: int
    relative_difference_min: float
    quantile_method: QuantileMethod


def mapping(value: JsonValue | None) -> JsonObject | None:
    return value if isinstance(value, dict) else None


def finite(value: JsonValue | None) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def integers(value: JsonValue | None) -> tuple[int, ...] | None:
    if not isinstance(value, list) or any(
        isinstance(item, bool) or not isinstance(item, int) for item in value
    ):
        return None
    return tuple(
        item for item in value if isinstance(item, int) and not isinstance(item, bool)
    )


def read_json(path: Path) -> JsonObject:
    try:
        value = parse_json_value(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SelectionInputError(f"malformed input: {path}: {exc}") from exc
    payload = mapping(value)
    if payload is None:
        raise SelectionInputError(f"malformed input: expected JSON object: {path}")
    return payload


def parse_selection_spec(path: Path) -> SelectionSpec:
    payload = read_json(path)
    identity = mapping(payload.get("scenario_identity_key"))
    raw_scenarios = identity.get("canonical_screening_scenarios") if identity else None
    rule = mapping(payload.get("selection_rule"))
    gates = mapping(rule.get("improvement_gates")) if rule else None
    cross = mapping(payload.get("cross_venue_rule"))
    cross_thresholds = mapping(cross.get("thresholds")) if cross else None
    if (
        not isinstance(raw_scenarios, list)
        or rule is None
        or gates is None
        or cross_thresholds is None
    ):
        raise SelectionInputError("spec selection rule is incomplete")
    if rule.get("quantile_method") != "linear":
        raise SelectionInputError("spec selection_rule.quantile_method must be linear")
    scenarios: list[Scenario] = []
    for raw in raw_scenarios:
        item = mapping(raw)
        if item is None:
            raise SelectionInputError("spec canonical scenario is invalid")
        dataset, horizon, mode, well = (
            item.get(key) for key in ("dataset", "horizon", "mode", "well")
        )
        if not (
            isinstance(dataset, str)
            and isinstance(horizon, int)
            and not isinstance(horizon, bool)
            and isinstance(mode, str)
            and isinstance(well, str)
        ):
            raise SelectionInputError("spec canonical scenario is invalid")
        scenarios.append((dataset, horizon, mode, well))
    g50 = finite(gates.get("G_0.50_min"))
    g90 = finite(gates.get("G_0.90_min"))
    mae_max = finite(rule.get("dataset_median_mae_regression_max"))
    epsilon = finite(rule.get("finite_epsilon"))
    opposite_pairs = cross_thresholds.get("min_opposite_sign_pairs")
    relative_difference = finite(cross_thresholds.get("relative_difference_min"))
    if (
        g50 is None
        or g90 is None
        or mae_max is None
        or epsilon is None
        or isinstance(opposite_pairs, bool)
        or not isinstance(opposite_pairs, int)
        or relative_difference is None
    ):
        raise SelectionInputError("spec selection thresholds are invalid")
    return SelectionSpec(
        tuple(scenarios),
        g50,
        g90,
        mae_max,
        epsilon,
        opposite_pairs,
        relative_difference,
        "linear",
    )
