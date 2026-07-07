from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, TypeAlias

PREFERRED_NORMAL_HYDRATE_TARGET: Final = 407
A1_MIN_CV_F1_MACRO_MEAN: Final = 0.951673
A1_MAX_CV_F1_MACRO_STD: Final = 0.020000

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]
JsonMapping: TypeAlias = Mapping[str, JsonValue]

CLAIM_BOUNDARY: Final[JsonObject] = {
    "scope": "3W FK-MAD A1 decision evidence only",
    "readme_dissertation_claims": "blocked",
    "training_or_submission": "not_performed",
}


class Mode(StrEnum):
    SMOKE_REJECTION = "smoke-rejection"
    HPO_QUALIFICATION = "hpo-qualification"
    CONFIRMATORY_PROMOTION = "confirmatory-promotion"


@dataclass(frozen=True, slots=True)
class DecisionInputError(Exception):
    message: str

    def __str__(self) -> str:
        return self.message


def _is_json_value(value: JsonValue) -> bool:
    if value is None or isinstance(value, str | int | float | bool):
        return True
    if isinstance(value, list):
        return all(_is_json_value(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and _is_json_value(item) for key, item in value.items()
        )
    return False


def load_json_object(path: str | Path) -> JsonObject:
    try:
        data = json.loads(Path(path).read_text())
    except json.JSONDecodeError as exc:
        raise DecisionInputError(f"invalid JSON object: {path}") from exc
    if not isinstance(data, dict) or not _is_json_value(data):
        raise DecisionInputError(f"expected JSON object: {path}")
    return data


@dataclass(frozen=True, slots=True)
class A0Status:
    f1_mean: float
    f1_std: float
    f1_median: float
    auc_pr_mean: float
    normal_hydrate_mean: float
    normal_hydrate_median: float
    baseline_test_f1_macro: float

    @property
    def a1_min_mean_f1_macro(self) -> float:
        return self.f1_mean + 2 * self.f1_std


def metric(data: JsonMapping, key: str) -> float | None:
    value = data.get(key)
    return float(value) if isinstance(value, int | float) else None


def is_missing_a1_best_param(source: JsonMapping) -> bool:
    hpo = source.get("hpo")
    if not isinstance(hpo, Mapping):
        return True
    best_params = hpo.get("best_params")
    if not isinstance(best_params, Mapping):
        return True
    return best_params.get("input_norm_mode") in (None, "")


def thresholds(a0: A0Status) -> JsonObject:
    return {
        "a1_min_mean_f1_macro": a0.a1_min_mean_f1_macro,
        "a0_f1_mean": a0.f1_mean,
        "a0_f1_std": a0.f1_std,
        "a0_f1_median": a0.f1_median,
        "a0_auc_pr_mean": a0.auc_pr_mean,
        "a0_normal_hydrate_mean": a0.normal_hydrate_mean,
        "a1_min_cv_f1_macro_mean": A1_MIN_CV_F1_MACRO_MEAN,
        "a1_max_cv_f1_macro_std": A1_MAX_CV_F1_MACRO_STD,
        "preferred_normal_hydrate_target": PREFERRED_NORMAL_HYDRATE_TARGET,
    }


def result_payload(
    *,
    mode: Mode,
    decision: str,
    failed: list[str],
    observed: JsonObject,
    a0: A0Status,
    checks: JsonObject | None = None,
) -> JsonObject:
    out: JsonObject = {
        "mode": mode.value,
        "decision": decision,
        "failed_thresholds": failed,
        "observed": observed,
        "thresholds": thresholds(a0),
        "claim_boundary": CLAIM_BOUNDARY,
    }
    if checks is not None:
        out["checks"] = checks
    return out
