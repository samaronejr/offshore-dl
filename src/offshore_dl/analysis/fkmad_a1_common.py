from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

PREFERRED_NORMAL_HYDRATE_TARGET = 407
CLAIM_BOUNDARY = {
    "scope": "3W FK-MAD A1 decision evidence only",
    "readme_dissertation_claims": "blocked",
    "training_or_submission": "not_performed",
}
A1_BEST_PARAM_VALUE = str | int | float | bool | None
A1_HPO_VALUE = A1_BEST_PARAM_VALUE | Mapping[str, A1_BEST_PARAM_VALUE]


class Mode(StrEnum):
    SMOKE_REJECTION = "smoke-rejection"
    HPO_QUALIFICATION = "hpo-qualification"
    CONFIRMATORY_PROMOTION = "confirmatory-promotion"


@dataclass(frozen=True, slots=True)
class DecisionInputError(Exception):
    message: str

    def __str__(self) -> str:
        return self.message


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


def metric(data: dict[str, Any], key: str) -> float | None:
    value = data.get(key)
    return float(value) if isinstance(value, int | float) else None


def is_missing_a1_best_param(source: Mapping[str, A1_HPO_VALUE]) -> bool:
    hpo = source.get("hpo")
    if not isinstance(hpo, Mapping):
        return True
    best_params = hpo.get("best_params")
    if not isinstance(best_params, Mapping):
        return True
    return best_params.get("input_norm_mode") in (None, "")


def thresholds(a0: A0Status) -> dict[str, float | int]:
    return {
        "a1_min_mean_f1_macro": a0.a1_min_mean_f1_macro,
        "a0_f1_mean": a0.f1_mean,
        "a0_f1_std": a0.f1_std,
        "a0_f1_median": a0.f1_median,
        "a0_auc_pr_mean": a0.auc_pr_mean,
        "a0_normal_hydrate_mean": a0.normal_hydrate_mean,
        "preferred_normal_hydrate_target": PREFERRED_NORMAL_HYDRATE_TARGET,
    }


def result_payload(
    *,
    mode: Mode,
    decision: str,
    failed: list[str],
    observed: dict[str, float | None],
    a0: A0Status,
    checks: dict[str, int] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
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
