from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, median

from offshore_dl.analysis.fkmad_a1_common import JsonMapping
from offshore_dl.analysis.fkmad_a3_metrics import (
    A0Comparator,
    aggregate_metric,
    mapping,
    normal_hydrate_value,
    seed_f1_values,
    source_normal_hydrate,
)


@dataclass(frozen=True, slots=True)
class ConfirmatoryOutcome:
    decision: str
    failures: list[str]
    seed_count: int
    seeds_above_a0_mean: int


@dataclass(frozen=True, slots=True)
class ConfirmatoryEvidence:
    f1_values: list[float]
    f1_mean: float | None
    f1_median: float | None
    auc: float | None
    normal_hydrate: float | None
    gate: JsonMapping | None

    @property
    def seed_count(self) -> int:
        return len(self.f1_values)


def _evidence(report: JsonMapping) -> ConfirmatoryEvidence:
    f1_values = seed_f1_values(report)
    f1_mean = aggregate_metric(report, "f1_macro")
    f1_mean = mean(f1_values) if f1_mean is None and f1_values else f1_mean
    return ConfirmatoryEvidence(
        f1_values=f1_values,
        f1_mean=f1_mean,
        f1_median=median(f1_values) if f1_values else None,
        auc=aggregate_metric(report, "auc_pr"),
        normal_hydrate=normal_hydrate_value(source_normal_hydrate(report)),
        gate=mapping(report.get("gate")),
    )


def _failures(a0: A0Comparator, evidence: ConfirmatoryEvidence) -> list[str]:
    failures: list[str] = []
    if evidence.gate is None or evidence.gate.get("passes_gate") is not True:
        failures.append("existing_confirmatory_gate_failed")
    if evidence.seed_count < 5:
        failures.append("fewer_than_five_confirmatory_seeds")
    if evidence.f1_mean is None or evidence.f1_mean < a0.promotion_floor_f1_macro:
        failures.append("mean_f1_below_a0_promotion_floor")
    if sum(value > a0.f1_mean for value in evidence.f1_values) < 4:
        failures.append("fewer_than_four_seeds_above_a0_mean")
    if evidence.f1_values and min(evidence.f1_values) < a0.f1_mean - 0.005:
        failures.append("seed_below_a0_mean_minus_0_005")
    if evidence.auc is None:
        failures.append("missing_required_auc_pr")
    elif evidence.auc < a0.auc_pr_mean:
        failures.append("auc_pr_below_a0_confirmatory_mean")
    if evidence.normal_hydrate is None:
        failures.append("missing_required_normal_hydrate_errors")
    elif evidence.normal_hydrate > a0.normal_hydrate_mean:
        failures.append("normal_hydrate_errors_above_a0_mean")
    return failures


def _label(
    a0: A0Comparator, evidence: ConfirmatoryEvidence, failures: list[str]
) -> str:
    if evidence.gate is not None and evidence.gate.get("decision") == "reject_candidate":
        return "reject_candidate"
    if (
        evidence.f1_mean is not None
        and evidence.f1_median is not None
        and evidence.f1_mean < a0.f1_mean
        and evidence.f1_median < a0.f1_median
    ):
        failures.append("mean_and_median_below_a0_confirmatory")
        return "reject_candidate"
    if failures:
        return "unstable_candidate"
    return "promote_candidate"


def confirmatory_outcome(report: JsonMapping, a0: A0Comparator) -> ConfirmatoryOutcome:
    evidence = _evidence(report)
    failures = _failures(a0, evidence)
    return ConfirmatoryOutcome(
        decision=_label(a0, evidence, failures),
        failures=failures,
        seed_count=evidence.seed_count,
        seeds_above_a0_mean=sum(value > a0.f1_mean for value in evidence.f1_values),
    )
