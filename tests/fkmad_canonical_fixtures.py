from __future__ import annotations

import copy
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, final

from offshore_dl.analysis.fkmad_a1_common import JsonMapping, JsonObject
from offshore_dl.evaluation.aggregation import FoldResult, aggregate_scalar_fold_metrics
from offshore_dl.evaluation.scalar_metric import is_json_object
from offshore_dl.training.trial_metric_provenance import build_cv_metric_provenance

A0_F1_VALUES: Final = (
    0.9597761497328084,
    0.9587033872365934,
    0.9605349557649184,
    0.9586091775179533,
    0.9602936500308175,
)
A0_AUC_VALUES: Final = (
    0.9528137458662606,
    0.9596564004247817,
    0.9519193876972853,
    0.9530566480239276,
    0.9542076731406072,
)
A0_F1_MEAN: Final = statistics.mean(A0_F1_VALUES)
A0_F1_STD: Final = statistics.pstdev(A0_F1_VALUES)
A0_F1_MEDIAN: Final = statistics.median(A0_F1_VALUES)
A0_AUC_MEAN: Final = statistics.mean(A0_AUC_VALUES)
A0_PROMOTION_FLOOR: Final = A0_F1_MEAN + 2 * A0_F1_STD


@final
class CanonicalFixtureError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class AucPrFixture:
    value: float | None
    valid: bool
    expected_class_count: int | None
    valid_class_count: int | None
    coverage: float | None
    unavailable_reason: str | None


def _unavailable_auc_pr_metric() -> JsonObject:
    return {
        "auc_pr": None,
        "auc_pr_valid": False,
        "auc_pr_expected_class_count": None,
        "auc_pr_valid_class_count": None,
        "auc_pr_coverage": None,
        "auc_pr_unavailable_reason": "incomplete_fixture_contract",
    }


def canonical_auc_pr_metric(fixture: AucPrFixture) -> JsonObject:
    expected = fixture.expected_class_count
    valid = fixture.valid_class_count
    coverage = fixture.coverage
    if (
        fixture.valid
        and fixture.value is not None
        and math.isfinite(fixture.value)
        and expected is not None
        and not isinstance(expected, bool)
        and expected > 0
        and valid is not None
        and not isinstance(valid, bool)
        and 0 < valid <= expected
        and coverage is not None
        and math.isfinite(coverage)
        and math.isclose(coverage, valid / expected)
        and fixture.unavailable_reason is None
    ):
        return {
            "auc_pr": fixture.value,
            "auc_pr_valid": True,
            "auc_pr_expected_class_count": expected,
            "auc_pr_valid_class_count": valid,
            "auc_pr_coverage": coverage,
            "auc_pr_unavailable_reason": None,
        }
    return _unavailable_auc_pr_metric()


def valid_auc_pr_metric(
    value: float,
    *,
    expected_class_count: int = 10,
    valid_class_count: int = 10,
) -> JsonObject:
    return canonical_auc_pr_metric(
        AucPrFixture(
            value,
            True,
            expected_class_count,
            valid_class_count,
            valid_class_count / expected_class_count,
            None,
        )
    )


def valid_auc_pr_series(
    values: Sequence[float],
    *,
    expected_class_count: int = 10,
    valid_class_count: int = 10,
) -> tuple[AucPrFixture, ...]:
    return tuple(
        AucPrFixture(
            value,
            True,
            expected_class_count,
            valid_class_count,
            valid_class_count / expected_class_count,
            None,
        )
        for value in values
    )


def _complete_auc_pr_metric(metrics: JsonMapping) -> bool:
    value = metrics.get("auc_pr")
    expected = metrics.get("auc_pr_expected_class_count")
    valid = metrics.get("auc_pr_valid_class_count")
    coverage = metrics.get("auc_pr_coverage")
    return (
        metrics.get("auc_pr_valid") is True
        and not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
        and not isinstance(expected, bool)
        and isinstance(expected, int)
        and expected > 0
        and not isinstance(valid, bool)
        and isinstance(valid, int)
        and 0 < valid <= expected
        and not isinstance(coverage, bool)
        and isinstance(coverage, (int, float))
        and math.isfinite(float(coverage))
        and math.isclose(float(coverage), valid / expected)
        and metrics.get("auc_pr_unavailable_reason") is None
    )


def canonical_cv(
    metric_values: Mapping[str, Sequence[float]],
    *,
    auc_pr_fixtures: Sequence[AucPrFixture] | None = None,
) -> JsonObject:
    lengths = {len(values) for values in metric_values.values()}
    if auc_pr_fixtures is not None:
        lengths.add(len(auc_pr_fixtures))
    if len(lengths) != 1:
        raise CanonicalFixtureError("metric series must have equal lengths")
    count = next(iter(lengths)) if lengths else 0
    folds: list[FoldResult] = []
    for index in range(count):
        metrics: JsonObject = {}
        for name, values in metric_values.items():
            value = values[index]
            if name == "auc_pr":
                metrics.update(_unavailable_auc_pr_metric())
                continue
            metrics[name] = value
        if auc_pr_fixtures is not None:
            metrics.update(canonical_auc_pr_metric(auc_pr_fixtures[index]))
        folds.append({"metrics": metrics})
    metric_names = tuple(metric_values)
    if auc_pr_fixtures is not None:
        metric_names = (*metric_names, "auc_pr")
    return dict(
        aggregate_scalar_fold_metrics(
            folds,
            metric_names=metric_names,
        )
    )


def canonical_hpo_result(
    primary_metric: str,
    *,
    trial_values: Sequence[float],
    final_cv_values: Sequence[float],
    best_params: JsonMapping,
    test_metrics: JsonMapping,
    n_train: int,
    n_test: int,
) -> JsonObject:
    if not trial_values or not final_cv_values or not best_params:
        raise CanonicalFixtureError(
            "HPO fixtures require trial folds, final folds, and best params"
        )
    best_value = statistics.fmean(trial_values)
    params = dict(best_params)
    canonical_test_metrics = dict(test_metrics)
    if "auc_pr" in canonical_test_metrics and not _complete_auc_pr_metric(
        canonical_test_metrics
    ):
        canonical_test_metrics.update(_unavailable_auc_pr_metric())
    trial_fold_count = len(trial_values)
    trial_folds: list[FoldResult] = [
        {"metrics": {primary_metric: value}} for value in trial_values
    ]
    return {
        "artifact_kind": "hpo_model_result",
        "hpo_schema_version": 2,
        "trial_metric_schema_version": 1,
        "validation_status": "complete",
        "claim_grade": True,
        "hpo": {
            "best_trial": 0,
            "best_params": params,
            "best_value": best_value,
            "n_trials": 1,
            "trials": [
                {
                    "number": 0,
                    "state": "COMPLETE",
                    "value": best_value,
                    "params": dict(params),
                    "cv_aggregate": canonical_cv(
                        {primary_metric: trial_values}
                    ),
                    "cv_metric_names": [primary_metric],
                    "cv_metric_provenance": build_cv_metric_provenance(
                        trial_folds,
                        primary_metric,
                    ),
                    "planned_fold_count": trial_fold_count,
                    "observed_fold_count": trial_fold_count,
                    "aggregate_stage": "complete",
                }
            ],
        },
        "selection_metric": primary_metric,
        "test_metrics": canonical_test_metrics,
        "cv_aggregate": canonical_cv(
            {primary_metric: final_cv_values}
        ),
        "split_metadata": {
            "n_train": n_train,
            "n_test": n_test,
            "n_cv_folds": len(final_cv_values),
        },
    }


def hpo_section(payload: JsonObject) -> JsonObject:
    value = payload.get("hpo")
    if not is_json_object(value):
        raise CanonicalFixtureError("canonical HPO fixture has no hpo object")
    return value


def summary_integrity_result(
    selected_params: JsonObject | None = None,
) -> JsonObject:
    selected = canonical_hpo_result(
        "f1_macro",
        trial_values=(0.81, 0.83),
        final_cv_values=(0.78, 0.80),
        best_params=selected_params or {"learning_rate": 0.001},
        test_metrics={"f1_macro": 0.79, "accuracy": 0.84},
        n_train=80,
        n_test=20,
    )
    other = canonical_hpo_result(
        "f1_macro",
        trial_values=(0.61, 0.63),
        final_cv_values=(0.58, 0.60),
        best_params={"learning_rate": 0.01},
        test_metrics={"f1_macro": 0.59, "accuracy": 0.64},
        n_train=80,
        n_test=20,
    )
    selected_trials = hpo_section(selected).get("trials")
    other_trials = hpo_section(other).get("trials")
    if not isinstance(selected_trials, list) or not isinstance(other_trials, list):
        raise CanonicalFixtureError("canonical HPO fixture has no trial array")
    selected_trial = copy.deepcopy(selected_trials[0])
    other_trial = copy.deepcopy(other_trials[0])
    if not is_json_object(selected_trial) or not is_json_object(other_trial):
        raise CanonicalFixtureError("canonical HPO fixture has a malformed trial")
    selected_trial["number"] = 17
    other_trial["number"] = 4
    pruned_trial: JsonObject = {
        "number": 11,
        "state": "PRUNED",
        "value": None,
        "params": {"learning_rate": 0.1},
    }
    selected_hpo = hpo_section(selected)
    selected_hpo["best_trial"] = 17
    selected_hpo["n_trials"] = 3
    selected_hpo["trials"] = [other_trial, pruned_trial, selected_trial]
    return selected


def single_trial_summary_integrity_result() -> JsonObject:
    payload = canonical_hpo_result(
        "f1_macro",
        trial_values=(0.81,),
        final_cv_values=(0.80,),
        best_params={"learning_rate": 0.001},
        test_metrics={"f1_macro": 0.79, "accuracy": 0.84},
        n_train=80,
        n_test=20,
    )
    hpo = hpo_section(payload)
    trials = hpo.get("trials")
    if not isinstance(trials, list) or len(trials) != 1:
        raise CanonicalFixtureError("single-trial fixture is malformed")
    trial = trials[0]
    if not is_json_object(trial):
        raise CanonicalFixtureError("single-trial fixture has a malformed trial")
    trial["number"] = 1
    hpo["best_trial"] = 1
    return payload


def trial_metrics_reference(row: JsonObject) -> JsonObject:
    value = row.get("trial_metrics")
    if not is_json_object(value):
        raise CanonicalFixtureError("summary row has no trial_metrics reference")
    return value


def write_summary_integrity_result(
    root: Path,
    payload: JsonObject | None = None,
) -> tuple[Path, Path]:
    source = root / "3w" / "campaign" / "fkmad.json"
    _ = write_json(
        source,
        payload if payload is not None else summary_integrity_result(),
    )
    return source, source.with_name("summary.json")


def merged_summary_row(root: Path) -> JsonObject:
    from scripts import run_optuna_hpo

    summary, _ = run_optuna_hpo.merge_summary(
        output_dir=root,
        dataset="3w",
        campaign_id="campaign",
        models=["fkmad"],
        horizon="h7",
    )
    row = summary.get("fkmad")
    if not is_json_object(row):
        raise CanonicalFixtureError("producer summary has no fkmad row")
    return row


def validate_summary_source(
    summary_path: Path,
    row: JsonObject,
    source_path: Path | None = None,
) -> JsonObject:
    from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
    from offshore_dl.training.hpo_summary_publication import validate_complete_summary_row

    source = source_path or summary_path.with_name("fkmad.json")
    return validate_complete_summary_row(
        SummaryArtifact("fkmad", "3w", summary_path, source),
        row,
    )


def canonical_a0_status() -> JsonObject:
    return {
        "aggregate": canonical_cv(
            {"f1_macro": A0_F1_VALUES},
            auc_pr_fixtures=valid_auc_pr_series(A0_AUC_VALUES),
        ),
        "baseline": {"test_f1_macro": 0.9522824665859513},
        "baseline_cv_aggregate": canonical_cv(
            {"f1_macro": (0.93, 0.9383913196064536)}
        ),
        "f1_macro_median": A0_F1_MEDIAN,
        "normal_hydrate_errors": {"mean": 415.2, "median": 397.0},
    }


def write_json(path: Path, payload: JsonMapping) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(json.dumps(payload, allow_nan=False))
    return path


def write_a0_status(path: Path) -> Path:
    return write_json(path, canonical_a0_status())
