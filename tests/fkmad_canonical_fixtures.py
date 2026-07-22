from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, final

from offshore_dl.analysis.fkmad_a1_common import JsonMapping, JsonObject
from offshore_dl.evaluation.aggregation import FoldResult, aggregate_scalar_fold_metrics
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


def canonical_cv(metric_values: Mapping[str, Sequence[float]]) -> JsonObject:
    lengths = {len(values) for values in metric_values.values()}
    if len(lengths) != 1:
        raise CanonicalFixtureError("metric series must have equal lengths")
    count = next(iter(lengths)) if lengths else 0
    folds: list[FoldResult] = [
        {"metrics": {name: values[index] for name, values in metric_values.items()}}
        for index in range(count)
    ]
    return dict(aggregate_scalar_fold_metrics(folds))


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
        "test_metrics": dict(test_metrics),
        "cv_aggregate": canonical_cv(
            {primary_metric: final_cv_values}
        ),
        "split_metadata": {
            "n_train": n_train,
            "n_test": n_test,
            "n_cv_folds": len(final_cv_values),
        },
    }


def canonical_a0_status() -> JsonObject:
    return {
        "aggregate": canonical_cv(
            {"f1_macro": A0_F1_VALUES, "auc_pr": A0_AUC_VALUES}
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
