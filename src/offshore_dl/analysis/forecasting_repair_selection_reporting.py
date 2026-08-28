"""Secondary and dataset-specific reporting for forecasting repair selection."""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from ..evaluation.scalar_metric import JsonObject
from .forecasting_repair_selection_gates import quantile_improvement
from .forecasting_repair_selection_types import (
    CANDIDATES,
    MODELS,
    Cell,
    SelectionRow,
    SelectionSpec,
    finite,
    mapping,
)


def _group_report(rows: Mapping[Cell, SelectionRow], index: int) -> JsonObject:
    report: JsonObject = {}
    for value in sorted({key[2][index] for key in rows}):
        selected = [row.mase for key, row in rows.items() if key[2][index] == value]
        report[str(value)] = {
            "row_count": len(selected),
            "median_effective_mase": float(np.median(selected)),
            "p90_effective_mase": float(
                np.quantile(selected, 0.9, method="linear")
            ),
        }
    return report


def secondary_report(rows: Mapping[Cell, SelectionRow]) -> JsonObject:
    """Emit all-period and non-overriding productive secondary views."""
    values = [row.mase for row in rows.values()]
    productive = [
        metric
        for row in rows.values()
        if (metrics := mapping(row.values.get("productive_test_metrics"))) is not None
        and (metric := finite(metrics.get("effective_mase", metrics.get("mase"))))
        is not None
    ]
    return {
        "all_period": {
            "row_count": len(values),
            "share_mase_lt_1": float(np.mean([value < 1.0 for value in values])) if values else None,
            "share_mase_gt_10": float(np.mean([value > 10.0 for value in values])) if values else None,
        },
        "productive_filtered": {
            "available": bool(productive),
            "row_count": len(productive),
            "share_mase_lt_1": float(np.mean([value < 1.0 for value in productive])) if productive else None,
            "share_mase_gt_10": float(np.mean([value > 10.0 for value in productive])) if productive else None,
            "policy": "secondary_only_never_overrides_all_period",
        },
        "dataset_specific": _group_report(rows, 0),
        "horizon_specific": _group_report(rows, 1),
        "mode_specific": _group_report(rows, 2),
    }


def dataset_decisions(
    rows: Mapping[Cell, SelectionRow],
    spec: SelectionSpec,
    global_winner: str,
) -> JsonObject:
    """Compute explicitly non-universal dataset-specific fallback decisions."""
    report: JsonObject = {}
    for dataset in sorted({scenario[0] for scenario in spec.scenarios}):
        scenarios = tuple(
            scenario for scenario in spec.scenarios if scenario[0] == dataset
        )
        winners: list[tuple[float, str]] = []
        for profile in CANDIDATES:
            scores: list[float] = []
            passed = True
            for model in MODELS:
                baseline = [
                    rows["F0", model, scenario].mase
                    for scenario in scenarios
                    if ("F0", model, scenario) in rows
                ]
                values = [
                    rows[profile, model, scenario].mase
                    for scenario in scenarios
                    if (profile, model, scenario) in rows
                ]
                if len(values) != len(scenarios) or len(baseline) != len(scenarios):
                    passed = False
                    continue
                g50 = quantile_improvement(values, baseline, 0.5, spec)
                g90 = quantile_improvement(values, baseline, 0.9, spec)
                baseline_mae = float(np.median([
                    rows["F0", model, scenario].mae for scenario in scenarios
                ]))
                regression = (
                    float(np.median([
                        rows[profile, model, scenario].mae
                        for scenario in scenarios
                    ])) / baseline_mae - 1.0
                    if baseline_mae > spec.epsilon else math.inf
                )
                passed &= (
                    g50 is not None and g90 is not None
                    and g50 >= spec.g50_min and g90 >= spec.g90_min
                    and regression <= spec.mae_max
                )
                if g50 is not None and g90 is not None:
                    scores.extend((g50, g90))
            if passed and len(scores) == 4:
                winners.append((min(scores), profile))
        selected = max(
            winners,
            default=(-math.inf, "none"),
            key=lambda item: (
                item[0],
                -CANDIDATES.index(item[1]) if item[1] in CANDIDATES else -99,
            ),
        )[1]
        report[dataset] = {
            "scenario_count": len(scenarios),
            "selected_label": selected,
            "universal_improvement": global_winner in CANDIDATES,
            "small_sample_caveat": (
                "P90 is not meaningful: fewer than 3 scenarios."
                if len(scenarios) < 3 else None
            ),
        }
    return report
