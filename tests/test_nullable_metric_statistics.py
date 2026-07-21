from __future__ import annotations

import json
import math
from pathlib import Path

from offshore_dl.analysis.compare import (
    build_comparison_table,
    format_comparison_table,
    get_fold_value_map,
    get_metric_value,
    load_all_results,
    load_baseline_mae,
    run_statistical_tests,
)
from offshore_dl.analysis.readme_academic_metrics import build_forecasting
from offshore_dl.evaluation.aggregation import CvAggregate, aggregate_scalar_fold_metrics
from scripts.run_statistical_tests import FoldResult, fold_metric_values, friedman_test


def _aggregate(metric: str, values: list[float]) -> CvAggregate:
    return dict(
        aggregate_scalar_fold_metrics(
            [{"metrics": {metric: value}} for value in values]
        )
    )


def _folds(metric: str, values: dict[int, float]) -> list[FoldResult]:
    return [
        {"fold_idx": fold_idx, "metrics": {metric: value}}
        for fold_idx, value in values.items()
    ]


def test_compare_consumes_real_evaluation_check_baseline_wrapper(
    tmp_path: Path,
) -> None:
    root = tmp_path / "results"
    path = root / "baselines" / "ganymede_seasonal_naive_baseline.json"
    path.parent.mkdir(parents=True)
    wrapper = {
        "folds": [{"mae": 1.4}, {"mae": 1.6}],
        "aggregate": _aggregate("mae", [1.4, 1.6]),
        "elapsed": 0.01,
    }
    _ = path.write_text(json.dumps(wrapper, allow_nan=False))

    loaded = load_all_results(root)

    assert get_metric_value(loaded["naive"]["ganymede"], "mae") == 1.5
    assert load_baseline_mae(root) == 1.5


def test_compare_missing_fold_count_formats_unavailable_instead_of_zero() -> None:
    results = {
        "lstm": {"ganymede": {"aggregate": _aggregate("mae", [0.0, 0.0])}}
    }

    entries = build_comparison_table(results)["ganymede"]
    rendered = format_comparison_table("ganymede", entries)

    assert entries[0]["primary_value"] == 0.0
    assert entries[0]["n_folds"] is None
    assert "N/A (missing_or_invalid_n_folds)" in rendered


def test_compare_rejects_missing_or_duplicate_fold_identity() -> None:
    missing = {"cv_fold_results": [{"metrics": {"mae": 1.0}}]}
    duplicate = {
        "cv_fold_results": _folds("mae", {10: 1.0})
        + [{"fold_idx": 10, "metrics": {"mae": 2.0}}]
    }

    assert get_fold_value_map(missing, "mae") == {}
    assert get_fold_value_map(duplicate, "mae") == {}


def test_compare_rejects_partial_fold_population_instead_of_intersection() -> None:
    results = {
        "lstm": {"ganymede": {"cv_fold_results": _folds("mae", {0: 1.0, 1: 1.1, 2: 1.2})}},
        "deeponet": {"ganymede": {"cv_fold_results": _folds("mae", {0: 2.0, 1: 2.1})}},
        "patchtst": {"ganymede": {"cv_fold_results": _folds("mae", {0: 3.0, 1: 3.1, 2: 3.2})}},
    }

    result = run_statistical_tests(results)["ganymede"]
    friedman = result.get("friedman")
    assert isinstance(friedman, dict)

    assert result.get("status") == "unaligned_fold_populations"
    assert result.get("wilcoxon_pairwise") == []
    assert friedman.get("reason") == "unaligned_fold_populations"


def test_compare_degenerate_friedman_is_nullable_and_strict_json() -> None:
    folds = _folds("mae", {0: 1.0, 1: 1.0, 2: 1.0})
    results = {
        model: {"ganymede": {"cv_fold_results": folds}}
        for model in ("lstm", "deeponet", "patchtst")
    }

    track = run_statistical_tests(results)["ganymede"]
    friedman = track.get("friedman")
    assert isinstance(friedman, dict)

    assert friedman.get("status") == "unavailable"
    assert friedman.get("reason") == "degenerate_friedman_input"
    assert friedman.get("statistic") is None
    assert friedman.get("p_value") is None
    assert json.dumps(friedman, allow_nan=False)


def test_script_statistics_preserve_fold_identity_and_reject_degenerate_output() -> None:
    folds = _folds("mae", {10: 1.0, 20: 2.0})
    values = fold_metric_values(folds, "mae")
    degenerate = friedman_test(
        {model: {0: 1.0, 1: 1.0, 2: 1.0} for model in ("a", "b", "c")}
    )

    assert values == {10: 1.0, 20: 2.0}
    assert degenerate["status"] == "unavailable"
    assert degenerate["reason"] == "degenerate_friedman_input"
    assert degenerate["statistic"] is None
    assert degenerate["p_value"] is None
    assert json.dumps(degenerate, allow_nan=False)


def test_academic_forecasting_keeps_valid_producer_rows(tmp_path: Path) -> None:
    report_dir = tmp_path / "reports" / "forecasting_performance_audit"
    report_dir.mkdir(parents=True)
    raw_rows = (
        "status,mode,model,mae,rmse,effective_mase,r2,r2_prod\n"
        "ok,multi_well,lstm,0.0,1.0,0.5,-0.2,-0.4\n"
    )
    weighted_rows = (
        "model,scenario_count,mean_mase,median_mase,mean_rank\n"
        "lstm,1,0.5,0.5,1.0\n"
    )
    _ = (report_dir / "forecasting_result_rows_with_effective_mase.csv").write_text(raw_rows)
    _ = (report_dir / "forecasting_mase_weighted_summary_effective.csv").write_text(weighted_rows)
    _ = (tmp_path / "reports" / "forecasting_borda.json").write_text(
        json.dumps({"cross_dataset": []}, allow_nan=False)
    )

    report = build_forecasting(tmp_path)
    summary = report.get("multi_well_summary")
    assert isinstance(summary, list)
    first = summary[0]
    assert isinstance(first, dict)

    assert len(summary) == 1
    assert first["model"] == "lstm"
    assert first["mae_mean"] == 0.0
    assert first["r2_prod_mean"] == -0.4
    rmse = first["rmse_mean"]
    assert isinstance(rmse, float)
    assert math.isfinite(rmse)
