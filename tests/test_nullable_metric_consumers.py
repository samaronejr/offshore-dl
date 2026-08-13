from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from offshore_dl.analysis.compare import get_metric_value
from offshore_dl.analysis.fkmad_a1_common import (
    DecisionInputError,
    JsonObject,
    load_json_object,
)
from offshore_dl.analysis.fkmad_a3_metrics import seed_f1_values
from offshore_dl.analysis.fkmad_confirmatory_metrics import metric_stats
from offshore_dl.evaluation import aggregation
from offshore_dl.evaluation.aggregation import (
    CvAggregate,
    CvAggregateInput,
    MetricInputValue,
    aggregate_scalar_fold_metrics,
    direct_metric_summary,
    format_cv_metrics,
    format_direct_metrics,
)


def test_json_object_loader_rejects_non_object_root(tmp_path: Path) -> None:
    path = tmp_path / "invalid-root.json"
    _ = path.write_text("[]")

    with pytest.raises(DecisionInputError, match="expected JSON object"):
        _ = load_json_object(path)


def test_characterization_flat_family_preserves_finite_signed_values() -> None:
    aggregate = aggregate_scalar_fold_metrics(
        [
            {"metrics": {"score": 1.5}},
            {"metrics": {"score": 0.0}},
            {"metrics": {"score": -0.75}},
        ]
    )

    assert aggregate["score_mean"] == 0.25
    assert aggregate["score_valid_count"] == 3
    assert aggregate["score_coverage"] == 1.0


def test_characterization_compare_preserves_measured_zero() -> None:
    result = {
        "aggregate": aggregate_scalar_fold_metrics(
            [{"metrics": {"mae": 0.0}}, {"metrics": {"mae": 0.0}}]
        )
    }

    assert get_metric_value(result, "mae") == 0.0


def test_characterization_compare_preserves_finite_negative_r2() -> None:
    result = {"test_metrics": {"r2": -0.42}}

    assert get_metric_value(result, "r2") == -0.42


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        (None, "null_metric"),
        (True, "boolean_metric"),
        ("0.7", "invalid_metric"),
        ({"value": 0.7, "valid": True}, "nested_metric_payload"),
        (math.nan, "nan"),
        (math.inf, "inf"),
        (-math.inf, "inf"),
    ],
)
def test_direct_metric_matrix_fails_closed(
    value: MetricInputValue, reason: str
) -> None:
    result = aggregation.read_direct_metric({"score": value}, "score")

    assert result.value is None
    assert result.unavailable_reason is not None
    assert reason in result.unavailable_reason
    assert json.dumps({"score": result.value}, allow_nan=False)


def test_direct_metric_requires_reason_when_explicitly_invalid() -> None:
    result = aggregation.read_direct_metric(
        {"r2": None, "r2_valid": False, "r2_unavailable_reason": None}, "r2"
    )

    assert result.value is None
    assert result.unavailable_reason == "missing_unavailable_reason"


def _valid_family(values: list[MetricInputValue]) -> CvAggregate:
    folds = [{"metrics": {"score": value}} for value in values]
    return dict(aggregate_scalar_fold_metrics(folds))


@pytest.mark.parametrize(
    "aggregate",
    [
        None,
        {},
        {"score": {"value": 1.0, "valid": True}},
        {**_valid_family([1.0, 2.0]), "score_mean": True},
        {**_valid_family([1.0, 2.0]), "score_mean": "1.5"},
        {**_valid_family([1.0, 2.0]), "score_mean": math.nan},
        {**_valid_family([1.0, 2.0]), "score_valid_count": -1},
        {**_valid_family([1.0, 2.0]), "score_missing_count": 1},
        _valid_family([1.0, None]),
    ],
)
def test_cv_mean_matrix_excludes_unusable_family(
    aggregate: CvAggregateInput,
) -> None:
    result = aggregation.read_cv_metric(aggregate, "score", statistic="mean")

    assert result.value is None
    assert result.unavailable_reason


def test_cv_family_rejects_missing_sibling_and_missing_reason() -> None:
    missing_sibling = _valid_family([1.0, 2.0])
    del missing_sibling["score_coverage"]
    missing_reason = _valid_family([1.0])
    missing_reason["score_unavailable_reason"] = None

    sibling_result = aggregation.read_cv_metric(missing_sibling, "score")
    reason_result = aggregation.read_cv_metric(missing_reason, "score")

    assert sibling_result.unavailable_reason is not None
    assert reason_result.unavailable_reason is not None
    assert "missing_sibling_fields" in sibling_result.unavailable_reason
    assert "invalid_unavailable_reason" in reason_result.unavailable_reason


def test_singleton_mean_is_usable_but_std_is_unavailable() -> None:
    aggregate = _valid_family([2.5])

    mean_result = aggregation.read_cv_metric(aggregate, "score", statistic="mean")
    std_result = aggregation.read_cv_metric(aggregate, "score", statistic="std")

    assert mean_result.value == 2.5
    assert std_result.value is None
    assert std_result.unavailable_reason == "insufficient_valid_folds_for_dispersion"


def test_reason_aware_formatter_never_substitutes_zero() -> None:
    result = aggregation.read_direct_metric({"mae": None}, "mae")

    rendered = aggregation.format_metric(result, precision=3)

    assert rendered == "N/A (null_metric)"
    assert rendered != "0.000"


def test_metric_summary_helpers_preserve_signed_values_and_reasons() -> None:
    metrics = {"mae": 0.0, "rmse": None, "r2": -0.42}

    summary = direct_metric_summary(metrics, ("mae", "rmse", "r2"))
    rendered = format_direct_metrics(metrics, ("mae", "rmse", "r2"), precision=2)
    missing_cv = format_cv_metrics(None, ("mae",), precision=2)

    assert summary["mae"] == 0.0
    assert summary["mae_valid"] is True
    assert summary["r2"] == -0.42
    assert summary["rmse"] is None
    assert summary["rmse_valid"] is False
    assert summary["rmse_unavailable_reason"] == "null_metric"
    assert rendered == "mae=0.00, rmse=N/A (null_metric), r2=-0.42"
    assert missing_cv == "mae_mean=N/A (missing_cv_aggregate)"
    assert json.dumps(summary, allow_nan=False)


def test_a3_seed_collection_preserves_measured_zero() -> None:
    report: JsonObject = {
        "seeds": [{"seed": 41, "test_metrics": {"f1_macro": 0.0}}]
    }

    assert seed_f1_values(report) == [0.0]


def test_singleton_confirmatory_stats_do_not_fabricate_zero_std() -> None:
    stats = metric_stats([0.75])

    assert stats["std"] is None
    assert stats["unavailable_reason"] == "insufficient_valid_folds_for_dispersion"
