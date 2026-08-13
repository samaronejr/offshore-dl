"""Tests for evaluation metrics registry."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from offshore_dl.evaluation.event_detection import EventDetectionInputError
from offshore_dl.evaluation.metrics import MetricRegistry, format_metrics
from offshore_dl.evaluation.scalar_metric import JsonObject


def _metric_float(metrics: JsonObject, name: str) -> float:
    value = metrics[name]
    assert isinstance(value, float)
    return value


# ═══════════════════════════════════════════════════════════════════
# Classification Metrics Tests
# ═══════════════════════════════════════════════════════════════════


class TestClassificationMetrics:
    """Tests for classification metric computation."""

    def test_perfect_predictions(self) -> None:
        targets = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
        preds = targets.copy()
        results = MetricRegistry.compute_classification(preds, targets)
        assert results["f1_macro"] == pytest.approx(1.0)
        assert results["accuracy"] == pytest.approx(1.0)

    def test_all_wrong_predictions(self) -> None:
        targets = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
        preds = np.array([1, 1, 1, 2, 2, 2, 0, 0, 0])
        results = MetricRegistry.compute_classification(preds, targets)
        assert results["f1_macro"] == pytest.approx(0.0)
        assert results["accuracy"] == pytest.approx(0.0)

    @pytest.mark.parametrize(
        ("predictions", "targets"),
        [
            (np.array([False, True]), np.array([0, 1], dtype=np.int64)),
            (np.array([0, 1], dtype=np.int64), np.array([False, True])),
            (np.array([0.0, 1.0]), np.array([0, 1], dtype=np.int64)),
            (np.array([0, 1], dtype=np.int64), np.array([0.0, 1.0])),
        ],
    )
    def test_auc_pr_rejects_non_integral_hard_labels(
        self,
        predictions: NDArray[np.generic],
        targets: NDArray[np.generic],
    ) -> None:
        with pytest.raises(EventDetectionInputError):
            _ = MetricRegistry.compute_classification(
                predictions,
                targets,
                class_labels=(0, 1),
            )

    def test_auc_pr_rejects_targets_outside_declared_classes(self) -> None:
        with pytest.raises(ValueError, match="targets"):
            _ = MetricRegistry.compute_classification(
                np.array([0, 0], dtype=np.int64),
                np.array([0, 2], dtype=np.int64),
                class_labels=(0, 1),
            )

    def test_has_required_keys(self) -> None:
        targets = np.array([0, 1, 2, 0, 1, 2])
        preds = np.array([0, 1, 2, 1, 1, 2])
        results = MetricRegistry.compute_classification(preds, targets)
        assert "f1_macro" in results
        assert "f1_weighted" in results
        assert "auc_pr" in results
        assert "accuracy" in results
        assert "edr" in results
        assert "edr_valid" in results
        assert "edr_event_count" in results
        assert "class_detection_rate" in results

    def test_binary_classification(self) -> None:
        targets = np.array([0, 0, 1, 1, 1])
        preds = np.array([0, 0, 1, 1, 0])
        results = MetricRegistry.compute_classification(preds, targets)
        macro_f1 = results["f1_macro"]
        assert isinstance(macro_f1, float)
        assert 0.0 < macro_f1 < 1.0

    def test_edr_with_instance_ids(self) -> None:
        targets = np.array([0, 1, 1, 2, 2, 0])
        preds = np.array(
            [0, 1, 0, 0, 0, 0]
        )  # detects event type 1, misses event type 2
        instance_ids = np.array(["i1", "i2", "i2", "i3", "i3", "i4"])
        results = MetricRegistry.compute_classification(
            preds, targets, instance_ids=instance_ids
        )
        # Event i2 (class 1): detected. Event i3 (class 2): not detected. EDR = 0.5
        assert results["edr"] == 0.5
        assert results["edr_event_count"] == 2
        assert results["edr_detected_event_count"] == 1
        assert results["class_detection_rate"] == 2 / 3

    def test_public_metrics_never_use_hard_labels_as_auc_scores(self) -> None:
        targets = np.array([0, 1, 2, 0, 1, 2])
        preds = np.array([0, 0, 2, 0, 1, 1])

        result = MetricRegistry.compute_classification(
            preds,
            targets,
            class_labels=(0, 1, 2),
        )

        assert result["auc_pr"] is None
        assert result["auc_pr_valid"] is False
        assert result["auc_pr_unavailable_reason"] == "prediction_scores_unavailable"


# ═══════════════════════════════════════════════════════════════════
# Forecasting Metrics Tests
# ═══════════════════════════════════════════════════════════════════


class TestForecastingMetrics:
    """Tests for forecasting metric computation."""

    def test_perfect_predictions(self) -> None:
        targets = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        preds = targets.copy()
        results = MetricRegistry.compute(
            "forecasting",
            preds,
            targets,
            observed_target_mask=np.ones(targets.shape, dtype=np.bool_),
        )
        assert results["mae"] == pytest.approx(0.0)
        assert results["rmse"] == pytest.approx(0.0)
        assert results["r2"] == pytest.approx(1.0)

    def test_constant_prediction_r2_zero(self) -> None:
        targets = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        preds = np.full_like(targets, targets.mean())
        results = MetricRegistry.compute(
            "forecasting",
            preds,
            targets,
            observed_target_mask=np.ones(targets.shape, dtype=np.bool_),
        )
        assert results["r2"] == pytest.approx(0.0, abs=0.05)

    def test_mae_known_value(self) -> None:
        targets = np.array([1.0, 2.0, 3.0, 4.0])
        preds = np.array([2.0, 3.0, 4.0, 5.0])  # all off by 1
        results = MetricRegistry.compute("forecasting", preds, targets)
        assert results["mae"] == pytest.approx(1.0)

    def test_has_required_keys(self) -> None:
        targets = np.random.randn(20)
        preds = targets + np.random.randn(20) * 0.1
        results = MetricRegistry.compute("forecasting", preds, targets)
        assert "mae" in results
        assert "rmse" in results
        assert "r2" in results
        assert "mase" in results

    def test_mase_with_seasonal_period(self) -> None:
        # Create data with perfect seasonal pattern
        targets = np.tile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 5)  # 35 values
        # Perfect seasonal naive prediction would match exactly
        preds = targets.copy()
        results = MetricRegistry.compute(
            "forecasting",
            preds,
            targets,
            seasonal_period=7,
            order=np.arange(len(targets)),
        )
        assert results["mase"] == pytest.approx(0.0)

    def test_mase_denominator_changes_with_configured_seasonal_period(self) -> None:
        predictions = np.array([12.0, 14.0])
        targets = np.array([10.0, 10.0])
        train = np.array([0.0, 2.0, 10.0, 12.0])
        order = np.arange(len(train))

        results = MetricRegistry.compute(
            "forecasting",
            predictions,
            targets,
            seasonal_period=2,
            y_train=train,
            y_train_order=order,
        )

        assert results["mase_naive_mae"] == pytest.approx(10.0)
        assert results["mase"] == pytest.approx(0.3)
        assert results["mase_seasonal_period"] == 2

    def test_r2_prod_productive_mask(self) -> None:
        predictions = np.array(
            [
                1.0,
                2.0,
                3.0,
                4.0,
                5.0,
                6.0,
                7.0,
                8.0,
                9.0,
                10.0,
                11.0,
                12.0,
                13.0,
                14.0,
                15.0,
                8.0,
                9.0,
                10.0,
            ]
        )
        targets = np.array(
            [
                1.1,
                1.9,
                3.2,
                3.8,
                5.1,
                5.9,
                7.2,
                7.8,
                9.1,
                9.9,
                11.2,
                11.8,
                13.1,
                13.9,
                15.2,
                0.0,
                0.0,
                0.0,
            ]
        )

        results = MetricRegistry.compute(
            "forecasting",
            predictions,
            targets,
            observed_target_mask=np.ones(targets.shape, dtype=np.bool_),
        )

        assert results["r2_prod"] is None
        assert results["r2_prod_valid"] is False
        assert results["r2_prod_reason"] == "production_state_missing"

    def test_negative_r2_not_clipped(self) -> None:
        """Negative R² values must not be clipped to 0."""
        predictions = np.ones(10) * 5.0
        targets = np.arange(10, dtype=float)

        results = MetricRegistry.compute(
            "forecasting",
            predictions,
            targets,
            observed_target_mask=np.ones(targets.shape, dtype=np.bool_),
        )

        assert _metric_float(results, "r2") < 0
        assert results["r2_valid"] is True

    def test_mase_uses_y_train(self) -> None:
        """MASE denominator should use y_train, not evaluation targets."""
        predictions = np.array([1.0, 2.0, 3.0])
        targets = np.array([1.1, 2.1, 3.1])
        y_train_small = np.array([0.0, 0.0, 0.0])
        y_train_normal = np.arange(1.0, 11.0)

        metrics_with_train = MetricRegistry.compute(
            "forecasting",
            predictions,
            targets,
            y_train=y_train_normal,
            y_train_order=np.arange(len(y_train_normal)),
        )
        metrics_with_small_train = MetricRegistry.compute(
            "forecasting",
            predictions,
            targets,
            y_train=y_train_small,
            y_train_order=np.arange(len(y_train_small)),
        )
        metrics_without_train = MetricRegistry.compute(
            "forecasting", predictions, targets
        )

        assert "mase" in metrics_with_train
        assert np.isfinite(_metric_float(metrics_with_train, "mase"))
        assert metrics_with_train["mase_denominator_source"] == "train_flat"
        assert metrics_with_train["mase_naive_mae"] == pytest.approx(7.0)
        assert metrics_with_train["mase_scale_n"] == 10
        assert metrics_with_train["mase_uses_y_train"] is True
        assert metrics_with_small_train["mase"] == pytest.approx(float("inf"))
        assert metrics_with_small_train["mase_naive_mae"] == pytest.approx(0.0)
        assert metrics_with_small_train["mase_scale_n"] == 3
        assert np.isnan(_metric_float(metrics_without_train, "mase"))
        assert metrics_without_train["mase_aggregation"] == "unavailable"
        assert metrics_without_train["mase_denominator_source"] == "missing_order"
        assert metrics_without_train["mase_uses_y_train"] is False

    def test_mase_train_flat_without_order_is_unavailable(self) -> None:
        """Train MASE must not use arbitrary y_train append order."""
        results = MetricRegistry.compute(
            "forecasting",
            np.array([1.0, 2.0, 3.0]),
            np.array([1.1, 2.1, 3.1]),
            seasonal_period=1,
            y_train=np.array([0.0, 1.0, 2.0, 3.0]),
        )

        assert np.isnan(_metric_float(results, "mase"))
        assert results["mase_aggregation"] == "unavailable"
        assert results["mase_denominator_source"] == "missing_order"
        assert np.isfinite(_metric_float(results, "mae"))
        assert np.isfinite(_metric_float(results, "rmse"))
        assert "r2" in results

    def test_mase_exposes_group_aware_aggregations(self) -> None:
        predictions = np.array([[3.0], [5.0], [11.0], [13.0]])
        targets = np.array([[2.0], [4.0], [10.0], [10.0]])
        groups = np.array(["a", "a", "b", "b"])
        y_train = np.array([[0.0], [1.0], [2.0], [3.0], [10.0], [12.0], [14.0], [16.0]])
        y_train_groups = np.array(["a", "a", "a", "a", "b", "b", "b", "b"])

        results = MetricRegistry.compute(
            "forecasting",
            predictions,
            targets,
            seasonal_period=1,
            y_train=y_train,
            groups=groups,
            y_train_groups=y_train_groups,
            y_train_order=np.array([0, 1, 2, 3, 0, 1, 2, 3]),
        )

        assert np.isnan(_metric_float(results, "mase_flat"))
        assert results["mase_group_macro"] == pytest.approx((1.0 + 1.0) / 2.0)
        assert results["mase_group_weighted"] == pytest.approx(1.0)
        assert results["mase"] == pytest.approx(results["mase_group_weighted"])
        assert results["mase_aggregation"] == "group_weighted"
        assert results["mase_denominator_source"] == "grouped_train"
        assert results["mase_naive_mae"] == pytest.approx(1.5)
        assert results["mase_group_macro_naive_mae"] == pytest.approx(1.5)
        assert results["mase_group_weighted_naive_mae"] == pytest.approx(1.5)
        assert results["mase_scale_n"] == 8
        assert results["mase_uses_y_train"] is True
        assert results["mase_definition_schema_version"] == 1

    def test_mase_flat_fallback_marks_provenance(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([1.0, 2.0, 3.0]),
            np.array([1.0, 2.5, 4.0]),
            seasonal_period=1,
            y_train=np.array([0.0, 1.0, 2.0, 3.0]),
            y_train_order=np.arange(4),
        )

        assert results["mase"] == pytest.approx(results["mase_flat"])
        assert results["mase_aggregation"] == "flat_fallback"
        assert results["mase_denominator_source"] == "train_flat"

    def test_mase_flat_zero_denominator_nonzero_error_is_inf(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([2.0, 2.0, 2.0]),
            np.array([1.0, 1.0, 1.0]),
            seasonal_period=1,
            y_train=np.ones(4),
            y_train_order=np.arange(4),
        )

        assert np.isinf(_metric_float(results, "mase_flat"))
        assert np.isinf(_metric_float(results, "mase"))
        assert results["mase_aggregation"] == "flat_fallback"

    def test_mase_flat_zero_denominator_perfect_forecast_is_zero(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([1.0, 1.0, 1.0]),
            np.array([1.0, 1.0, 1.0]),
            seasonal_period=1,
            y_train=np.ones(4),
            y_train_order=np.arange(4),
        )

        assert results["mase_flat"] == pytest.approx(0.0)
        assert results["mase"] == pytest.approx(0.0)

    def test_mase_flat_nan_remains_unavailable_when_group_metrics_absent(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]),
            np.array([[1.1, 2.1], [2.1, 3.1], [3.1, 4.1]]),
            seasonal_period=1,
            y_train=np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]),
        )

        assert np.isnan(_metric_float(results, "mase_flat"))
        assert np.isnan(_metric_float(results, "mase"))
        assert results["mase_aggregation"] == "unavailable"

    def test_mase_grouped_zero_denominator_nonzero_error_is_inf(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([[2.0], [2.0], [5.0], [5.0]]),
            np.array([[1.0], [1.0], [3.0], [3.0]]),
            seasonal_period=1,
            groups=np.array(["a", "a", "b", "b"]),
            y_train=np.array([[1.0], [1.0], [1.0], [3.0], [3.0], [3.0]]),
            y_train_groups=np.array(["a", "a", "a", "b", "b", "b"]),
            y_train_order=np.array([0, 1, 2, 0, 1, 2]),
        )

        assert np.isinf(_metric_float(results, "mase_group_macro"))
        assert np.isinf(_metric_float(results, "mase_group_weighted"))
        assert np.isinf(_metric_float(results, "mase"))

    def test_mase_grouped_zero_denominator_perfect_forecast_is_zero(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([[1.0], [1.0], [3.0], [3.0]]),
            np.array([[1.0], [1.0], [3.0], [3.0]]),
            seasonal_period=1,
            groups=np.array(["a", "a", "b", "b"]),
            y_train=np.array([[1.0], [1.0], [1.0], [3.0], [3.0], [3.0]]),
            y_train_groups=np.array(["a", "a", "a", "b", "b", "b"]),
            y_train_order=np.array([0, 1, 2, 0, 1, 2]),
        )

        assert results["mase_group_macro"] == pytest.approx(0.0)
        assert results["mase_group_weighted"] == pytest.approx(0.0)
        assert results["mase"] == pytest.approx(0.0)

    def test_mase_grouped_mixed_finite_and_inf_preserves_inf_aggregates(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([[2.0], [4.0], [11.0], [11.0]]),
            np.array([[1.0], [3.0], [10.0], [10.0]]),
            seasonal_period=1,
            groups=np.array(["finite", "finite", "zero", "zero"]),
            y_train=np.array([[0.0], [1.0], [2.0], [10.0], [10.0], [10.0]]),
            y_train_groups=np.array(["finite", "finite", "finite", "zero", "zero", "zero"]),
            y_train_order=np.array([0, 1, 2, 0, 1, 2]),
        )

        assert np.isinf(_metric_float(results, "mase_group_macro"))
        assert np.isinf(_metric_float(results, "mase_group_weighted"))
        assert np.isinf(_metric_float(results, "mase"))
        assert results["mase_aggregation"] == "group_weighted"

    def test_grouped_mase_sorts_training_denominator_by_order(self) -> None:
        predictions = np.array([[3.0], [5.0], [11.0], [13.0]])
        targets = np.array([[2.0], [4.0], [10.0], [10.0]])
        groups = np.array(["a", "a", "b", "b"])

        sorted_result = MetricRegistry.compute(
            "forecasting",
            predictions,
            targets,
            seasonal_period=1,
            y_train=np.array([[0.0], [1.0], [2.0], [10.0], [12.0], [14.0]]),
            y_train_groups=np.array(["a", "a", "a", "b", "b", "b"]),
            y_train_order=np.array([0, 1, 2, 0, 1, 2]),
            groups=groups,
        )
        shuffled_result = MetricRegistry.compute(
            "forecasting",
            predictions,
            targets,
            seasonal_period=1,
            y_train=np.array([[2.0], [0.0], [1.0], [14.0], [10.0], [12.0]]),
            y_train_groups=np.array(["a", "a", "a", "b", "b", "b"]),
            y_train_order=np.array([2, 0, 1, 2, 0, 1]),
            groups=groups,
        )

        assert shuffled_result["mase_group_weighted"] == pytest.approx(
            sorted_result["mase_group_weighted"]
        )
        assert shuffled_result["mase"] == pytest.approx(
            shuffled_result["mase_group_weighted"]
        )
        assert shuffled_result["mase_denominator_source"] == "grouped_train"

    def test_grouped_mase_without_training_order_is_unavailable(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([[3.0], [5.0], [11.0], [13.0]]),
            np.array([[2.0], [4.0], [10.0], [10.0]]),
            seasonal_period=1,
            groups=np.array(["a", "a", "b", "b"]),
            y_train=np.array([[0.0], [1.0], [2.0], [10.0], [12.0], [14.0]]),
            y_train_groups=np.array(["a", "a", "a", "b", "b", "b"]),
        )

        assert np.isnan(_metric_float(results, "mase_group_macro"))
        assert np.isnan(_metric_float(results, "mase_group_weighted"))
        assert np.isnan(_metric_float(results, "mase"))
        assert results["mase_aggregation"] == "unavailable"

    def test_grouped_mase_with_missing_group_ids_is_unavailable(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([[1.0], [2.0], [3.0], [4.0]]),
            np.array([[1.0], [2.0], [3.0], [4.0]]),
            seasonal_period=1,
            groups=np.array(["a", None, "a", None], dtype=object),
            order=np.array([0, 1, 2, 3]),
        )

        assert np.isnan(_metric_float(results, "mase_group_macro"))
        assert np.isnan(_metric_float(results, "mase_group_weighted"))
        assert np.isnan(_metric_float(results, "mase"))
        assert results["mase_aggregation"] == "unavailable"

    def test_missing_eval_group_ids_prevent_flat_train_fallback(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([[1.0], [2.0], [3.0], [4.0]]),
            np.array([[1.0], [2.0], [3.0], [4.0]]),
            seasonal_period=1,
            groups=np.array(["a", None, "a", None], dtype=object),
            order=np.array([0, 1, 2, 3]),
            y_train=np.array([[0.0], [1.0], [2.0], [3.0]]),
            y_train_order=np.array([0, 1, 2, 3]),
        )

        assert np.isnan(_metric_float(results, "mase_flat"))
        assert np.isnan(_metric_float(results, "mase"))
        assert results["mase_denominator_source"] == "missing_group"
        assert results["mase_aggregation"] == "unavailable"

    def test_grouped_mase_with_missing_training_group_ids_is_unavailable(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([[1.0], [2.0], [3.0], [4.0]]),
            np.array([[1.0], [2.0], [3.0], [4.0]]),
            seasonal_period=1,
            groups=np.array(["a", "a", "b", "b"], dtype=object),
            y_train=np.array([[0.0], [1.0], [10.0], [11.0]]),
            y_train_groups=np.array(["a", None, "b", "b"], dtype=object),
            y_train_order=np.array([0, 1, 0, 1]),
        )

        assert np.isnan(_metric_float(results, "mase_group_macro"))
        assert np.isnan(_metric_float(results, "mase_group_weighted"))
        assert np.isnan(_metric_float(results, "mase"))
        assert results["mase_aggregation"] == "unavailable"

    def test_mase_does_not_flatten_multigroup_training_series(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([[1.0], [2.0]]),
            np.array([[1.1], [2.1]]),
            seasonal_period=1,
            y_train=np.array([[0.0], [1.0], [10.0], [11.0]]),
            y_train_groups=np.array(["a", "a", "b", "b"]),
            y_train_order=np.array([0, 1, 0, 1]),
        )

        assert np.isnan(_metric_float(results, "mase_flat"))
        assert results["mase_denominator_source"] == "multi_group_flat_unavailable"
        assert np.isnan(_metric_float(results, "mase"))

    def test_mase_does_not_ravel_multihorizon_windows_into_denominator(self) -> None:
        results = MetricRegistry.compute(
            "forecasting",
            np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]),
            np.array([[1.1, 2.1], [2.1, 3.1], [3.1, 4.1]]),
            seasonal_period=1,
            y_train=np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]]),
        )

        assert np.isnan(_metric_float(results, "mase_flat"))
        assert np.isnan(_metric_float(results, "mase"))
        assert results["mase_denominator_source"] == "missing_order"


# ═══════════════════════════════════════════════════════════════════
# Anomaly Metrics Tests
# ═══════════════════════════════════════════════════════════════════


class TestAnomalyMetrics:
    """Tests for anomaly detection metric computation."""

    def test_perfect_reconstruction(self) -> None:
        targets = np.random.randn(50, 11)
        preds = targets.copy()
        results = MetricRegistry.compute_anomaly(preds, targets)
        assert results["error_mean"] == pytest.approx(0.0)
        assert results["error_std"] == pytest.approx(0.0)

    def test_has_required_keys(self) -> None:
        targets = np.random.randn(50, 11)
        preds = targets + np.random.randn(50, 11) * 0.1
        results = MetricRegistry.compute_anomaly(preds, targets)
        assert "error_mean" in results
        assert "error_std" in results
        assert "error_p50" in results
        assert "error_p95" in results
        assert "error_p99" in results

    def test_percentiles_order(self) -> None:
        targets = np.random.randn(100, 11)
        preds = targets + np.random.randn(100, 11) * 0.5
        results = MetricRegistry.compute_anomaly(preds, targets)
        assert results["error_p50"] <= results["error_p95"]
        assert results["error_p95"] <= results["error_p99"]

    def test_1d_errors(self) -> None:
        targets = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        preds = np.array([1.5, 2.5, 3.5, 4.5, 5.5])
        results = MetricRegistry.compute_anomaly(preds, targets)
        assert results["error_mean"] == pytest.approx(0.5)

    def test_2d_errors_are_per_sample_feature_rmse(self) -> None:
        targets = np.zeros((2, 2))
        preds = np.array([[3.0, 4.0], [0.0, 0.0]])
        results = MetricRegistry.compute_anomaly(preds, targets)
        assert results["error_mean"] == pytest.approx(np.sqrt(12.5) / 2.0)
        assert "timestep_error_mean" not in results

    def test_3d_errors_are_per_window_and_timestep_rmse(self) -> None:
        targets = np.zeros((2, 2, 2))
        preds = np.array(
            [
                [[3.0, 4.0], [0.0, 0.0]],
                [[0.0, 0.0], [0.0, 0.0]],
            ]
        )
        results = MetricRegistry.compute_anomaly(preds, targets)
        assert results["error_mean"] == pytest.approx(1.25)
        timestep_error_mean = results.get("timestep_error_mean")
        assert isinstance(timestep_error_mean, float)
        assert timestep_error_mean == pytest.approx(np.sqrt(12.5) / 4.0)


# ═══════════════════════════════════════════════════════════════════
# Format Tests
# ═══════════════════════════════════════════════════════════════════


class TestFormatMetrics:
    """Tests for metric formatting."""

    def test_format_produces_string(self) -> None:
        results = {"mae": 0.5, "rmse": 0.7}
        output = format_metrics(results, task="forecasting")
        assert isinstance(output, str)
        assert "mae" in output

    def test_unknown_task_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown task"):
            _ = MetricRegistry.compute("unknown", np.array([1]), np.array([1]))


def test_production_forecasting_metric_calls_pass_explicit_seasonal_period() -> None:
    repo = Path(__file__).resolve().parents[1]
    production_files = [
        repo / "src/offshore_dl/training/experiment.py",
        repo / "scripts/sweep_utils.py",
        repo / "src/offshore_dl/evaluation/check.py",
    ]

    missing = [str(path.relative_to(repo)) for path in production_files if not path.exists()]
    assert not missing, f"Missing production metric file(s): {missing}"

    offenders: list[str] = []
    for path in production_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "compute":
                continue
            value = node.func.value
            if not isinstance(value, ast.Name) or value.id != "MetricRegistry":
                continue
            if not node.args:
                continue
            task_arg = node.args[0]
            if not isinstance(task_arg, ast.Constant) or task_arg.value != "forecasting":
                continue
            keyword_names = {kw.arg for kw in node.keywords}
            if "seasonal_period" not in keyword_names:
                offenders.append(f"{path.relative_to(repo)}:{node.lineno}")

    assert offenders == []


def test_ganymede_writer_forecasting_metric_calls_pass_denominator_context() -> None:
    repo = Path(__file__).resolve().parents[1]
    writer_files = [
        repo / "scripts/run_ganymede_chronos_finetune.py",
        repo / "scripts/run_ganymede_ensemble.py",
    ]
    required_keywords = {
        "seasonal_period",
        "y_train",
        "groups",
        "y_train_groups",
        "order",
        "y_train_order",
    }

    offenders: list[str] = []
    for path in writer_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Attribute):
                continue
            if node.func.attr != "compute":
                continue
            value = node.func.value
            if not isinstance(value, ast.Name) or value.id != "MetricRegistry":
                continue
            if not node.args:
                continue
            task_arg = node.args[0]
            if not isinstance(task_arg, ast.Constant) or task_arg.value != "forecasting":
                continue
            keyword_names = {kw.arg for kw in node.keywords}
            missing = sorted(required_keywords - keyword_names)
            if missing:
                offenders.append(
                    f"{path.relative_to(repo)}:{node.lineno} missing {','.join(missing)}"
                )

    assert offenders == []


# ═══════════════════════════════════════════════════════════════════
# Confusion Matrix Tests
# ═══════════════════════════════════════════════════════════════════


class TestConfusionMatrix:
    """Tests for confusion matrix in classification metrics."""

    def test_confusion_matrix_present(self) -> None:
        preds = np.array([0, 1, 2, 0, 1, 2])
        targets = np.array([0, 1, 2, 0, 1, 2])
        results = MetricRegistry.compute_classification(preds, targets)
        assert "confusion_matrix" in results
        assert "class_labels" in results

    def test_perfect_confusion_matrix(self) -> None:
        preds = np.array([0, 0, 1, 1, 2, 2])
        targets = np.array([0, 0, 1, 1, 2, 2])
        results = MetricRegistry.compute_classification(preds, targets)
        cm = np.array(results["confusion_matrix"])
        # Perfect: diagonal only
        assert np.trace(cm) == len(preds)
        assert cm.sum() - np.trace(cm) == 0

    def test_confusion_matrix_shape(self) -> None:
        preds = np.array([0, 1, 2, 3, 4])
        targets = np.array([0, 1, 2, 3, 4])
        results = MetricRegistry.compute_classification(preds, targets)
        cm = results["confusion_matrix"]
        assert isinstance(cm, list)
        assert len(cm) == 5
        first_row = cm[0]
        assert isinstance(first_row, list)
        assert len(first_row) == 5

    def test_confusion_matrix_serializable(self) -> None:
        """Confusion matrix should be JSON-serializable (list of lists)."""
        import json

        preds = np.array([0, 1, 0, 1])
        targets = np.array([0, 0, 1, 1])
        results = MetricRegistry.compute_classification(preds, targets)
        # Should not raise
        _ = json.dumps(results["confusion_matrix"], allow_nan=False)
        _ = json.dumps(results["class_labels"], allow_nan=False)
