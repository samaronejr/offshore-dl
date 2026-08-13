from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from omegaconf import OmegaConf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from offshore_dl.evaluation.aggregation import aggregate_scalar_fold_metrics
from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.utils.config import load_merged_config
from offshore_dl.utils.serialization import make_serializable_mapping


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def test_observed_and_productive_metrics_use_the_declared_raw_populations() -> None:
    policy = {
        "schema_version": 1,
        "state_domain": ["productive", "nonproductive", "unknown"],
        "unknown_action": "exclude",
        "granularity": "forecast_point",
        "source": {
            "identity": "allocated_gas_volume_mmscf_daily",
            "column": "ALLOC_GAS_VOL_MMSCF",
            "unit": "MMSCF/day",
        },
        "target": {
            "identity": "allocated_gas_volume_mmscf_daily",
            "column": "ALLOC_GAS_VOL_MMSCF",
            "unit": "MMSCF/day",
        },
        "comparison": {"operator": "greater_than", "threshold": 0.0},
        "temporal_rule": "pointwise",
        "equality_rule": "nonproductive",
        "below_threshold_rule": "nonproductive",
        "nonfinite_rule": "unknown",
        "overlapping_window_policy": (
            "repeat_physical_point_with_distinct_forecast_origin"
        ),
    }
    targets = np.array([[0.0, 0.005, 1.0, 2.0], [0.0, 3.0, 4.0, np.nan]])
    predictions = np.array([[0.0, 4.0, -2.0, 5.0], [9.0, 0.0, 8.0, 1.0e9]])
    observed = np.isfinite(targets)
    states = np.array(
        [
            ["nonproductive", "productive", "productive", "productive"],
            ["nonproductive", "productive", "productive", "unknown"],
        ]
    )
    point_identity = [
        {
            "logical_sample_id": f"well-a:origin-{row}",
            "forecast_origin_id": f"well-a:{row}",
            "position": row * targets.shape[1] + offset,
            "horizon_offset": offset,
        }
        for row in range(targets.shape[0])
        for offset in range(targets.shape[1])
    ]

    result = MetricRegistry.compute_forecasting(
        predictions,
        targets,
        observed_target_mask=observed,
        production_state=states,
        forecast_point_identity=point_identity,
        production_state_policy=policy,
        production_state_source=(
            "configs/data/ganymede.yaml:data.production_state_policy"
        ),
        split_fingerprint="s" * 64,
        data_fingerprint="d" * 64,
        raw_target_identity="allocated_gas_volume_mmscf_daily",
        raw_target_unit="MMSCF/day",
    )

    productive = observed & (states == "productive")
    expected_observed_targets = targets[observed]
    expected_observed_predictions = predictions[observed]
    expected_productive_targets = targets[productive]
    expected_productive_predictions = predictions[productive]

    assert result["mae"] == pytest.approx(
        mean_absolute_error(expected_observed_targets, expected_observed_predictions)
    )
    assert result["mae_valid"] is True
    assert result["mae_reason"] is None
    assert result["rmse"] == pytest.approx(
        np.sqrt(
            mean_squared_error(
                expected_observed_targets,
                expected_observed_predictions,
            )
        )
    )
    assert result["rmse_valid"] is True
    assert result["rmse_reason"] is None
    assert result["r2"] == pytest.approx(
        r2_score(expected_observed_targets, expected_observed_predictions)
    )
    assert result["r2_prod"] == pytest.approx(
        r2_score(expected_productive_targets, expected_productive_predictions)
    )
    assert result["r2_valid"] is True
    assert result["r2_reason"] is None
    assert result["r2_prod_valid"] is True
    assert result["r2_prod_reason"] is None
    assert float(result["r2_prod"]) < 0.0

    evidence = result["forecasting_metric_evidence"]
    assert isinstance(evidence, dict)
    assert evidence["observed_sample_count"] == int(observed.sum())
    assert evidence["productive_sample_count"] == int(productive.sum())
    assert evidence["observed_target_variance"] == pytest.approx(
        np.var(expected_observed_targets, ddof=0)
    )
    assert evidence["productive_target_variance"] == pytest.approx(
        np.var(expected_productive_targets, ddof=0)
    )
    assert evidence["productive_fraction"] == pytest.approx(
        productive.sum() / observed.sum()
    )
    assert evidence["productive_mask"] == productive.ravel().tolist()
    assert evidence["observed_predictions"] == expected_observed_predictions.tolist()
    assert evidence["observed_targets"] == expected_observed_targets.tolist()
    assert evidence["productive_predictions"] == expected_productive_predictions.tolist()
    assert evidence["productive_targets"] == expected_productive_targets.tolist()
    assert evidence["productive_mask_policy_hash"] == _canonical_sha256(policy)
    assert evidence["productive_mask_hash"] != evidence["productive_mask_policy_hash"]

    changed_outside = predictions.copy()
    changed_outside[~observed] = -1.0e12
    changed = MetricRegistry.compute_forecasting(
        changed_outside,
        targets,
        observed_target_mask=observed,
        production_state=states,
        forecast_point_identity=point_identity,
        production_state_policy=policy,
        production_state_source=(
            "configs/data/ganymede.yaml:data.production_state_policy"
        ),
        split_fingerprint="s" * 64,
        data_fingerprint="d" * 64,
        raw_target_identity="allocated_gas_volume_mmscf_daily",
        raw_target_unit="MMSCF/day",
    )
    assert changed["mae"] == result["mae"]
    assert changed["rmse"] == result["rmse"]
    assert changed["r2"] == result["r2"]
    assert changed["r2_prod"] == result["r2_prod"]

    serializable = make_serializable_mapping(result)
    json.dumps(serializable, allow_nan=False)


def test_checked_in_forecasting_policies_are_complete_and_hash_only_policy() -> None:
    expected_targets = {
        "ganymede": ("allocated_gas_volume_mmscf_daily", "MMSCF/day"),
        "spe_berg": ("gas_volume_mmscf_daily", "MMscf/day"),
        "volve": ("bore_oil_volume_sm3_daily", "Sm3/day"),
        "inner_mongolia": ("daily_gas_volume_1e4m3", "10^4 m3/day"),
    }
    for dataset, (identity, unit) in expected_targets.items():
        cfg = load_merged_config(
            "configs/base.yaml",
            f"configs/data/{dataset}.yaml",
        )
        policy = cfg.data.production_state_policy
        payload = OmegaConf.to_container(policy, resolve=True)
        assert isinstance(payload, dict)
        assert payload["schema_version"] == 1
        assert payload["state_domain"] == [
            "productive",
            "nonproductive",
            "unknown",
        ]
        assert payload["unknown_action"] == "exclude"
        assert payload["granularity"] == "forecast_point"
        assert payload["source"]["identity"] == identity
        assert payload["target"]["identity"] == identity
        assert payload["source"]["unit"] == unit
        assert payload["target"]["unit"] == unit
        assert payload["comparison"]["operator"] == "greater_than"
        assert payload["comparison"]["threshold"] == 0.0
        assert payload["temporal_rule"] == "pointwise"
        assert payload["equality_rule"] == "nonproductive"
        assert payload["below_threshold_rule"] == "nonproductive"
        assert payload["nonfinite_rule"] == "unknown"
        assert payload["overlapping_window_policy"] == (
            "repeat_physical_point_with_distinct_forecast_origin"
        )

        policy_hash = _canonical_sha256(payload)
        whole_config_hash = _canonical_sha256(
            OmegaConf.to_container(cfg.data, resolve=True)
        )
        assert policy_hash != whole_config_hash


@pytest.mark.parametrize(
    ("targets", "states", "expected_reason"),
    [
        (np.array([1.0]), np.array(["productive"]), "fewer_than_two_selected_points"),
        (
            np.array([2.0, 2.0]),
            np.array(["productive", "productive"]),
            "zero_target_variance",
        ),
        (
            np.array([1.0, 2.0]),
            np.array(["unknown", "unknown"]),
            "unknown_only_productive_population",
        ),
        (
            np.array([1.0, 2.0]),
            np.array(["nonproductive", "nonproductive"]),
            "no_productive_rows",
        ),
    ],
)
def test_productive_r2_unavailability_never_falls_back_or_substitutes_zero(
    targets: np.ndarray,
    states: np.ndarray,
    expected_reason: str,
) -> None:
    policy = {
        "source": {"identity": "raw", "unit": "u"},
        "target": {"identity": "raw", "unit": "u"},
    }
    result = MetricRegistry.compute_forecasting(
        targets + 1.0,
        targets,
        observed_target_mask=np.ones(targets.shape, dtype=np.bool_),
        production_state=states,
        forecast_point_identity=[
            {
                "logical_sample_id": f"sample-{index}",
                "forecast_origin_id": "origin",
                "position": index,
                "horizon_offset": index,
            }
            for index in range(targets.size)
        ],
        production_state_policy=policy,
        production_state_source="config",
        split_fingerprint="split",
        data_fingerprint="data",
        raw_target_identity="raw",
        raw_target_unit="u",
    )

    assert result["r2_prod"] is None
    assert result["r2_prod_valid"] is False
    assert result["r2_prod_reason"] == expected_reason


def test_masks_identity_order_and_provenance_are_fail_closed() -> None:
    targets = np.array([1.0, 2.0, 3.0])
    predictions = np.array([1.0, 2.0, 4.0])
    policy = {
        "source": {"identity": "raw", "unit": "u"},
        "target": {"identity": "raw", "unit": "u"},
    }
    identities = [
        {
            "logical_sample_id": f"sample-{index}",
            "forecast_origin_id": "origin",
            "position": index,
            "horizon_offset": index,
        }
        for index in range(3)
    ]
    common = {
        "production_state": np.array(
            ["productive", "nonproductive", "productive"]
        ),
        "forecast_point_identity": identities,
        "production_state_policy": policy,
        "production_state_source": "config",
        "split_fingerprint": "split",
        "data_fingerprint": "data",
        "raw_target_identity": "raw",
        "raw_target_unit": "u",
    }

    missing_mask = MetricRegistry.compute_forecasting(predictions, targets, **common)
    assert missing_mask["r2"] is None
    assert missing_mask["r2_reason"] == "observed_target_mask_missing"
    assert missing_mask["r2_prod"] is None
    assert missing_mask["r2_prod_reason"] == "observed_target_mask_missing"

    nonfinite_targets = targets.copy()
    nonfinite_targets[-1] = np.nan
    required_mask = MetricRegistry.compute_forecasting(
        predictions,
        nonfinite_targets,
        **common,
    )
    assert required_mask["r2"] is None
    assert required_mask["r2_reason"] == "observed_target_mask_missing"

    flipped = MetricRegistry.compute_forecasting(
        predictions,
        targets,
        observed_target_mask=np.array([True, False, True]),
        **common,
    )
    assert flipped["r2"] is None
    assert flipped["r2_reason"] == "observed_target_mask_state_mismatch"

    reordered = [dict(value) for value in reversed(identities)]
    reordered_result = MetricRegistry.compute_forecasting(
        predictions,
        targets,
        observed_target_mask=np.ones(3, dtype=np.bool_),
        **{**common, "forecast_point_identity": reordered},
    )
    assert reordered_result["r2_prod"] is None
    assert reordered_result["r2_prod_reason"] == (
        "forecast_point_identity_misaligned"
    )

    mismatch = MetricRegistry.compute_forecasting(
        predictions,
        targets,
        observed_target_mask=np.ones(3, dtype=np.bool_),
        **{**common, "raw_target_identity": "wrong"},
    )
    assert mismatch["r2_prod"] is None
    assert mismatch["r2_prod_reason"] == "production_state_source_policy_mismatch"


def test_nonfinite_selected_prediction_is_unavailable_and_cv_ignores_evidence() -> None:
    result = MetricRegistry.compute_forecasting(
        np.array([1.0, np.inf]),
        np.array([1.0, 2.0]),
        observed_target_mask=np.ones(2, dtype=np.bool_),
        production_state=np.array(["productive", "productive"]),
        forecast_point_identity=[
            {
                "logical_sample_id": f"sample-{index}",
                "forecast_origin_id": "origin",
                "position": index,
                "horizon_offset": index,
            }
            for index in range(2)
        ],
        production_state_policy={
            "source": {"identity": "raw", "unit": "u"},
            "target": {"identity": "raw", "unit": "u"},
        },
        production_state_source="config",
        split_fingerprint="split",
        data_fingerprint="data",
        raw_target_identity="raw",
        raw_target_unit="u",
    )
    assert result["r2"] is None
    assert result["r2_reason"] == "nonfinite_selected_prediction"
    assert result["r2_prod"] is None
    assert result["r2_prod_reason"] == "nonfinite_selected_prediction"

    aggregate = aggregate_scalar_fold_metrics(
        [
            {
                "metrics": {
                    "r2": 0.5,
                    "forecasting_metric_evidence": {
                        "productive_fraction": 0.1,
                        "productive_mask_hash": "a" * 64,
                    },
                }
            },
            {
                "metrics": {
                    "r2": -0.5,
                    "forecasting_metric_evidence": {
                        "productive_fraction": 0.9,
                        "productive_mask_hash": "b" * 64,
                    },
                }
            },
        ],
        metric_names=("r2", "r2_prod"),
    )
    assert aggregate["r2_mean"] == pytest.approx(0.0)
    assert all("productive_fraction" not in key for key in aggregate)
    assert all("productive_mask_hash" not in key for key in aggregate)
