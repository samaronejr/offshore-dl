from __future__ import annotations

import pandas as pd
import pytest

from offshore_dl.analysis.forecasting_pareto import (
    metric_preserved,
    pareto_campaign_summary,
    validate_evaluation_track,
)


def _row(profile: str, track: str, *, mae: float, rmse: float, mase: float, r2: float = 0.5):
    return {
        "status": "ok",
        "dataset": "ganymede",
        "horizon": 7,
        "mode": "multi_well",
        "well": "",
        "model": "lstm",
        "campaign_id": "campaign_a",
        "preprocessing_profile": profile,
        "evaluation_track": track,
        "mae": mae,
        "rmse": rmse,
        "mase": mase,
        "r2": r2,
        "r2_prod": r2,
    }


def test_metric_preserve_tolerance_is_strict_and_directional() -> None:
    assert metric_preserved("mae", 100.0, 100.09)
    assert not metric_preserved("mae", 100.0, 100.2)
    assert metric_preserved("r2", 0.5, 0.4999)
    assert not metric_preserved("r2", 0.5, 0.49)


def test_productive_only_gain_is_diagnostic_not_promoted() -> None:
    rows = pd.DataFrame(
        [
            _row("A0_current_baseline", "all_period", mae=10.0, rmse=20.0, mase=1.0),
            _row("A1_missing_robust", "all_period", mae=12.0, rmse=22.0, mase=1.2),
            _row("A1_missing_robust", "productive_filtered", mae=5.0, rmse=10.0, mase=0.5),
        ]
    )

    summary = pareto_campaign_summary(rows)

    assert summary.iloc[0]["status"] == "diagnostic_only"
    assert "all_period regression" in summary.iloc[0]["reason"]
    assert "mae" in summary.iloc[0]["all_period_regressions"]


def test_profile_promotes_only_when_all_period_gate_preserves_metrics() -> None:
    rows = pd.DataFrame(
        [
            _row("A0_current_baseline", "all_period", mae=10.0, rmse=20.0, mase=1.0),
            _row("A2_feature_bank", "all_period", mae=9.5, rmse=19.5, mase=0.95, r2=0.55),
            _row(
                "A2_feature_bank",
                "productive_filtered",
                mae=9.0,
                rmse=19.0,
                mase=0.9,
                r2=0.56,
            ),
        ]
    )

    summary = pareto_campaign_summary(rows)

    assert summary.iloc[0]["status"] == "promote"
    assert summary.iloc[0]["has_all_period"]
    assert summary.iloc[0]["has_productive_filtered"]


def test_missing_all_period_candidate_is_diagnostic_only_if_productive_exists() -> None:
    rows = pd.DataFrame(
        [
            _row("A0_current_baseline", "all_period", mae=10.0, rmse=20.0, mase=1.0),
            _row("A3_two_track_shutdown", "productive_filtered", mae=5.0, rmse=10.0, mase=0.5),
        ]
    )

    summary = pareto_campaign_summary(rows)

    assert summary.iloc[0]["status"] == "diagnostic_only"
    assert "matching all_period gate is missing" in summary.iloc[0]["reason"]


def test_campaign_scope_prevents_cross_campaign_baseline_cherry_pick() -> None:
    rows = pd.DataFrame(
        [
            {
                **_row(
                    "A0_current_baseline",
                    "all_period",
                    mae=10.0,
                    rmse=20.0,
                    mase=1.0,
                ),
                "campaign_id": "campaign_a",
            },
            {
                **_row(
                    "A1_missing_robust",
                    "all_period",
                    mae=8.0,
                    rmse=18.0,
                    mase=0.8,
                ),
                "campaign_id": "campaign_b",
            },
        ]
    )

    summary = pareto_campaign_summary(rows)

    assert summary.iloc[0]["campaign_id"] == "campaign_b"
    assert summary.iloc[0]["status"] == "incomplete"
    assert "missing all_period baseline" in summary.iloc[0]["reason"]


def test_legacy_blank_tracks_are_ignored_and_duplicates_do_not_promote() -> None:
    rows = pd.DataFrame(
        [
            _row("A0_current_baseline", "all_period", mae=10.0, rmse=20.0, mase=1.0),
            _row("A1_missing_robust", "all_period", mae=9.0, rmse=19.0, mase=0.9),
            _row("A1_missing_robust", "all_period", mae=8.0, rmse=18.0, mase=0.8),
            {
                **_row("A1_missing_robust", "", mae=1.0, rmse=2.0, mase=0.1),
                "campaign_id": "",
            },
        ]
    )

    summary = pareto_campaign_summary(rows)

    assert len(summary) == 1
    assert summary.iloc[0]["status"] == "incomplete"
    assert "duplicate artifacts" in summary.iloc[0]["reason"]
    assert "candidate_all_period" in summary.iloc[0]["duplicate_tracks"]


def test_evaluation_track_names_are_exact() -> None:
    assert validate_evaluation_track("all_period") == "all_period"
    with pytest.raises(ValueError, match="evaluation_track"):
        validate_evaluation_track("productive")
