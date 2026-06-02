from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from offshore_dl.data.forecasting_transforms import build_causal_feature_bank


def test_target_lags_use_only_past_values() -> None:
    frame = pd.DataFrame({"target": np.arange(10, dtype=float)})

    features = build_causal_feature_bank(
        frame,
        target_col="target",
        lags=(1, 3),
        rolling_windows=(),
        pct_change_periods=(),
        fourier_periods=(),
    )

    assert np.isnan(features.loc[0, "target__lag_1"])
    assert "target" not in features.columns
    assert features.loc[5, "target__lag_1"] == pytest.approx(4.0)
    assert features.loc[5, "target__lag_3"] == pytest.approx(2.0)
    assert features.loc[5, "target__lag_1"] != frame.loc[5, "target"]


def test_target_column_can_be_retained_only_when_explicit() -> None:
    frame = pd.DataFrame({"target": [1.0, 2.0], "exogenous": [10.0, 20.0]})

    features = build_causal_feature_bank(
        frame,
        target_col="target",
        lags=(1,),
        rolling_windows=(),
        pct_change_periods=(),
        fourier_periods=(),
        include_target=True,
    )

    assert "target" in features.columns
    assert "exogenous" in features.columns


def test_target_rolling_features_shift_before_rolling() -> None:
    frame = pd.DataFrame({"target": [10.0, 20.0, 30.0, 40.0]})

    features = build_causal_feature_bank(
        frame,
        target_col="target",
        lags=(),
        rolling_windows=(2,),
        pct_change_periods=(),
        fourier_periods=(),
    )

    assert features.loc[0, "target__roll_mean_2"] != features.loc[0, "target__roll_mean_2"]
    assert features.loc[1, "target__roll_mean_2"] == pytest.approx(10.0)
    assert features.loc[2, "target__roll_mean_2"] == pytest.approx(15.0)
    assert features.loc[3, "target__roll_max_2"] == pytest.approx(30.0)


def test_pct_change_uses_shifted_target_history() -> None:
    frame = pd.DataFrame({"target": [1.0, 2.0, 4.0, 8.0]})

    features = build_causal_feature_bank(
        frame,
        target_col="target",
        lags=(),
        rolling_windows=(),
        pct_change_periods=(1,),
        fourier_periods=(),
    )

    assert np.isnan(features.loc[1, "target__pct_change_1"])
    assert features.loc[2, "target__pct_change_1"] == pytest.approx(1.0)
    # Row 2 compares target[1] vs target[0], not target[2] vs target[1].
    assert features.loc[2, "target__pct_change_1"] != pytest.approx(3.0)


def test_fourier_terms_depend_only_on_index_not_target_values() -> None:
    index = pd.date_range("2026-01-01", periods=4, freq="D")
    frame_a = pd.DataFrame({"target": [1.0, 2.0, 3.0, 4.0]}, index=index)
    frame_b = pd.DataFrame({"target": [100.0, -5.0, 0.0, 9.0]}, index=index)

    features_a = build_causal_feature_bank(
        frame_a,
        target_col="target",
        lags=(),
        rolling_windows=(),
        pct_change_periods=(),
        fourier_periods=(7,),
    )
    features_b = build_causal_feature_bank(
        frame_b,
        target_col="target",
        lags=(),
        rolling_windows=(),
        pct_change_periods=(),
        fourier_periods=(7,),
    )

    np.testing.assert_allclose(features_a["fourier_sin_7"], features_b["fourier_sin_7"])
    np.testing.assert_allclose(features_a["fourier_cos_7"], features_b["fourier_cos_7"])


def test_invalid_nonpositive_windows_are_rejected() -> None:
    with pytest.raises(ValueError, match="lag must be >= 1"):
        build_causal_feature_bank(
            pd.DataFrame({"target": [1.0, 2.0]}),
            target_col="target",
            lags=(0,),
            rolling_windows=(),
            pct_change_periods=(),
            fourier_periods=(),
        )
