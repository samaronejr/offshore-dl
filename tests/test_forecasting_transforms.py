from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from offshore_dl.data.forecasting_transforms import (
    RobustClipScaler,
    add_missingness_indicators,
    dct_window_features,
)


def test_missingness_indicators_distinguish_missing_absent_and_true_zero() -> None:
    frame = pd.DataFrame({"installed": [0.0, np.nan, 2.0]})

    transformed = add_missingness_indicators(
        frame,
        expected_columns=["installed", "absent_sensor"],
    )

    assert transformed["installed"].tolist()[0] == 0.0
    assert transformed["installed__was_missing"].tolist() == [0.0, 1.0, 0.0]
    assert transformed["installed__was_absent"].tolist() == [0.0, 0.0, 0.0]
    assert transformed["absent_sensor__was_missing"].tolist() == [1.0, 1.0, 1.0]
    assert transformed["absent_sensor__was_absent"].tolist() == [1.0, 1.0, 1.0]
    assert transformed["absent_sensor"].isna().all()


def test_robust_clip_scaler_fits_train_only_and_does_not_update_on_eval() -> None:
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    eval_frame = pd.DataFrame({"x": [1000.0, -1000.0]})

    scaler = RobustClipScaler(columns=["x"], scale_mode="robust", clip_iqr=1.0).fit(train)
    before = scaler.metadata()
    transformed = scaler.transform(eval_frame)
    after = scaler.metadata()

    assert before == after
    stats = scaler.stats_["x"]
    expected_high = (stats.upper - stats.center) / stats.scale
    expected_low = (stats.lower - stats.center) / stats.scale
    assert transformed["x"].iloc[0] == pytest.approx(expected_high)
    assert transformed["x"].iloc[1] == pytest.approx(expected_low)
    assert stats.median == pytest.approx(1.5)


def test_standard_scaler_uses_train_statistics_only() -> None:
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    eval_frame = pd.DataFrame({"x": [2.0]})

    scaler = RobustClipScaler(columns=["x"], scale_mode="standard", clip_iqr=None).fit(train)
    transformed = scaler.transform(eval_frame)

    assert scaler.stats_["x"].mean == pytest.approx(2.0)
    assert transformed["x"].iloc[0] == pytest.approx(0.0)


def test_transform_before_fit_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="fit before transform"):
        RobustClipScaler(columns=["x"]).transform(pd.DataFrame({"x": [1.0]}))


def test_dct_window_features_shape_and_constant_signal_energy() -> None:
    window = np.ones((8, 2), dtype=np.float32)

    coeffs = dct_window_features(window, n_coeffs=3)

    assert coeffs.shape == (6,)
    # Constant signals should have near-zero non-DC coefficients per variable.
    assert coeffs[1] == pytest.approx(0.0, abs=1e-6)
    assert coeffs[2] == pytest.approx(0.0, abs=1e-6)
    assert coeffs[4] == pytest.approx(0.0, abs=1e-6)
    assert coeffs[5] == pytest.approx(0.0, abs=1e-6)
