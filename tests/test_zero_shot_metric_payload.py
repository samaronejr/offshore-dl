"""The sweep's scalar projection must handle the registry's nullable payload."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest

from scripts.sweep_utils import _scalar_metrics


def test_scalar_projection_accepts_nullable_reasons_and_separates_evidence():
    assert _scalar_metrics({"mae": 1.0, "mae_reason": None,
                            "forecasting_metric_evidence": {"observed_sample_count": 2}}) == {
        "mae": 1.0, "mae_reason": None,
    }


def test_scalar_projection_still_rejects_nonscalar_metric():
    with pytest.raises(ValueError, match="must be scalar"):
        _scalar_metrics({"mae": [1.0]})
