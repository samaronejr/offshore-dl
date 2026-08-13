from __future__ import annotations

from offshore_dl.evaluation.aggregation import aggregate_scalar_fold_metrics
from scripts.populate_spe_berg_tables import (
    HORIZONS,
    MODEL_ORDER,
    AllMetrics,
    build_cv_table,
    build_main_table,
    extract_metrics,
)


def _all_unavailable() -> AllMetrics:
    return {
        model: {f"h{horizon}": extract_metrics(None) for horizon in HORIZONS}
        for model in MODEL_ORDER
    }


def test_spe_tables_reject_missing_success_status() -> None:
    metrics = _all_unavailable()
    metrics["timesfm"]["h7"] = extract_metrics(
        {
            "test_metrics": {"r2_prod": -0.4, "mae": None},
            "cv_aggregate": aggregate_scalar_fold_metrics(
                [
                    {"metrics": {"r2_prod": -0.5}},
                    {"metrics": {"r2_prod": -0.3}},
                ]
            ),
        }
    )

    main = build_main_table(metrics)
    cv = build_cv_table(metrics)
    main_lines = main.splitlines()
    cv_lines = cv.splitlines()

    assert "N/A (result_unavailable)" in main_lines[1]
    assert "N/A (result_unavailable)" in main_lines[2]
    assert "N/A (result_unavailable)" in cv_lines[0]
    assert "N/A (result_unavailable)" in cv_lines[len(MODEL_ORDER) + 1]
