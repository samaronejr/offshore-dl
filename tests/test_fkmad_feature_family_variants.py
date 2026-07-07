from __future__ import annotations

import json
from pathlib import Path

from offshore_dl.analysis.fkmad_feature_family_variants import (
    build_report,
    config_summary,
    render_markdown,
)


def _write_result(path: Path, *, f1_macro: float, n_test: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "test_metrics": {
                    "f1_macro": f1_macro,
                    "accuracy": 0.9,
                    "auc_pr": 0.91,
                },
                "cv_aggregate": {"f1_macro_mean": f1_macro - 0.01},
                "n_train": 48,
                "n_test": n_test,
                "n_cv_folds": 5,
                "test_predictions": [0, 1],
                "test_probabilities": [[0.8, 0.2], [0.1, 0.9]],
            }
        )
    )


def test_wavelet_config_summary_matches_existing_shape_contract() -> None:
    summary = config_summary("configs/data/3w_wavelet.yaml")

    assert summary["task"] == "classification"
    assert summary["n_sensor_columns"] == 27
    assert summary["n_features"] == 18
    assert summary["n_vars"] == 27
    assert summary["wavelet_scales"] == [30, 90, 180, 360]


def test_multiscale_config_summary_derives_stacked_descriptor_rows() -> None:
    summary = config_summary("configs/data/3w_multiscale.yaml")

    assert summary["n_features"] == 28
    assert summary["n_vars"] == 27
    assert summary["feature_scales"] == [360, 720]


def test_feature_family_report_keeps_wavelet_as_stage2_followup(tmp_path) -> None:
    results_root = tmp_path / "results"
    _write_result(results_root / "fkmad/3w.json", f1_macro=0.95)
    _write_result(results_root / "wavelet_rf/3w.json", f1_macro=0.96)

    report = build_report(results_root=results_root)

    by_name = {variant["name"]: variant for variant in report["variants"]}
    assert by_name["fkmad"]["fk_mad_alone_promotable"] is True
    assert by_name["wavelet_rf"]["fk_mad_alone_promotable"] is False
    assert by_name["wavelet_rf"]["stage_label"] == "stage2_feature_family_followup"
    assert (
        by_name["wavelet_rf"]["protocol_compatibility"]
        == "not_proven_without_split_metadata"
    )
    assert by_name["wavelet_rf"]["same_n_test_as_fk_mad_baseline"] is True


def test_feature_family_markdown_states_claim_boundary(tmp_path) -> None:
    results_root = tmp_path / "results"
    _write_result(results_root / "fkmad/3w.json", f1_macro=0.95)

    markdown = render_markdown(build_report(results_root=results_root))

    assert "not FK-MAD-alone claims" in markdown
    assert "No performance-lift claim before held-out validation" in markdown
