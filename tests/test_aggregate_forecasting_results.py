from __future__ import annotations

import json
from pathlib import Path

import scripts.aggregate_forecasting_results as aggregate
from offshore_dl.analysis import forecasting_audit as audit


def _write_result(path: Path, *, mae: float, campaign: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "ok",
        "test_metrics": {
            "mae": mae,
            "rmse": mae + 1.0,
            "r2": 0.1,
            "r2_prod": 0.2,
            "mase": mae / 10,
            "mase_denominator_source": "grouped_train",
            "mase_naive_mae": 10.0,
            "mase_scale_n": 25,
            "mase_uses_y_train": True,
        },
    }
    if campaign:
        payload.update(campaign)
    path.write_text(json.dumps(payload))


def test_collect_rows_handles_mixed_legacy_and_campaign_roots(tmp_path: Path) -> None:
    results = tmp_path / "results"
    legacy = results / "lstm" / "ganymede_h7_multi_well.json"
    campaign = (
        results
        / "forecast_preproc_202606"
        / "A1_missing_robust"
        / "all_period"
        / "tcn"
        / "volve_h14_per_well_NO_15_9-F-1_C.json"
    )
    _write_result(legacy, mae=1.0)
    _write_result(campaign, mae=2.0)

    agg_rows = aggregate.collect_rows(results)
    audit_rows = audit.collect_result_rows(results)

    assert len(agg_rows) == 2
    assert len(audit_rows) == 2
    assert set(agg_rows["file_path"]) == set(audit_rows["file_path"])
    assert "mase_naive_mae" in agg_rows.columns
    assert agg_rows["mase_denominator_source"].eq("grouped_train").all()
    assert agg_rows["mase_naive_mae"].eq(10.0).all()
    assert agg_rows["mase_uses_y_train"].eq(True).all()

    legacy_row = agg_rows[agg_rows["model"].eq("lstm")].iloc[0]
    assert legacy_row["campaign_id"] == ""
    assert legacy_row["preprocessing_profile"] == ""
    assert legacy_row["evaluation_track"] == ""

    campaign_row = agg_rows[agg_rows["model"].eq("tcn")].iloc[0]
    assert campaign_row["campaign_id"] == "forecast_preproc_202606"
    assert campaign_row["preprocessing_profile"] == "A1_missing_robust"
    assert campaign_row["evaluation_track"] == "all_period"
    assert campaign_row["dataset"] == "volve"
    assert campaign_row["horizon"] == 14
    assert campaign_row["mode"] == "per_well"
    assert campaign_row["well"] == "NO_15_9-F-1_C"


def test_payload_campaign_metadata_overrides_path_inference(tmp_path: Path) -> None:
    results = tmp_path / "campaign_root"
    path = results / "A2_feature_bank" / "productive_filtered" / "lstm" / "ganymede_h30_multi_well.json"
    _write_result(
        path,
        mae=3.0,
        campaign={
            "campaign_id": "explicit_campaign",
            "preprocessing_profile": "explicit_profile",
            "evaluation_track": "explicit_track",
            "result_schema_version": "2",
        },
    )

    row = aggregate.collect_rows(results).iloc[0]
    assert row["campaign_id"] == "explicit_campaign"
    assert row["preprocessing_profile"] == "explicit_profile"
    assert row["evaluation_track"] == "explicit_track"
    assert row["result_schema_version"] == "2"

    audit_row = audit.collect_result_rows(results).iloc[0]
    assert audit_row["campaign_id"] == "explicit_campaign"
    assert audit_row["preprocessing_profile"] == "explicit_profile"
    assert audit_row["evaluation_track"] == "explicit_track"


def test_aggregate_main_writes_summaries_without_overwriting_results(tmp_path: Path) -> None:
    results = tmp_path / "results"
    result_path = results / "lstm" / "ganymede_h7_multi_well.json"
    _write_result(result_path, mae=1.0)
    before = result_path.read_text()

    reports = tmp_path / "reports"
    aggregate.main(["--results-dir", str(results), "--reports-dir", str(reports)])

    assert result_path.read_text() == before
    assert (results / "forecasting_summary.csv").exists()
    assert (results / "forecasting_summary_wide_mae.csv").exists()
    assert (reports / "forecasting_borda.json").exists()


def test_explicit_results_root_still_prefers_post_fix_when_no_top_level_jsons(tmp_path: Path) -> None:
    results = tmp_path / "results"
    pre = results / "pre_fix" / "lstm" / "ganymede_h7_multi_well.json"
    post = results / "post_fix" / "tcn" / "ganymede_h7_multi_well.json"
    _write_result(pre, mae=10.0)
    _write_result(post, mae=1.0)

    rows = audit.collect_result_rows(results)
    assert set(rows["model"]) == {"tcn"}
    assert rows.iloc[0]["file_path"].startswith(str(results / "post_fix"))
