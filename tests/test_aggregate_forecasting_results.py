from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

import scripts.aggregate_forecasting_results as aggregate
from offshore_dl.analysis import forecasting_audit as audit
from offshore_dl.data.forecasting_well_selection import (
    ForecastingSplitIdentity,
    resolve_forecasting_well_selection,
)
from offshore_dl.utils.config import load_merged_config


def _write_result(
    path: Path,
    *,
    mae: float,
    campaign: Mapping[str, object] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    match = aggregate.FILENAME_RE.fullmatch(path.name)
    assert match is not None
    dataset_name = match.group("dataset")
    mode = match.group("mode")
    well = match.group("well")
    cfg = load_merged_config(
        "configs/base.yaml", f"configs/data/{dataset_name}.yaml"
    )
    selection = resolve_forecasting_well_selection(
        cfg, mode, well if mode == "per_well" else None
    )
    split_identity = ForecastingSplitIdentity(
        dataset_name,
        selection.selection_fingerprint,
        selection.well_mode,
        selection.selected_wells,
        "a" * 64,
        "b" * 64,
        tuple((selected, "c" * 64) for selected in selection.selected_wells),
        90,
        int(match.group("horizon")),
        0,
        False,
    )
    payload: dict[str, object] = {
        **selection.metadata(),
        **split_identity.metadata(),
        "dataset": dataset_name,
        "horizon": int(match.group("horizon")),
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
        "n_train": 3,
        "n_test": 1,
        "test_indices": [0],
        "test_predictions": [[0.0] * int(match.group("horizon"))],
        "test_targets": [[mae] * int(match.group("horizon"))],
        "n_cv_folds": 1,
        "cv_fold_results": [
            {
                "fold_idx": 0,
                "metrics": {"mae": mae},
                "n_train": 2,
                "n_val": 1,
            }
        ],
    }
    if campaign:
        payload.update(campaign)
    _ = path.write_text(json.dumps(payload))


def test_collect_rows_handles_mixed_legacy_and_campaign_roots(tmp_path: Path) -> None:
    results = tmp_path / "results" / "post_fix"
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
    assert cast(bool, agg_rows["mase_denominator_source"].eq("grouped_train").all())
    assert cast(bool, agg_rows["mase_naive_mae"].eq(10.0).all())
    assert cast(bool, agg_rows["mase_uses_y_train"].eq(True).all())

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
    results = tmp_path / "results" / "post_fix" / "campaign_root"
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


def _expected_manifest(results: Path, parent: Path) -> Path:
    """Describe the controlled fixture files, not a production expected grid."""
    path = parent / "expected.json"
    path.write_text(json.dumps({
        "schema_version": 1,
        "artifact_paths": [
            source.relative_to(results).as_posix()
            for source in sorted(results.rglob("*.json"))
        ],
    }))
    return path


def test_main_preserves_prior_outputs_when_publishing_mixed_tracks(tmp_path: Path) -> None:
    results = tmp_path / "results" / "post_fix"
    reports = tmp_path / "reports"
    for track, mae in (("all_period", 1.0), ("productive_filtered", 9.0)):
        _write_result(
            results / "forecast_preproc_202606" / "A0_current_baseline"
            / track / "lstm" / "ganymede_h7_multi_well.json",
            mae=mae,
        )
    rows = aggregate.collect_rows(results)
    assert len(rows) == 2
    assert set(rows["evaluation_track"]) == {"all_period", "productive_filtered"}
    outputs = [
        results / "forecasting_summary.csv",
        results / "forecasting_summary_wide_mae.csv",
        results / "forecasting_summary_wide_r2_prod.csv",
        reports / "forecasting_borda.json",
    ]
    reports.mkdir()
    for path in outputs:
        path.write_bytes(b"existing-output\n")
    before = {
        path: path.read_bytes()
        for path in [*results.rglob("*.json"), *outputs]
    }

    manifest = _expected_manifest(results, tmp_path)
    bundle = tmp_path / "report-v2.tar"
    aggregate.main([
        "--results-dir", str(results), "--expected-artifacts", str(manifest),
        "--report-bundle", str(bundle),
    ])

    assert {path: path.read_bytes() for path in before} == before
    assert bundle.exists()


@pytest.mark.parametrize(
    "difference", ("campaign_id", "preprocessing_profile", "evaluation_track", "duplicate")
)
@pytest.mark.parametrize("consumer", ("wide", "borda"))
def test_summary_consumers_reject_ambiguous_identity(
    tmp_path: Path, difference: str, consumer: str
) -> None:
    base = {
        "dataset": "ganymede", "horizon": 7, "mode": "multi_well", "well": "",
        "model": "lstm", "status": "ok", "mae": 1.0, "rmse": 2.0,
        "r2": 0.1, "r2_prod": 0.2, "mase": 0.1,
        "campaign_id": "campaign-a", "preprocessing_profile": "A0_current_baseline",
        "evaluation_track": "all_period",
    }
    other = dict(base)
    if difference != "duplicate":
        other[difference] = "different-cohort"
        other["model"] = "tcn"
        other["dataset"] = "volve"
    rows = pd.DataFrame([base, other])
    long_output = tmp_path / "long.csv"
    if difference == "duplicate":
        with pytest.raises(ValueError):
            aggregate.write_long(rows, long_output)
        assert not long_output.exists()
    else:
        aggregate.write_long(rows, long_output)
        assert len(pd.read_csv(long_output)) == 2
    output = tmp_path / "wide.csv"
    output.write_bytes(b"existing-wide\n")

    with pytest.raises(ValueError):
        if consumer == "wide":
            aggregate.write_wide(rows, "mae", output)
        else:
            aggregate.borda_rankings(rows)

    assert output.read_bytes() == b"existing-wide\n"


@pytest.mark.parametrize("metadata", ("missing", "null", "campaign"))
def test_homogeneous_summary_values_and_schema_are_preserved(
    tmp_path: Path, metadata: str
) -> None:
    rows = pd.DataFrame([
        {
            "dataset": dataset, "horizon": 7, "mode": "multi_well", "well": "",
            "model": model, "status": "ok", "mae": mae, "rmse": mae + 1,
            "r2": 0.1, "r2_prod": 0.2, "mase": mae / 10,
        }
        for dataset in ("ganymede", "volve")
        for model, mae in (("lstm", 1.0), ("tcn", 2.0))
    ])
    if metadata != "missing":
        for key, value in (
            ("campaign_id", "campaign-a"),
            ("preprocessing_profile", "A0_current_baseline"),
            ("evaluation_track", "all_period"),
        ):
            rows[key] = None if metadata == "null" else value
    before = rows.copy(deep=True)
    output = tmp_path / "wide.csv"

    aggregate.write_wide(rows, "mae", output)
    rankings = aggregate.borda_rankings(rows)

    wide = pd.read_csv(output, keep_default_na=False)
    assert list(wide.columns) == ["dataset", "horizon", "mode", "well", "lstm", "tcn"]
    assert wide.to_dict("records") == [
        {
            "dataset": dataset, "horizon": 7, "mode": "multi_well", "well": "",
            "lstm": 1.0, "tcn": 2.0,
        }
        for dataset in ("ganymede", "volve")
    ]
    assert rankings["cross_dataset"]["mae"] == {"lstm": 1.0, "tcn": 2.0}
    assert rankings["cross_dataset"]["r2"] == {"lstm": 1.5, "tcn": 1.5}
    assert rankings["per_dataset"]["mae"] == {
        dataset: {"lstm": 1.0, "tcn": 2.0} for dataset in ("ganymede", "volve")
    }
    pd.testing.assert_frame_equal(rows, before)


@pytest.mark.parametrize("mixed", (False, True))
def test_aggregate_cli_preserves_inputs_and_separates_mixed_cohorts(
    tmp_path: Path, mixed: bool
) -> None:
    results = tmp_path / "results" / "post_fix"
    bundle = tmp_path / "report-v1.tar"
    _write_result(results / "lstm" / "ganymede_h7_multi_well.json", mae=1.0)
    if mixed:
        _write_result(
            results / "campaign-a" / "A0_current_baseline" / "all_period"
            / "lstm" / "ganymede_h7_multi_well.json",
            mae=9.0,
        )
    before = {path: path.read_bytes() for path in results.rglob("*.json")}
    manifest = _expected_manifest(results, tmp_path)
    script = Path(aggregate.__file__).resolve()
    completed = subprocess.run(
        [
            sys.executable, str(script), "--results-dir", str(results),
            "--expected-artifacts", str(manifest), "--report-bundle", str(bundle),
        ],
        cwd=script.parent.parent,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    assert {path: path.read_bytes() for path in before} == before
    assert completed.returncode == 0, completed.stderr
    assert not list(results.glob("forecasting_summary*.csv"))
    with tarfile.open(bundle) as archive:
        assert "forecasting_summary.csv" in archive.getnames()
        cohort_reports = [
            name for name in archive.getnames() if name.endswith("/forecasting_borda.json")
        ]
        assert len(cohort_reports) == (2 if mixed else 1)


def test_aggregate_main_writes_summaries_without_overwriting_results(tmp_path: Path) -> None:
    results = tmp_path / "results" / "post_fix"
    result_path = results / "lstm" / "ganymede_h7_multi_well.json"
    _write_result(result_path, mae=1.0)
    before = result_path.read_text()

    bundle = tmp_path / "report-v1.tar"
    manifest = _expected_manifest(results, tmp_path)
    aggregate.main([
        "--results-dir", str(results), "--expected-artifacts", str(manifest),
        "--report-bundle", str(bundle),
    ])

    assert result_path.read_text() == before
    assert not list(results.glob("forecasting_summary*.csv"))
    with tarfile.open(bundle) as archive:
        names = archive.getnames()
        assert "forecasting_summary.csv" in names
        assert any(name.endswith("/forecasting_summary_wide_mae.csv") for name in names)
        assert any(name.endswith("/forecasting_borda.json") for name in names)


def test_explicit_results_root_still_prefers_post_fix_when_no_top_level_jsons(tmp_path: Path) -> None:
    results = tmp_path / "results"
    pre = results / "pre_fix" / "lstm" / "ganymede_h7_multi_well.json"
    post = results / "post_fix" / "tcn" / "ganymede_h7_multi_well.json"
    _write_result(pre, mae=10.0)
    _write_result(post, mae=1.0)

    rows = audit.collect_result_rows(results)
    assert set(rows["model"]) == {"tcn"}
    assert rows.iloc[0]["file_path"].startswith(str(results / "post_fix"))


def test_consumers_decode_percent_encoded_well_using_result_metadata_authority(
    tmp_path: Path,
) -> None:
    results = tmp_path / "results" / "post_fix"
    cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
    selection = resolve_forecasting_well_selection(cfg, "per_well", "49/22-Z01Z")
    split_identity = ForecastingSplitIdentity(
        "ganymede", selection.selection_fingerprint, selection.well_mode,
        selection.selected_wells, "a" * 64, "b" * 64,
        (("49/22-Z01Z", "c" * 64),), 90, 7, 0, False,
    )
    path = (
        results
        / "lstm"
        / "ganymede_h7_per_well_49%2F22-Z01Z.json"
    )
    path.parent.mkdir(parents=True)
    _ = path.write_text(
        json.dumps(
            {
                **selection.metadata(),
                **split_identity.metadata(),
                "dataset": "ganymede",
                "horizon": 7,
                "status": "ok",
                "test_metrics": {"mae": 1.0, "mase": 1.0},
                "n_train": 3,
                "n_test": 1,
                "test_indices": [0],
                "test_predictions": [[0.0] * 7],
                "test_targets": [[1.0] * 7],
                "n_cv_folds": 1,
                "cv_fold_results": [
                    {
                        "fold_idx": 0,
                        "metrics": {"mae": 1.0},
                        "n_train": 2,
                        "n_val": 1,
                    }
                ],
            }
        )
    )

    aggregate_row = cast(
        Mapping[str, object],
        cast(object, aggregate.collect_rows(results).iloc[0]),
    )
    audit_row = cast(
        Mapping[str, object],
        cast(object, audit.collect_result_rows(results).iloc[0]),
    )

    assert aggregate_row["well"] == "49/22-Z01Z"
    assert audit_row["well"] == "49/22-Z01Z"


def test_consumers_fail_when_filename_and_result_metadata_disagree(
    tmp_path: Path,
) -> None:
    cfg = load_merged_config("configs/base.yaml", "configs/data/ganymede.yaml")
    selection = resolve_forecasting_well_selection(cfg, "per_well", "49/22-Z02Z")
    split_identity = ForecastingSplitIdentity(
        "ganymede", selection.selection_fingerprint, selection.well_mode,
        selection.selected_wells, "a" * 64, "b" * 64,
        (("49/22-Z02Z", "c" * 64),), 90, 7, 0, False,
    )
    path = (
        tmp_path
        / "results"
        / "lstm"
        / "ganymede_h7_per_well_49%2F22-Z01Z.json"
    )
    path.parent.mkdir(parents=True)
    _ = path.write_text(
        json.dumps(
            {
                **selection.metadata(),
                **split_identity.metadata(),
                "dataset": "ganymede",
                "horizon": 7,
                "status": "ok",
                "test_metrics": {"mae": 1.0, "mase": 1.0},
                "n_train": 3,
                "n_test": 1,
                "test_indices": [0],
                "test_predictions": [[0.0] * 7],
                "test_targets": [[1.0] * 7],
                "n_cv_folds": 1,
                "cv_fold_results": [
                    {
                        "fold_idx": 0,
                        "metrics": {"mae": 1.0},
                        "n_train": 2,
                        "n_val": 1,
                    }
                ],
            }
        )
    )

    assert aggregate.collect_rows(tmp_path / "results").empty
    rows = audit.collect_result_rows(tmp_path / "results")
    statuses = cast(Iterable[object], cast(object, rows["status"]))
    assert list(statuses) == ["malformed"]
