from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from offshore_dl.analysis import forecasting_audit as audit
from offshore_dl.analysis import forecasting_pareto as pareto
from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue

COHORT = ["campaign_id", "preprocessing_profile", "evaluation_track"]


def _row(**changes: JsonValue) -> JsonObject:
    row: JsonObject = {
        "campaign_id": "campaign_a", "preprocessing_profile": "A0_current_baseline",
        "evaluation_track": "all_period", "dataset": "ganymede", "horizon": 7,
        "mode": "multi_well", "well": "", "model": "lstm", "status": "ok",
        "claim_grade": None, "validation_status": "unreported",
        "consumer_validation_status": "validated", "mae": 1.0, "rmse": 2.0,
        "mase": 1.0, "effective_mase": 1.0, "source_sha256": "a" * 64,
        "selection_fingerprint": "b" * 64, "data_fingerprint": "c" * 64,
        "preprocessing_fingerprint": "d" * 64, "split_fingerprint": "e" * 64,
        "selected_wells": '["well_a"]', "split_contract": '{"gap":0}',
        "metric_provenance": '{"source":"test_metrics"}',
    }
    row.update(changes)
    return row


def _cohorts(column: str = "campaign_id") -> pd.DataFrame:
    rows: list[JsonObject] = []
    for cohort, values in zip(("first", "second"), ((1.0, 3.0), (3.0, 1.0)), strict=True):
        for model, value in zip(("lstm", "tcn"), values, strict=True):
            rows.append(_row(**{column: cohort}, model=model, mase=value, effective_mase=value))
    return pd.DataFrame(rows)


@pytest.mark.parametrize("column", COHORT)
def test_audit_rankings_and_wide_tables_never_mix_cohorts(column: str, tmp_path: Path) -> None:
    rows = _cohorts(column)
    summary = audit.compute_weighted_mase_summary(rows)
    assert len(summary) == 4
    indexed = summary.set_index([column, "model"])
    assert indexed.loc[("first", "lstm"), "mean_rank"] == 1.0
    assert indexed.loc[("second", "lstm"), "mean_rank"] == 2.0
    assert set(summary["scenario_count"]) == {1}
    scenarios = audit.scenario_level_mase(rows)
    assert len(scenarios) == 4
    output = tmp_path / "wide.csv"
    audit.write_wide_mase(rows, "effective_mase", output)
    wide = pd.read_csv(output).set_index(column)
    assert len(wide) == 2
    assert wide.loc["first", "lstm"] == 1.0
    assert wide.loc["second", "lstm"] == 3.0


def test_single_model_cohort_is_not_lost_beside_ranked_cohort() -> None:
    rows = pd.concat([_cohorts(), pd.DataFrame([_row(campaign_id="solo")])])
    summary = audit.compute_weighted_mase_summary(rows)
    solo = summary[summary["campaign_id"].eq("solo")]
    assert len(solo) == 1
    assert solo.iloc[0]["scenario_count"] == 1
    assert pd.isna(solo.iloc[0]["mean_rank"])


def test_candidates_keep_every_selected_artifact_and_its_provenance() -> None:
    rows = _cohorts()
    rows = pd.concat([rows, rows.iloc[:1]], ignore_index=True)
    selected = audit.select_mase_audit_candidates(rows)
    assert len(selected) == 5
    audited = audit.audit_mase_denominators(rows, recompute_raw=False)
    artifacts = audited[audited["row_type"].ne("writer_provenance")]
    assert len(artifacts) == 5
    for key in [*COHORT, "source_sha256", "split_fingerprint", "metric_provenance"]:
        assert set(artifacts[key]) == set(rows[key])


@pytest.mark.parametrize("function", ["compute_weighted_mase_summary", "scenario_level_mase", "write_wide_mase"])
def test_duplicate_identities_are_rejected_before_ranking(function: str, tmp_path: Path) -> None:
    rows = pd.DataFrame([_row(), _row()])
    output = tmp_path / "wide.csv"
    with pytest.raises(ValueError, match="Duplicate"):
        if function == "write_wide_mase":
            audit.write_wide_mase(rows, "effective_mase", output)
        else:
            getattr(audit, function)(rows)
    assert not output.exists()


@pytest.mark.parametrize("field,value", [
    ("status", "unavailable"), ("claim_grade", False),
    ("validation_status", "invalid"), ("validation_status", "incomplete"),
    ("validation_status", "waiting"), ("consumer_validation_status", "invalid"),
    ("purpose_validation_status", "invalid"),
    ("claim_grade", 0), ("claim_grade", "false"), ("validation_status", "unknown"),
])
def test_invalid_evidence_is_not_ranked_or_promoted(field: str, value: JsonValue) -> None:
    invalid = _row(preprocessing_profile="A1_missing_robust", **{field: value})
    assert audit.compute_weighted_mase_summary(pd.DataFrame([invalid])).empty
    for position in range(3):
        rows = [
            _row(), _row(preprocessing_profile="A1_missing_robust"),
            _row(preprocessing_profile="A1_missing_robust", evaluation_track="productive_filtered"),
        ]
        rows[position][field] = value
        summary = pareto.pareto_campaign_summary(pd.DataFrame(rows))
        assert summary.iloc[0]["status"] == "incomplete"
        assert summary.iloc[0]["invalid_tracks"]


def test_unreported_historical_claim_metadata_remains_unreported() -> None:
    rows = pd.DataFrame([_row(), _row(preprocessing_profile="A1_missing_robust")])
    original = rows.copy(deep=True)
    summary = pareto.pareto_campaign_summary(rows)
    assert summary.iloc[0]["status"] == "promote"
    assert summary.iloc[0]["baseline_all_period_source_sha256"] == "a" * 64
    pd.testing.assert_frame_equal(rows, original)
    legacy = rows.drop(columns=["claim_grade", "validation_status", "consumer_validation_status"])
    assert pareto.pareto_campaign_summary(legacy).iloc[0]["status"] == "promote"


def test_coverage_joins_full_identity_and_keeps_missing_cohort_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rows = pd.DataFrame([_row(), _row(campaign_id="campaign_b", model="tcn")])
    scenarios = rows[["dataset", "horizon", "mode", "well"]].drop_duplicates()
    monkeypatch.setattr(audit, "collect_result_rows", lambda *_: rows)
    monkeypatch.setattr(audit, "load_expected_scenarios", lambda: scenarios)
    summary_path = tmp_path / "summary.csv"
    rows.iloc[:1].to_csv(summary_path, index=False)
    coverage = audit.build_coverage_audit(tmp_path, summary_path)
    indexed = coverage.set_index(["campaign_id", "model"])
    assert indexed.loc[("campaign_a", "tcn"), "status"] == "missing"
    assert indexed.loc[("campaign_b", "lstm"), "status"] == "missing"
    assert indexed.loc[("campaign_a", "lstm"), "in_forecasting_summary_csv"]
    assert not indexed.loc[("campaign_b", "tcn"), "in_forecasting_summary_csv"]
    assert indexed.loc[("campaign_a", "lstm"), "source_sha256"] == "a" * 64


def test_cohort_recomputation_never_uses_default_raw_denominators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int, str, str, str]] = []

    def naive_mae(
        dataset_name: str, horizon: int, mode: str, well: str, fold_or_split: str
    ) -> float:
        calls.append((dataset_name, horizon, mode, well, fold_or_split))
        return 99.0

    computer = audit.RawDenominatorComputer()
    monkeypatch.setattr(computer, "naive_mae", naive_mae)

    rows = pd.DataFrame([_row(_validated_payload={"test_metrics": {"mae": 1.0, "mase": 1.0}})])
    enriched = audit.add_recomputed_test_mase(rows, computer)
    audited = audit.audit_mase_denominators(rows, denominator_computer=computer)
    assert calls == []
    assert enriched.iloc[0]["effective_mase"] == 1.0
    assert enriched.iloc[0]["recompute_error"] == "cohort_specific_raw_recompute_unsupported"
    artifacts = audited[audited["row_type"].ne("writer_provenance")]
    assert set(artifacts["recompute_error"]) == {"cohort_specific_raw_recompute_unsupported"}


@pytest.mark.parametrize("missing_campaign", [False, True])
def test_pareto_real_module_entrypoint_is_campaign_exact(
    tmp_path: Path, missing_campaign: bool
) -> None:
    rows = pd.DataFrame([
        _row(), _row(preprocessing_profile="A1_missing_robust"),
        _row(campaign_id="campaign_b"),
        _row(campaign_id="campaign_b", preprocessing_profile="A1_missing_robust", mae=9.0),
    ])
    if missing_campaign:
        rows = rows.drop(columns="campaign_id")
    source = tmp_path / "input.csv"
    output = tmp_path / "pareto.csv"
    rows.to_csv(source, index=False)
    result = subprocess.run(
        [sys.executable, "-m", "offshore_dl.analysis.forecasting_pareto",
         "--input", str(source), "--output", str(output), "--campaign-id", "campaign_b"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
             "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": "src"},
        capture_output=True, text=True, timeout=60, check=False,
    )
    if missing_campaign:
        assert result.returncode == 2
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stderr[-2000:]
        summary = pd.read_csv(output)
        assert len(summary) == 1
        assert summary.iloc[0]["campaign_id"] == "campaign_b"
        assert summary.iloc[0]["status"] == "reject"
