"""Forecasting evidence retains byte identity and explicit coverage failures."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts import aggregate_forecasting_results as aggregate
from tests.test_aggregate_forecasting_results import _write_result


def test_collected_evidence_carries_source_and_protocol_identity(tmp_path: Path) -> None:
    results = tmp_path / "results" / "post_fix"
    path = results / "lstm/ganymede_h7_multi_well.json"
    _write_result(path, mae=1.0)
    source = path.read_bytes()
    payload = json.loads(source)

    rows = aggregate.collect_rows(results)
    row = rows.iloc[0]

    assert row["source_sha256"] == hashlib.sha256(source).hexdigest()
    for key in (
        "selection_fingerprint", "data_fingerprint",
        "preprocessing_fingerprint", "split_fingerprint",
    ):
        assert row[key] == payload[key]
    assert json.loads(row["split_contract"]) == payload["split_contract"]
    assert json.loads(row["selected_wells"]) == payload["selected_wells"]
    assert json.loads(row["metric_provenance"])["mase_denominator_source"] == "grouped_train"
    assert row["consumer_validation_status"] == "validated"
    assert row["validation_status"] == "unreported"
    assert row["claim_grade"] is None
    assert path.read_bytes() == source


def test_inventory_includes_invalid_and_expected_missing_artifacts(tmp_path: Path) -> None:
    results = tmp_path / "results" / "post_fix"
    good = results / "lstm/ganymede_h7_multi_well.json"
    bad = results / "tcn/ganymede_h7_multi_well.json"
    missing = "patchtst/ganymede_h7_multi_well.json"
    _write_result(good, mae=1.0)
    bad.parent.mkdir()
    bad.write_bytes(b"{invalid-json")

    rows, inventory = aggregate.collect_evidence(
        results,
        expected_paths=(str(good.relative_to(results)), str(bad.relative_to(results)), missing),
    )

    assert list(rows["model"]) == ["lstm"]
    statuses = dict(zip(inventory["relative_path"], inventory["inventory_status"], strict=True))
    assert statuses == {
        "lstm/ganymede_h7_multi_well.json": "loaded",
        "tcn/ganymede_h7_multi_well.json": "invalid",
        missing: "missing",
    }
    invalid = inventory[inventory["inventory_status"] == "invalid"].iloc[0]
    assert invalid["source_sha256"] == hashlib.sha256(b"{invalid-json").hexdigest()
    assert invalid["reason"]


def test_inventory_explicitly_marks_nonclaim_artifacts(tmp_path: Path) -> None:
    results = tmp_path / "results" / "post_fix"
    path = results / "lstm/ganymede_h7_multi_well.json"
    _write_result(path, mae=1.0)
    payload = json.loads(path.read_bytes())
    payload.update(status="diagnostic")
    path.write_text(json.dumps(payload))

    rows, inventory = aggregate.collect_evidence(
        results, expected_paths=("lstm/ganymede_h7_multi_well.json",)
    )

    assert len(rows) == 1
    assert inventory.iloc[0]["inventory_status"] == "nonclaim"
    assert not inventory.iloc[0]["ranking_eligible"]
    assert inventory.iloc[0]["consumer_validation_status"] == "identity_only"
    assert inventory.iloc[0]["reason"]


def test_long_evidence_rejects_duplicates_only_within_full_cohort_identity(
    tmp_path: Path,
) -> None:
    base = {
        "dataset": "ganymede", "horizon": 7, "mode": "multi_well", "well": "",
        "model": "lstm", "campaign_id": "campaign-a",
        "preprocessing_profile": "A0_current_baseline", "evaluation_track": "all_period",
        "mae": 1.0,
    }
    other = {**base, "preprocessing_profile": "A1_missing_robust", "mae": 2.0}
    output = tmp_path / "long.csv"
    aggregate.write_long(pd.DataFrame([base, other]), output)
    before = output.read_bytes()
    assert len(pd.read_csv(output)) == 2

    with pytest.raises(ValueError):
        aggregate.write_long(pd.DataFrame([base, base]), output)

    assert output.read_bytes() == before
