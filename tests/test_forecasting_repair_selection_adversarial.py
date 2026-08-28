from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from offshore_dl.analysis.forecasting_repair_selection import (
    SelectionInputError,
    evaluate_selection,
)
from tests.forecasting_repair_selection_support import (
    document,
    mutate,
    node,
    sd_tree,
    spec,
    tree,
)


def test_raw_test_target_drift_holds(tmp_path: Path) -> None:
    local, sd = tmp_path / "local", tmp_path / "sd"
    tree(local)
    sd_tree(sd)
    mutate(local, "F2", "S3", "lstm", "raw_test_targets", [[999.0, 2.0]])

    result = evaluate_selection(local, spec(tmp_path), sd_root=sd, preliminary=False)

    assert result["decision"] == "HOLD"
    assert result["hold_reasons"] == ["split_drift_present"]
    assert node(result, "integrity")["split_drift_absent"] is False


@pytest.mark.parametrize("profile", ["F2", "F3"])
def test_missing_governed_profile_metadata_is_ineligible(
    tmp_path: Path,
    profile: str,
) -> None:
    local, sd = tmp_path / "local", tmp_path / "sd"
    tree(local)
    sd_tree(sd)
    path = local / profile / "S3" / "lstm.json"
    payload = document(path)
    _ = payload.pop("campaign", None)
    _ = payload.pop("preprocessing_metadata", None)
    _ = payload.pop("prediction_governance", None)
    _ = path.write_text(json.dumps(payload), encoding="utf-8")

    result = evaluate_selection(local, spec(tmp_path), sd_root=sd, preliminary=False)

    assert result["decision"] == "HOLD"
    assert result["hold_reasons"] == ["evidence_incomplete"]


def test_legacy_effective_mase_provenance_is_ineligible(tmp_path: Path) -> None:
    local, sd = tmp_path / "local", tmp_path / "sd"
    tree(local)
    sd_tree(sd)
    mutate(
        local,
        "F2",
        "S3",
        "lstm",
        "metric:effective_mase_provenance",
        "recomputed_flattened_legacy",
    )

    result = evaluate_selection(local, spec(tmp_path), sd_root=sd, preliminary=False)

    assert result["decision"] == "HOLD"
    assert result["hold_reasons"] == ["evidence_incomplete"]


def test_duplicate_sd_receipt_is_ineligible(tmp_path: Path) -> None:
    local, sd = tmp_path / "local", tmp_path / "sd"
    tree(local)
    sd_tree(sd)
    source = sd / "receipts" / "F0" / "S1" / "lstm.receipt.json"
    _ = shutil.copyfile(source, source.with_name("lstm-duplicate.receipt.json"))

    result = evaluate_selection(local, spec(tmp_path), sd_root=sd, preliminary=False)

    assert result["decision"] == "HOLD"
    assert result["hold_reasons"] == ["evidence_incomplete"]


def test_non_linear_quantile_spec_is_rejected(tmp_path: Path) -> None:
    local = tmp_path / "local"
    tree(local)
    audit_spec = spec(tmp_path)
    payload = document(audit_spec)
    node(payload, "selection_rule")["quantile_method"] = "lower"
    _ = audit_spec.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SelectionInputError, match="quantile_method"):
        _ = evaluate_selection(local, audit_spec, sd_root=None, preliminary=True)
