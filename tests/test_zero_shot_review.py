"""Regression coverage for H1 and M1-M7 of the independent Wave-9 review."""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import importlib
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_zero_shot_evaluator import HistoryModel
from tests.zero_shot_test_support import require_processed_dataset


@pytest.fixture
def evaluator():
    return importlib.import_module("scripts.run_zero_shot_evaluation")


@pytest.fixture
def cell_result(evaluator, tmp_path):
    require_processed_dataset("volve")
    cell = evaluator.Cell("chronos2", "volve", 7, 90, "past_covariates")
    return evaluator.run_cell(cell, tmp_path, model=HistoryModel(), max_samples=32), tmp_path


def test_m1_stored_fill_is_not_claimed_bounded(cell_result):
    artifact, _ = cell_result
    policy = artifact["fill_policy"]
    assert policy["stored_data"]["bounded_7_days"] is False
    assert policy["stored_data"]["forward_filled_rows_examples"]["NO_15_9-F-1_C:AVG_ANNULUS_PRESS"] == 729
    assert policy["stored_data"]["leading_backfill_present"] is True
    assert set(policy["stored_data"]["zero_filled_absent_sensors"]["NO_15_9-F-5_AH"]) == {
        "AVG_DOWNHOLE_PRESSURE", "AVG_DOWNHOLE_TEMPERATURE", "AVG_DP_TUBING",
    }
    assert policy["evaluator"]["max_gap_days"] == 7
    assert artifact["cluster_verification"]["tirex_backend_and_determinism"] == "required_todo_35"


@pytest.mark.parametrize("dataset_name", ["volve", "ganymede"])
def test_m2_numeric_target_unit_family_audit(evaluator, dataset_name):
    require_processed_dataset(dataset_name)
    dataset = evaluator.load_protocol(dataset_name, 7).dataset
    exclusions = evaluator.covariate_exclusions(dataset)
    covariates = evaluator.load_raw_covariates(dataset)
    for cov in covariates:
        assert not set(cov) & set(exclusions)
    physical = np.concatenate([evaluator.stored_to_physical(y, dataset_name) for y in dataset._raw_targets])
    columns = [c for c in dataset.cfg.data.preprocessing_contract.causal_features.ema.columns if "VOL" in c or "SM3" in c or "MMSCF" in c]
    duplicates = {dataset.target_col}
    for column in columns:
        if column == dataset.target_col:
            continue
        x = np.concatenate([frame[column].to_numpy() if column in frame else np.full(len(frame), np.nan) for _, frame in dataset._well_data])
        mask = np.isfinite(x) & (physical > 1)
        # A unit conversion is a single ratio, including an in-place log of it.
        for transformed in (x, np.exp(np.clip(x, -100, 100))):
            ratios = transformed[mask] / physical[mask]
            midpoint = np.median(ratios)
            if midpoint > 0 and np.max(np.abs(ratios / midpoint - 1)) < 1e-5:
                duplicates.add(column)
    assert set(exclusions) == duplicates
    if dataset_name == "ganymede":
        assert "ALLOC_GAS_VOL_SM3" in duplicates
        gas = np.concatenate([frame["ALLOC_GAS_VOL_SM3"].to_numpy() for _, frame in dataset._well_data])
        selected = physical > 1
        np.testing.assert_allclose(np.exp(gas[selected]), physical[selected] * 28316.85, rtol=1e-5)
    else:
        assert "BORE_GAS_VOL" not in duplicates and "BORE_WAT_VOL" not in duplicates


def test_m3_compact_metrics_and_compressed_arrays(cell_result):
    artifact, directory = cell_result
    bundle = artifact["arrays"]
    path = directory / bundle["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == bundle["sha256"]
    with zipfile.ZipFile(path) as zipped:
        assert all(entry.compress_type == zipfile.ZIP_DEFLATED for entry in zipped.infolist())
    with np.load(path, allow_pickle=False) as arrays:
        assert arrays["predictions_physical"].shape == (32, 7)
        assert arrays["targets_stored"].shape == (32, 7)
        assert arrays["observed_target_mask"].all()
        assert hashlib.sha256(arrays["predictions_physical"].astype("<f4").tobytes()).hexdigest() == artifact["predictions_sha256"]
        identities = [(str(arrays["well_names"][w]), int(origin)) for w, origin in zip(arrays["well_indices"], arrays["forecast_origins"], strict=True)]
        assert hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest() == artifact["test_sample_identity_sha256"]
    assert "metrics" not in artifact and "persistence_metrics" not in artifact
    assert artifact["metric_aliases"]["metrics"] == "metrics_physical"
    assert "test_samples" not in artifact
    for key in ("metrics_physical", "metrics_log", "persistence_metrics_physical", "persistence_metrics_log"):
        evidence = artifact[key]["forecasting_metric_evidence"]
        assert "observed_predictions" not in evidence and "observed_targets" not in evidence
        assert "points" not in evidence.get("productive_mask_witness", {})
    assert len(json.dumps(artifact).encode()) < 200_000


def test_m4_provenance_covers_entire_result_affecting_package(evaluator):
    root = Path(__file__).resolve().parents[1]
    code = evaluator.evaluator_code_version()
    for file in (root / "src/offshore_dl").rglob("*.py"):
        key = str(file.relative_to(root))
        assert code[key] == hashlib.sha256(file.read_bytes()).hexdigest()


def test_m5_legacy_logged_volve_history_fails_closed():
    seam = importlib.import_module("offshore_dl.models.zero_shot_forecasting")
    dataset = SimpleNamespace(_samples=[(0, 0)], input_window=90, target_col="BORE_OIL_VOL",
                              _raw_targets=[np.full(100, 7.0, dtype=np.float32)])
    with pytest.raises(seam.LegacyTargetScaleError):
        seam.raw_target_history(dataset, 0)


def test_m6_external_fixtures_skip_only_if_absent(tmp_path):
    support = importlib.import_module("tests.zero_shot_test_support")
    missing = tmp_path / "absent.json"
    with pytest.raises(pytest.skip.Exception, match="absent.json"):
        support.require_external_file(missing)
    missing.write_text("{}")
    assert support.require_external_file(missing) == missing
