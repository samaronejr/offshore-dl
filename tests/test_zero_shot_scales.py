"""Approved Volve inverse, dual-scale metrics and immutable DL rescoring."""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from offshore_dl.evaluation.metrics import MetricRegistry
from offshore_dl.utils.serialization import make_serializable_mapping
from tests.test_zero_shot_evaluator import HistoryModel
from tests.zero_shot_test_support import (
    completed_dl_artifact,
    require_external_file,
    require_processed_dataset,
)


@pytest.fixture
def evaluator():
    return importlib.import_module("scripts.run_zero_shot_evaluation")


@pytest.fixture
def protocol(evaluator):
    require_processed_dataset("volve")
    return evaluator.load_protocol("volve", 7)


@pytest.fixture(scope="module")
def workbook():
    path = require_external_file(Path("data/raw/volve/Volve production data.xlsx/Volve production data.xlsx"))
    raw = pd.read_excel(path, sheet_name="Daily Production Data")
    raw = raw.loc[raw["FLOW_KIND"] == "production"].copy()
    raw["DATEPRD"] = pd.to_datetime(raw["DATEPRD"])
    return raw


@pytest.mark.parametrize("well_index", range(6))
def test_inverse_matches_original_workbook_all_six_wells(evaluator, protocol, workbook, well_index):
    well, frame = protocol.dataset._well_data[well_index]
    raw_well = well.replace("NO_15_9-", "NO 15/9-").replace("_", " ")
    source = workbook.loc[workbook["WELL_BORE_CODE"] == raw_well].sort_values("DATEPRD").set_index("DATEPRD")
    source = source.loc[~source.index.duplicated(keep="last")]
    expected = source["BORE_OIL_VOL"].reindex(frame.index).to_numpy(dtype=np.float64)
    actual = evaluator.stored_to_physical(protocol.dataset._raw_targets[well_index], "volve")
    observed = np.isfinite(expected)
    assert observed.any()
    error = float(np.max(np.abs(actual[observed] - expected[observed])))
    print(f"INVERSE {well}: n={observed.sum()}, max_abs_error={error:.12g} Sm3/day")
    np.testing.assert_allclose(actual[observed], expected[observed], rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(actual[expected == 0], 0)


def test_fm_receives_physical_history_not_stored_log(evaluator, protocol):
    dataset = protocol.dataset
    index = int(protocol.test_indices[0])
    well, start = dataset._samples[index]
    expected = np.maximum(np.exp(dataset._raw_targets[well][start:start + 90].astype(np.float64)) - 1e-8, 0).astype(np.float32)
    actual = evaluator.target_history(dataset, index, 90)
    np.testing.assert_array_equal(actual, expected)
    assert actual.max() > 100


def expected_metrics(protocol, indices, predictions, *, physical):
    targets, groups, order = protocol.runner._collect_forecasting_mase_context(indices)
    train, train_groups, train_order = protocol.runner._collect_forecasting_mase_context(protocol.train_indices)
    context = protocol.runner._forecasting_metric_context(indices.tolist())
    if physical:
        targets = np.maximum(np.exp(targets.astype(np.float64)) - 1e-8, 0)
        train = np.maximum(np.exp(train.astype(np.float64)) - 1e-8, 0)
        context["production_state"] = np.where(targets > 0, "productive", "nonproductive").astype(object)
    return make_serializable_mapping(MetricRegistry.compute_forecasting(
        predictions, targets, seasonal_period=protocol.runner.mase_seasonal_period,
        y_train=train, y_train_groups=train_groups, y_train_order=train_order,
        groups=np.repeat(groups, 7), order=np.repeat(order, 7), **context,
    ))


def test_both_metric_scales_use_same_windows_and_scale_correct_train_mase(evaluator, protocol, tmp_path):
    cell = evaluator.Cell("chronos2", "volve", 7, 90, "univariate")
    result = evaluator.run_cell(cell, tmp_path, model=HistoryModel(), protocol=protocol)
    predictions = evaluator.forecast_indices(HistoryModel(), protocol.dataset, protocol.test_indices, 90).predictions
    physical = expected_metrics(protocol, protocol.test_indices, predictions, physical=True)
    log = expected_metrics(protocol, protocol.test_indices, np.log(np.maximum(predictions.astype(np.float64), 0) + 1e-8), physical=False)
    for scale, expected in (("physical", physical), ("log", log)):
        for key, value in expected.items():
            if key != "forecasting_metric_evidence":
                assert result[f"metrics_{scale}"][key] == value
    assert result["metric_aliases"]["metrics"] == "metrics_physical"
    assert physical["mase_naive_mae"] != log["mase_naive_mae"]
    assert log["mase_naive_mae"] == 0.8140134137948547
    log_evidence, physical_evidence = log["forecasting_metric_evidence"], physical["forecasting_metric_evidence"]
    assert isinstance(log_evidence, dict) and isinstance(physical_evidence, dict)
    assert -18.42068099975586 in np.asarray(log_evidence["observed_targets"], dtype=np.float64)
    assert np.asarray(physical_evidence["observed_targets"], dtype=np.float64).min() == 0
    with np.load(tmp_path / result["arrays"]["file"], allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["targets_physical"].ravel(), physical_evidence["observed_targets"])
        np.testing.assert_array_equal(arrays["targets_stored"].ravel(), log_evidence["observed_targets"])
        np.testing.assert_array_equal(arrays["predictions_physical"], predictions)
    assert result["claim_grade"] is True
    assert "target_scale_warning" not in result
    assert result["scale_transform"]["epsilon"] == 1e-8
    assert result["metric_aliases"]["persistence_metrics"] == "persistence_metrics_physical"
    assert "persistence_metrics_log" in result


def test_ganymede_has_physical_metrics_only(evaluator, tmp_path):
    require_processed_dataset("ganymede")
    protocol = evaluator.load_protocol("ganymede", 7)
    result = evaluator.run_cell(evaluator.Cell("tirex", "ganymede", 7, 90, "univariate"), tmp_path,
                                model=HistoryModel(), protocol=protocol, max_samples=2)
    assert result["metric_aliases"]["metrics"] == "metrics_physical"
    assert "metrics_log" not in result and "persistence_metrics_log" not in result
    assert result["scale_transform"]["stored_to_physical"] == "identity"


@pytest.mark.parametrize("name,count", [("volve", 11), ("ganymede", 7)])
def test_covariates_are_parquet_dynamic_columns_without_target(evaluator, monkeypatch, name, count):
    require_processed_dataset(name)
    dataset = evaluator.load_protocol(name, 7).dataset
    def forbid_originals(*args, **kwargs):
        pytest.fail("covariates must not read the original workbook/CSV")
    monkeypatch.setattr(pd, "read_excel", forbid_originals)
    monkeypatch.setattr(pd, "read_csv", forbid_originals)
    covariates = evaluator.load_raw_covariates(dataset)
    excluded = {dataset.target_col, "ALLOC_GAS_VOL_SM3"} if name == "ganymede" else {dataset.target_col}
    columns = set(dataset.cfg.data.preprocessing_contract.causal_features.ema.columns) - excluded
    assert len(columns) == count
    for cov, (_, frame) in zip(covariates, dataset._well_data, strict=True):
        assert set(cov) == columns
        for column in columns:
            if column in frame.columns:
                np.testing.assert_array_equal(cov[column], frame[column].to_numpy(dtype=np.float32))
            else:
                assert np.isnan(cov[column]).all()


@pytest.fixture
def dl_source():
    require_processed_dataset("volve")
    return completed_dl_artifact()


def test_rescore_log_roundtrip_is_exact_and_source_is_unchanged(dl_source, tmp_path):
    rescore = importlib.import_module("scripts.rescore_dl_physical")
    before = hashlib.sha256(dl_source.read_bytes()).hexdigest()
    expected = json.loads(dl_source.read_text())["test_metrics"]
    output = tmp_path / "log.json"
    result = rescore.rescore_artifact(dl_source, output, scale="log")
    assert result["metrics"] == expected
    assert json.loads(output.read_text()) == result
    assert hashlib.sha256(dl_source.read_bytes()).hexdigest() == before
    assert result["source_artifact_sha256"] == before


def test_rescore_physical_uses_converted_predictions_targets_and_training(dl_source, protocol, tmp_path):
    rescore = importlib.import_module("scripts.rescore_dl_physical")
    source = json.loads(dl_source.read_text())
    stored = np.array(source["test_metrics"]["forecasting_metric_evidence"]["observed_predictions"]).reshape(-1, 7)
    predictions = np.maximum(np.exp(stored) - 1e-8, 0)
    expected = expected_metrics(protocol, protocol.test_indices, predictions, physical=True)
    result = rescore.rescore_artifact(dl_source, tmp_path / "physical.json")
    assert result["metrics"] == expected
    assert result["metric_aliases"]["metrics_physical"] == "metrics"
    assert result["metrics"]["mase_denominator_source"] == "grouped_train"
    assert result["n_test"] == 1753


def test_rescore_rejects_overwrite_or_mismatched_targets(dl_source, tmp_path):
    rescore = importlib.import_module("scripts.rescore_dl_physical")
    with pytest.raises(ValueError, match="source"):
        rescore.rescore_artifact(dl_source, dl_source)
    modified = json.loads(dl_source.read_text())
    modified["test_metrics"]["forecasting_metric_evidence"]["observed_targets"][0] += 1
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="targets"):
        rescore.rescore_artifact(bad, tmp_path / "output.json")
    assert not (tmp_path / "output.json").exists()
