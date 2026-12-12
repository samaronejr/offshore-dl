"""Wave 9 item 33: acceptance at dataset, DL metric, adapter and CLI seams."""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from offshore_dl.models.zero_shot_forecasting import ForecastResult
from tests.zero_shot_test_support import (
    completed_dl_artifact,
    require_external_file,
    require_processed_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "results/fhpo-20260917T201045Z"


@pytest.fixture
def evaluator():
    return importlib.import_module("scripts.run_zero_shot_evaluation")


@pytest.fixture
def protocol(evaluator):
    require_processed_dataset("volve")
    return evaluator.load_protocol("volve", 7)


class HistoryModel:
    """Output depends on every past value, never on a supplied target."""
    def __init__(self, horizon=7):
        self.horizon = horizon

    def forecast(self, histories, *, past_covariates=None):
        levels = [np.nanmean(row) for row in histories]
        if past_covariates is not None:
            levels = [level + sum(float(np.nan_to_num(v).sum()) for v in cov.values())
                      for level, cov in zip(levels, past_covariates, strict=True)]
        return ForecastResult(
            np.repeat(np.asarray(levels, dtype=np.float32)[:, None], self.horizon, axis=1),
            {"model_id": "test/history", "weight_revision": "a" * 40,
             "point_quantile": 0.5, "nan_policy": "test", "backend": "test"},
        )


def test_a_volve_h7_exact_completed_dl_sample_set(evaluator, protocol):
    artifact = completed_dl_artifact()
    receipt_path = require_external_file(CAMPAIGN / "receipts/preflight/cell-01.chunk-02.attempt-1.json")
    receipt = json.loads(receipt_path.read_text())
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == receipt["artifact_sha256"]
    assert receipt["compute_commit"] == "e34dd06ff609bf883f0095c8f5964adeb356b8c3"
    dl = json.loads(artifact.read_text())
    points = dl["test_metrics"]["forecasting_metric_evidence"]["productive_mask_witness"]["points"]
    expected = {(p["forecast_origin_id"].split(":")[1], int(p["forecast_origin_id"].rsplit(":", 1)[1])) for p in points}
    actual = set(evaluator.sample_identities(protocol.dataset, protocol.test_indices))
    assert actual == expected
    assert len(actual) == dl["split_metadata"]["n_test"] == 1753
    assert len(protocol.train_indices) == dl["split_metadata"]["n_train"] == 6965


@pytest.mark.parametrize("context", [90, 512])
@pytest.mark.parametrize("inputs", ["univariate", "past_covariates"])
def test_b_future_raw_changes_cannot_change_forecast(evaluator, protocol, context, inputs):
    dataset = protocol.dataset
    index = int(protocol.test_indices[0])
    well, start = dataset._samples[index]
    origin = start + dataset.input_window + dataset.gap
    covariates = evaluator.load_raw_covariates(dataset) if inputs == "past_covariates" else None
    before = evaluator.forecast_indices(HistoryModel(), dataset, [index], context, covariates)
    dataset._raw_targets[well][origin:] = 987654
    # Deliberately poison all A1/input features too: none may be read by the adapter.
    dataset._arrays[well][:] = -99999
    if covariates is not None:
        for values in covariates[well].values():
            values[origin:] = -123456
    after = evaluator.forecast_indices(HistoryModel(), dataset, [index], context, covariates)
    np.testing.assert_array_equal(before.predictions, after.predictions)


def test_b_bounded_fill_and_context_are_strictly_causal(evaluator, protocol):
    dataset = protocol.dataset
    index = int(protocol.test_indices[0])
    well, start = dataset._samples[index]
    origin = start + dataset.input_window
    dataset._raw_targets[well][:] = np.log(np.arange(len(dataset._raw_targets[well]), dtype=np.float64) + 1000 + 1e-8)
    expected_last = np.float32(max(np.exp(float(dataset._raw_targets[well][origin - 13])) - 1e-8, 0))
    dataset._raw_targets[well][origin-12:origin] = np.nan
    history = evaluator.target_history(dataset, index, 90)
    assert len(history) == 90
    np.testing.assert_array_equal(history[-12:-5], np.repeat(expected_last, 7))
    assert np.isnan(history[-5:]).all()
    assert len(evaluator.target_history(dataset, index, 512)) == min(origin, 512)
    assert len(evaluator.target_history(dataset, 0, 512)) == 90
    # Last observation may be older than the context's seven-day fill allowance.
    prediction = evaluator.persistence_predictions(dataset, [index])[0]
    np.testing.assert_array_equal(prediction, np.repeat(expected_last, 7))


def test_c_metrics_and_mase_are_the_dl_final_path(evaluator, protocol, tmp_path):
    cell = evaluator.Cell("chronos2", "volve", 7, 90, "univariate")
    expected = json.loads(completed_dl_artifact().read_text())["test_metrics"]
    evidence = expected["forecasting_metric_evidence"]
    dl_predictions = np.asarray(evidence["observed_predictions"]).reshape(-1, 7)
    physical = np.maximum(np.exp(dl_predictions) - 1e-8, 0).astype(np.float32)

    class DLReplay(HistoryModel):
        offset = 0

        def forecast(self, histories, *, past_covariates=None):
            result = super().forecast(histories, past_covariates=past_covariates)
            values = physical[self.offset:self.offset + len(histories)]
            self.offset += len(histories)
            return ForecastResult(values, result.metadata)

    artifact = evaluator.run_cell(cell, tmp_path, protocol=protocol, model=DLReplay())
    # Independent historical values, not expected values recomputed through our
    # metric helpers. Only the adapter's mandatory float32 exp/log roundtrip has
    # a tolerance; the train denominator and targets must match exactly.
    for key in ("mae", "rmse", "r2", "r2_prod", "mase"):
        assert artifact["metrics_log"][key] == pytest.approx(expected[key], rel=1e-6, abs=1e-6)
    for key in ("mase_naive_mae", "mase_scale_n", "mase_denominator_source", "mase_denominator_sample_size", "mase_seasonal_period"):
        assert artifact["metrics_log"][key] == expected[key]
    with np.load(tmp_path / artifact["arrays"]["file"], allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["targets_stored"].ravel(), evidence["observed_targets"])


def test_d_identical_runs_and_persistence_identity(evaluator, protocol, tmp_path):
    cell = evaluator.Cell("chronos2", "volve", 7, 512, "univariate")
    a = evaluator.run_cell(cell, tmp_path / "a", protocol=protocol, model=HistoryModel(), max_samples=2)
    b = evaluator.run_cell(cell, tmp_path / "b", protocol=protocol, model=HistoryModel(), max_samples=2)
    assert a == b
    assert a["test_sample_identity_sha256"] == b["test_sample_identity_sha256"]
    assert a["persistence_metrics_physical"]["mase_denominator_sample_size"] == a["metrics_physical"]["mase_denominator_sample_size"]


def test_e_matrix_and_json_contract(evaluator, protocol, tmp_path):
    cells = evaluator.matrix()
    assert len(cells) == len({c.name for c in cells}) == 64
    assert sum(c.inputs == "past_covariates" for c in cells) == 16
    assert all(c.model == "chronos2" for c in cells if c.inputs == "past_covariates")
    cell = cells[0]
    result = evaluator.run_cell(cell, tmp_path, protocol=protocol, model=HistoryModel(), max_samples=2)
    assert json.loads((tmp_path / f"{cell.name}.json").read_text()) == result
    assert {"model", "weight_revision", "package_versions", "dataset", "scenario", "horizon", "context", "inputs", "n_test", "metrics_physical", "persistence_metrics_physical", "arrays", "predictions_sha256", "test_sample_identity_sha256", "evaluator_code_version"} <= result.keys()
    assert result["n_test"] == 2 and result["n_test_full"] == 1753
    assert result["evaluation_scope"] == "smoke_subset"
    pred = evaluator.forecast_indices(HistoryModel(), protocol.dataset, protocol.test_indices[:2], 90).predictions
    assert result["predictions_sha256"] == hashlib.sha256(pred.astype("<f4").tobytes()).hexdigest()


def test_e_cli_dispatches_one_or_all_cells(evaluator, monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(evaluator, "run_cell", lambda cell, *args, **kwargs: called.append(cell.name))
    evaluator.main(["--cell", "all", "--output-dir", str(tmp_path)])
    assert called == [cell.name for cell in evaluator.matrix()]
    called.clear()
    evaluator.main(["--cell", "tirex-volve-h7-c90-univariate", "--output-dir", str(tmp_path)])
    assert called == ["tirex-volve-h7-c90-univariate"]


def test_covariates_use_stored_contract_columns_without_target(evaluator, protocol):
    covariates = evaluator.load_raw_covariates(protocol.dataset)
    columns = set(protocol.dataset.cfg.data.preprocessing_contract.causal_features.ema.columns) - {protocol.dataset.target_col}
    assert len(columns) == 11
    assert set(covariates[0]) == columns
    require_processed_dataset("ganymede")
    ganymede = evaluator.load_protocol("ganymede", 7)
    gas_covariates = evaluator.load_raw_covariates(ganymede.dataset)
    assert "ALLOC_GAS_VOL_SM3" not in gas_covariates[0]
    np.testing.assert_array_equal(gas_covariates[0]["WHP_BARG"],
                                  ganymede.dataset._well_data[0][1]["WHP_BARG"].to_numpy(dtype=np.float32))


@pytest.mark.real_weights
def test_b_d_real_chronos_future_invariance_and_determinism(evaluator, protocol, tmp_path):
    cell = evaluator.Cell("chronos2", "volve", 7, 90, "univariate")
    model = evaluator.load_model(cell, "cpu")
    index = int(protocol.test_indices[0])
    before = evaluator.forecast_indices(model, protocol.dataset, [index], 90)
    well, start = protocol.dataset._samples[index]
    protocol.dataset._raw_targets[well][start + 90:] = np.log(123456 + 1e-8)
    after = evaluator.forecast_indices(model, protocol.dataset, [index], 90)
    np.testing.assert_array_equal(before.predictions, after.predictions)
    a = evaluator.run_cell(cell, tmp_path / "a", protocol=protocol, model=model, max_samples=2)
    b = evaluator.run_cell(cell, tmp_path / "b", protocol=protocol, model=model, max_samples=2)
    assert a == b
