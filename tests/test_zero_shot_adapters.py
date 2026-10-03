"""Task 32 acceptance at the public adapter and production batch seams.

Real-weight cases are deliberately not skipped: download the pinned snapshots
before running this file. No GPU is required.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from offshore_dl.models.chronos_wrapper import ChronosWrapper
from offshore_dl.models.timesfm_wrapper import TimesFMWrapper
from offshore_dl.models.tirex_wrapper import TiRexWrapper
from scripts import sweep_utils

MODELS = [ChronosWrapper, TimesFMWrapper, TiRexWrapper]
PINS = {
    ChronosWrapper: ("amazon/chronos-2", "29ec3766d36d6f73f0696f85560a422f50e8498c"),
    TimesFMWrapper: ("google/timesfm-2.5-200m-pytorch", "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"),
    TiRexWrapper: ("NX-AI/TiRex", "63c740922493f5fbe60b277609ec62babfba2762"),
}


class ChronosBackend:
    def __init__(self):
        self.inputs = None

    def predict(self, context, prediction_length):
        # Old API supported only to expose the scale defect in the red run.
        return context[:, -1:, None].repeat(1, 3, prediction_length)

    def predict_quantiles(self, inputs, prediction_length, quantile_levels, **kwargs):
        self.inputs = inputs
        assert quantile_levels == [0.5]
        rows = [np.asarray(row["target"]) for row in inputs]
        q = [torch.full((1, prediction_length, 1), float(row[-1])) for row in rows]
        return q, [torch.full((1, prediction_length), -123.0) for _ in rows]


class TimesBackend:
    def forecast(self, inputs, horizon=7):
        full = np.zeros((len(inputs), horizon, 10), dtype=np.float32)
        full[..., 5] = np.asarray([row[-1] for row in inputs])[:, None]
        return np.full((len(inputs), horizon), -123.0), full


class TirexBackend:
    config = SimpleNamespace(quantiles=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

    def forecast(self, context, prediction_length):
        rows = list(context)
        full = torch.zeros(len(rows), prediction_length, 9)
        full[..., 4] = torch.tensor([float(row[-1]) for row in rows])[:, None]
        return full, torch.full((len(rows), prediction_length), -123.0)


def fake_model(cls, **kwargs):
    model = cls(task="forecasting", n_vars=3, device="cpu", **kwargs)
    if cls is ChronosWrapper:
        model._pipeline = ChronosBackend()
    else:
        model._model = TimesBackend() if cls is TimesFMWrapper else TirexBackend()
    return model


@pytest.mark.parametrize("cls", MODELS)
def test_a_predict_ignores_a1_features_and_keeps_raw_scale(cls):
    model = fake_model(cls, horizon=7, target_channel=2)
    raw = np.linspace(990, 1010, 90, dtype=np.float32)
    features = torch.zeros(1, 90, 3)  # A1 centered/scaled feature tensor
    pred = model.predict((features, torch.full((1, 7), -9999.0), [{"raw_target_history": raw}]))
    np.testing.assert_allclose(pred, 1010.0)


@pytest.mark.parametrize("cls", MODELS)
def test_b_production_sweep_reads_raw_nonzero_target_column(cls, monkeypatch):
    class Dataset:
        horizon = 7
        input_window = 90
        _target_col_idx = 2
        _samples = ((0, 0), (0, 1))
        _raw_targets = (np.linspace(1000, 1200, 100, dtype=np.float32),)
        cfg = None

        def __len__(self) -> int:
            return len(self._samples)

        def __getitem__(self, index: int):
            features = torch.ones(90, 3)
            features[:, 0] = -500
            features[:, 2] = 0  # A1 target feature, not raw target units
            return features, torch.full((7,), 1100.0), {"well_idx": 0, "target_start": 90 + index}

    # Metric schema repair is item 33; keep this test at the inference seam.
    monkeypatch.setattr(sweep_utils.MetricRegistry, "compute", lambda *a, **kw: {"mae": 1.0})
    ds = Dataset()
    result = sweep_utils.zero_shot_evaluate(fake_model(cls, horizon=7, target_channel=2), ds, [0, 1])
    np.testing.assert_allclose(result["predictions"][:, 0], ds._raw_targets[0][[89, 90]])


@pytest.mark.parametrize("cls", MODELS)
def test_unproven_feature_batches_are_rejected(cls):
    model = fake_model(cls, horizon=7)
    with pytest.raises(ValueError, match="raw"):
        model.predict((torch.ones(1, 90, 3), torch.ones(1, 7), [{}]))
    with pytest.raises(ValueError, match="raw"):
        model(torch.ones(1, 90, 3))


@pytest.mark.parametrize("future", [None, {}, {"pressure": np.ones(7)}])
def test_e_chronos_rejects_any_future_covariate_argument(future):
    model = fake_model(ChronosWrapper)
    invalid_arguments = {"future_covariates": future}
    with pytest.raises((TypeError, ValueError), match="future_covariates"):
        model.forecast([np.ones(90)], **invalid_arguments)


def test_chronos_past_covariates_only_and_median_not_mean():
    model = fake_model(ChronosWrapper, horizon=7)
    raw = np.full(90, 1000.0)
    past = [{"pressure": np.arange(90, dtype=np.float32)}]
    result = model.forecast([raw], past_covariates=past)
    np.testing.assert_allclose(result.predictions, 1000)
    assert isinstance(model._pipeline, ChronosBackend)
    seen = model._pipeline.inputs
    assert seen is not None
    assert set(seen[0]) == {"target", "past_covariates"}
    np.testing.assert_array_equal(seen[0]["past_covariates"]["pressure"], past[0]["pressure"])
    with pytest.raises(ValueError, match="length"):
        model.forecast([raw], past_covariates=[{"pressure": np.ones(97)}])


@pytest.mark.parametrize("cls", MODELS)
def test_f_revision_and_nan_policy_returned_with_forecast(cls):
    model = fake_model(cls, horizon=7)
    result = model.forecast([np.full(90, 1000.0)])
    model_id, revision = PINS[cls]
    assert result.metadata["model_id"] == model_id
    assert result.metadata["weight_revision"] == revision
    assert result.metadata["point_quantile"] == 0.5
    assert result.metadata["input_scale"] == "raw"
    assert result.metadata["nan_policy"]
    assert result.metadata["device"] == "cpu"
    np.testing.assert_allclose(result.predictions, 1000)  # not the fake mean
    if cls is TimesFMWrapper:
        assert result.metadata["point_output_index"] == 5
    if cls is TiRexWrapper:
        assert result.metadata["backend"] == "torch"
        assert result.metadata["point_output_index"] == 4


@pytest.mark.parametrize("cls", MODELS)
def test_nan_validation_and_input_nonmutation(cls):
    model = fake_model(cls, horizon=7)
    raw = np.full(90, 1000.0)
    raw[0:5] = np.nan
    raw[20:35] = np.nan
    before = raw.copy()
    result = model.forecast([raw])
    assert result.predictions.shape == (1, 7)
    np.testing.assert_array_equal(raw, before)
    for invalid in [np.full(90, np.nan), np.array([np.inf, 1.0]), np.empty(0), np.ones((90, 2))]:
        with pytest.raises(ValueError):
            model.forecast([invalid])


def test_loaders_use_current_apis_pins_and_config(monkeypatch):
    import chronos
    import timesfm

    from offshore_dl.models import tirex_wrapper

    calls = {}
    def chronos_load(model_id, **kwargs):
        calls["chronos"] = (model_id, kwargs)
        return ChronosBackend()
    monkeypatch.setattr(chronos.Chronos2Pipeline, "from_pretrained", chronos_load)
    model = ChronosWrapper(task="forecasting", n_vars=1, device="cuda:1")
    model._load_pipeline()
    assert calls["chronos"][0] == PINS[ChronosWrapper][0]
    assert calls["chronos"][1]["revision"] == PINS[ChronosWrapper][1]
    assert calls["chronos"][1]["device_map"] == "cuda:1"

    class LoadedTimes(TimesBackend):
        model = torch.nn.Linear(1, 1)
        def compile(self, config):
            calls["config"] = config
    def times_load(model_id, **kwargs):
        calls["timesfm"] = (model_id, kwargs)
        return LoadedTimes()
    monkeypatch.setattr(timesfm.TimesFM_2p5_200M_torch, "from_pretrained", times_load)
    TimesFMWrapper(task="forecasting", n_vars=1, device="cpu")._load_model()
    assert calls["timesfm"][0] == PINS[TimesFMWrapper][0]
    assert calls["timesfm"][1]["revision"] == PINS[TimesFMWrapper][1]
    assert calls["timesfm"][1]["force_download"] is False
    config = calls["config"]
    assert config.max_context >= 512 and config.max_horizon >= 96
    for flag in ["normalize_inputs", "use_continuous_quantile_head", "force_flip_invariance", "infer_is_positive", "fix_quantile_crossing"]:
        assert getattr(config, flag) is True

    def tirex_load(model_id, **kwargs):
        calls["tirex"] = (model_id, kwargs)
        return TirexBackend()
    monkeypatch.setattr(tirex_wrapper, "_tirex_load_model", tirex_load)
    TiRexWrapper(task="forecasting", n_vars=1, device="cpu")._load_model()
    assert calls["tirex"][0] == PINS[TiRexWrapper][0]
    assert calls["tirex"][1]["hf_kwargs"]["revision"] == PINS[TiRexWrapper][1]
    assert calls["tirex"][1]["backend"] == "torch"


def test_sweep_bounded_causal_fill_preserves_long_gaps(monkeypatch):
    class Dataset:
        horizon = 7
        input_window = 20
        _target_col_idx = 2
        _samples = ((0, 0),)
        _raw_targets = (np.array([np.nan, 1000] + [np.nan] * 12 + [1100] * 6 + [99999] * 7),)
        cfg = None
        def __len__(self) -> int:
            return len(self._samples)
        def __getitem__(self, index: int):
            return torch.zeros(20, 3), torch.full((7,), 99999), {}
    monkeypatch.setattr(sweep_utils.MetricRegistry, "compute", lambda *a, **kw: {"mae": 1.0})
    model = fake_model(ChronosWrapper, horizon=7)
    sweep_utils.zero_shot_evaluate(model, Dataset(), [0])
    assert isinstance(model._pipeline, ChronosBackend)
    assert model._pipeline.inputs is not None
    history = model._pipeline.inputs[0]["target"]
    assert len(history) == 20
    assert np.isnan(history[0])
    np.testing.assert_array_equal(history[2:9], np.full(7, 1000))
    assert np.isnan(history[9:14]).all()
    assert 99999 not in history


def test_tirex_default_cuda_request_records_cpu_fallback():
    model = fake_model(TiRexWrapper, horizon=7)
    result = model.forecast([np.full(90, 1000.0)])
    assert result.metadata["requested_backend"] == "cuda"
    assert result.metadata["backend"] == "torch"
    assert result.metadata["backend_fallback_reason"] == "cpu_device"


@pytest.mark.parametrize("cls", MODELS)
def test_revision_override_is_recorded_and_unpinned_refs_rejected(cls):
    revision = "a" * 40
    model = fake_model(cls, horizon=7, revision=revision)
    result = model.forecast([np.full(90, 1000.0)])
    assert result.metadata["weight_revision"] == revision
    with pytest.raises(ValueError, match="revision"):
        cls(task="forecasting", n_vars=1, revision="main")


@pytest.mark.parametrize("invalid", [None, "not a history", 42])
def test_invalid_raw_history_container_rejected_before_inference(invalid):
    model = fake_model(ChronosWrapper)
    with pytest.raises(TypeError, match="raw target histories"):
        model.forecast(invalid)


def test_chronos_rejects_backend_without_quantile_interface(monkeypatch):
    import chronos

    monkeypatch.setattr(chronos.Chronos2Pipeline, "from_pretrained", lambda *a, **k: None)
    model = ChronosWrapper(task="forecasting", n_vars=1)
    with pytest.raises(TypeError, match="predict_quantiles"):
        model._load_pipeline()


@pytest.fixture(scope="module", params=MODELS, ids=["chronos", "timesfm", "tirex"])
def real_model(request):
    torch.set_num_threads(4)
    return request.param(task="forecasting", n_vars=1, horizon=90, device="cpu")


@pytest.fixture(scope="module", params=["cpu", "cuda:0"], ids=["cpu", "cuda"])
def fidelity_device(request: pytest.FixtureRequest) -> str:
    device = str(request.param)
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return device


@pytest.fixture(scope="module")
def fidelity_model(real_model, fidelity_device: str):
    return type(real_model)(task="forecasting", n_vars=1, horizon=90, device=fidelity_device)


@pytest.fixture(scope="module")
def direct_upstream(fidelity_model, fidelity_device: str) -> Callable[[list[NDArray[np.float32]], int], NDArray[np.float32]]:
    """Independently load pinned libraries on the SAME device as the adapter."""
    model_id, revision = PINS[type(fidelity_model)]
    device = torch.device(fidelity_device)
    if isinstance(fidelity_model, ChronosWrapper):
        from chronos import Chronos2Pipeline

        pipeline = Chronos2Pipeline.from_pretrained(
            model_id, revision=revision, device_map=fidelity_device, dtype=torch.float32,
        )
        assert next(pipeline.model.parameters()).device == device

        def chronos_median(rows: list[NDArray[np.float32]], horizon: int) -> NDArray[np.float32]:
            levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            with torch.inference_mode():
                quantiles, _point = pipeline.predict_quantiles(
                    [torch.from_numpy(row.copy()) for row in rows],
                    prediction_length=horizon, quantile_levels=levels, context_length=512,
                )
            assert all(q.shape == (1, horizon, 9) for q in quantiles)
            return np.stack([q[0, :, levels.index(0.5)].cpu().numpy() for q in quantiles])

        return chronos_median
    if isinstance(fidelity_model, TimesFMWrapper):
        from timesfm import ForecastConfig, TimesFM_2p5_200M_torch

        timesfm = TimesFM_2p5_200M_torch.from_pretrained(
            model_id, revision=revision, force_download=False, torch_compile=False,
        )
        # Upstream load_checkpoint auto-selects cuda:0 when visible. Its decode
        # reads model.device; move the actual weights AND update that device
        # before compiling, rather than comparing CPU vs GPU roundoff.
        _ = timesfm.model.to(device)
        timesfm.model.device = device
        timesfm.model.device_count = 1
        assert next(timesfm.model.parameters()).device == device
        timesfm.compile(ForecastConfig(
            max_context=512, max_horizon=96, per_core_batch_size=1,
            normalize_inputs=True, use_continuous_quantile_head=True,
            force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True,
        ))

        def timesfm_median(rows: list[NDArray[np.float32]], horizon: int) -> NDArray[np.float32]:
            with torch.inference_mode():
                _point, quantiles = timesfm.forecast(horizon=horizon, inputs=[row.copy() for row in rows])
            assert quantiles.shape == (len(rows), horizon, 10)
            return quantiles[..., 5]

        return timesfm_median
    from tirex import load_model
    from tirex.base import xlstm_available
    from tirex.models.tirex import TiRexZero

    backend = "cuda" if device.type == "cuda" and xlstm_available() else "torch"
    tirex = load_model(model_id, device=fidelity_device, backend=backend, hf_kwargs={"revision": revision})
    assert isinstance(tirex, TiRexZero)
    assert next(tirex.parameters()).device == device

    def tirex_median(rows: list[NDArray[np.float32]], horizon: int) -> NDArray[np.float32]:
        with torch.inference_mode():
            quantiles, _point = tirex.forecast(
                context=[torch.from_numpy(row.copy()) for row in rows], prediction_length=horizon,
            )
        assert isinstance(quantiles, torch.Tensor)
        assert quantiles.shape == (len(rows), horizon, 9)
        return quantiles[..., 4].cpu().numpy()

    return tirex_median


@pytest.mark.real_weights
@pytest.mark.parametrize("context", [90, 512])
@pytest.mark.parametrize("horizon", [7, 14, 30, 90])
def test_c_real_upstream_median_fidelity(fidelity_model, fidelity_device: str, direct_upstream, horizon: int, context: int):
    # Include zero variance (the native TiRex drift) AND changing values/NaNs.
    varying = (1000 + 20 * np.sin(np.arange(context, dtype=np.float32) / 8)).astype(np.float32)
    varying[:4] = np.nan
    varying[30:42] = np.nan
    raw = [np.full(context, 1000, dtype=np.float32), varying]
    before = [row.copy() for row in raw]
    expected = direct_upstream(raw, horizon)
    repeated = direct_upstream(raw, horizon)
    np.testing.assert_array_equal(repeated, expected, strict=True)
    result = fidelity_model.forecast(raw, horizon=horizon)
    assert result.metadata["device"] == fidelity_device
    actual = result.predictions
    assert actual.shape == (2, horizon)
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual, expected, strict=True)
    for row, original in zip(raw, before, strict=True):
        np.testing.assert_array_equal(row, original, strict=True)


@pytest.mark.real_weights
@pytest.mark.parametrize("horizon,context", [
    (7, 90), (14, 90), (30, 90),
    (7, 512), (14, 512), (30, 512), (90, 512),
])
def test_c_d_real_constant_within_one_percent_and_horizon_shape(real_model, horizon: int, context: int):
    # Amended criterion (c): native context90/h90 behavior is tested by fidelity,
    # not by imposing a persistence guarantee on the pretrained models.
    result = real_model.forecast(
        [np.full(context, 1000, dtype=np.float32), np.full(context, 2000, dtype=np.float32)],
        horizon=horizon,
    )
    assert result.predictions.shape == (2, horizon)
    assert result.predictions.dtype.kind == "f"
    assert np.isfinite(result.predictions).all()
    np.testing.assert_allclose(result.predictions[0], 1000, rtol=0.01, atol=0)
    np.testing.assert_allclose(result.predictions[1], 2000, rtol=0.01, atol=0)
    assert result.metadata["weight_revision"] == PINS[type(real_model)][1]


@pytest.mark.real_weights
def test_a_real_nonconstant_raw_scale_and_nan_history(real_model):
    real_model.horizon = 7
    raw = 1000 + 20 * np.sin(np.arange(90, dtype=np.float32) / 8)
    raw[:4] = np.nan
    raw[30:42] = np.nan
    before = raw.copy()
    result = real_model.forecast([raw])
    assert np.isfinite(result.predictions).all()
    assert (result.predictions > 500).all()
    assert (result.predictions < 2000).all()
    np.testing.assert_array_equal(raw, before)


@pytest.mark.real_weights
def test_real_chronos_past_only_covariates():
    torch.set_num_threads(4)
    model = ChronosWrapper(task="forecasting", n_vars=1, horizon=7, device="cpu")
    result = model.forecast([np.full(90, 1000.0)], past_covariates=[{"pressure": np.arange(90, dtype=np.float32)}])
    assert result.predictions.shape == (1, 7)
    np.testing.assert_allclose(result.predictions, 1000, rtol=0.01)
