"""Tests for wavelet feature extraction."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import offshore_dl.data.feature_extractor as feature_extractor
from offshore_dl.data.datasets import ThreeWFeatureDataset, ThreeWWaveletDataset
from offshore_dl.data.feature_extractor import MultiScaleFeatureExtractor, WaveletFeatureExtractor


def test_wavelet_feature_extractor_output_shape() -> None:
    extractor = WaveletFeatureExtractor(scales=[30, 90, 180, 360])
    window = np.random.default_rng(42).standard_normal((720, 27)).astype(np.float32)

    features = extractor.extract(window)

    assert features.shape == (4, 27)


def test_wavelet_feature_extractor_handles_nan_input() -> None:
    extractor = WaveletFeatureExtractor(scales=[30, 90, 180, 360])
    window = np.full((720, 27), np.nan, dtype=np.float32)

    features = extractor.extract(window)

    assert np.array_equal(features, np.zeros((4, 27), dtype=np.float32))
    assert np.isfinite(features).all()


def test_wavelet_feature_extractor_is_deterministic() -> None:
    extractor = WaveletFeatureExtractor(scales=[30, 90, 180, 360])
    window = np.random.default_rng(7).standard_normal((720, 27)).astype(np.float32)

    first = extractor.extract(window)
    second = extractor.extract(window)

    assert np.array_equal(first, second)


def test_wavelet_feature_extractor_uses_pywt_backend(monkeypatch) -> None:
    calls = []

    class PywtBackend:
        def cwt(self, signal_1d, valid_scales, wavelet):
            calls.append((signal_1d.copy(), list(valid_scales), wavelet))
            coefficients = np.ones((len(valid_scales), signal_1d.size), dtype=np.float64)
            return coefficients, np.asarray(valid_scales, dtype=np.float64)

    monkeypatch.setattr(feature_extractor, "pywt", PywtBackend())
    extractor = WaveletFeatureExtractor(scales=[1, 3], wavelet="morl")
    window = np.arange(8, dtype=np.float32).reshape(4, 2)

    features = extractor.extract(window)

    assert len(calls) == 2
    assert calls[0][1:] == ([1, 3], "morl")
    assert np.array_equal(features, np.full((2, 2), np.log1p(4.0), dtype=np.float32))


def test_wavelet_feature_extractor_raises_exact_runtime_error_when_pywt_absent(
    monkeypatch,
) -> None:
    monkeypatch.setattr(feature_extractor, "pywt", None)

    with pytest.raises(RuntimeError) as exc_info:
        WaveletFeatureExtractor(scales=[30])

    assert str(exc_info.value) == (
        "WaveletFeatureExtractor requires pywt for reproducible features"
    )


def test_wavelet_feature_extractor_records_backend_metadata() -> None:
    extractor = WaveletFeatureExtractor(scales=[30])

    assert extractor.metadata()["wavelet_backend"] == "pywt"


def test_threew_wavelet_dataset_metadata_exposes_pywt_backend(monkeypatch) -> None:
    def fake_feature_metadata(self):
        return {
            "class": "ThreeWFeatureDataset",
            "length": 1,
            "n_features": 14,
            "original_window_size": 720,
            "existing_key": "preserved",
        }

    monkeypatch.setattr(ThreeWFeatureDataset, "get_metadata", fake_feature_metadata)

    dataset = ThreeWWaveletDataset.__new__(ThreeWWaveletDataset)
    dataset.wavelet_scales = [30, 90, 180, 360]
    dataset.wavelet_extractor = WaveletFeatureExtractor(scales=dataset.wavelet_scales)
    dataset.n_features = 18
    dataset.n_stat_features = 14
    dataset.n_wavelet_features = 4

    metadata = ThreeWWaveletDataset.get_metadata(dataset)

    assert metadata["existing_key"] == "preserved"
    assert metadata["wavelet_backend"] == "pywt"


def test_multiscale_feature_extractor_stacks_scale_blocks() -> None:
    extractor = MultiScaleFeatureExtractor(scales=[360, 720])
    window = np.random.default_rng(11).standard_normal((720, 27)).astype(np.float32)

    features = extractor.extract(window)

    assert features.shape == (28, 27)
    assert np.isfinite(features).all()


def test_threew_wavelet_dataset_concatenates_stat_and_wavelet_features(monkeypatch) -> None:
    stat_features = torch.zeros((14, 27), dtype=torch.float32)
    raw_tensor = torch.ones((720, 27), dtype=torch.float32)

    def fake_super_getitem(self, index: int):
        return stat_features, 8, {"instance_id": "well-wavelet"}

    monkeypatch.setattr(ThreeWFeatureDataset, "__getitem__", fake_super_getitem)

    dataset = ThreeWWaveletDataset.__new__(ThreeWWaveletDataset)
    dataset._inner = [(raw_tensor, 8, {"instance_id": "well-wavelet"})]
    dataset._wavelet_cache = [None]
    dataset.wavelet_extractor = WaveletFeatureExtractor(scales=[30, 90, 180, 360])

    combined, label, metadata = ThreeWWaveletDataset.__getitem__(dataset, 0)

    assert combined.shape == (18, 27)
    assert label == 8
    assert metadata["instance_id"] == "well-wavelet"
    assert dataset._wavelet_cache[0] is not None
    assert torch.isfinite(combined).all()
