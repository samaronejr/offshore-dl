"""Tests for wavelet feature extraction."""

from __future__ import annotations

import numpy as np
import torch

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
