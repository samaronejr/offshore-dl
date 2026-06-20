import numpy as np
import pytest
import torch

from offshore_dl.data.classification_transforms import (
    fit_classification_window_transform,
    infer_channel_policy,
)


class TinyDataset:
    def __init__(self, windows):
        self.windows = [torch.as_tensor(w, dtype=torch.float32) for w in windows]

    def __getitem__(self, idx):
        return self.windows[idx], int(idx % 2), {"idx": idx}

    def __len__(self):
        return len(self.windows)


def test_infer_channel_policy_keeps_estado_channels_as_state():
    policy = infer_channel_policy(
        4,
        ["P-PDG", "ESTADO-M1", "QGL", "ESTADO-XO"],
    )

    assert policy.continuous_indices == (0, 2)
    assert policy.state_indices == (1, 3)


def test_robust_transform_fits_train_indices_only_and_preserves_state_channel():
    train = np.array([[1.0, 0.0], [2.0, 1.0], [100.0, 0.0]])
    heldout = np.array([[1000.0, 1.0], [2000.0, 0.0], [3000.0, 1.0]])
    dataset = TinyDataset([train, heldout])

    transform = fit_classification_window_transform(
        dataset,
        [0],
        profile="robust_clip_scale",
        sensor_columns=["P-PDG", "ESTADO-M1"],
        clip_quantiles=(0.0, 100.0),
    )
    out = transform.transform_tensor(torch.as_tensor(heldout, dtype=torch.float32))

    # Continuous channel uses train median/IQR; heldout values are clipped to the
    # train max and therefore do not reveal heldout magnitudes to fit stats.
    assert torch.isfinite(out).all()
    assert out[:, 0].max().item() <= (100.0 - 2.0) / 49.5 + 1e-6
    # State channel passes through unchanged by explicit policy.
    assert torch.equal(out[:, 1], torch.as_tensor([1.0, 0.0, 1.0]))
    assert transform.metadata()["transform_fit_scope"] == "train_only"


def test_delta_rolling_profile_appends_only_continuous_auxiliary_channels():
    time = np.arange(32, dtype=np.float32)
    window = np.column_stack(
        [
            1.0 + 2.0 * time,
            (time % 2).astype(np.float32),
            10.0 + 10.0 * time,
        ]
    )
    dataset = TinyDataset([window])

    transform = fit_classification_window_transform(
        dataset,
        [0],
        profile="delta_rolling",
        sensor_columns=["P-PDG", "ESTADO-M1", "QGL"],
        rolling_window=2,
    )
    out = transform.transform_tensor(torch.as_tensor(window, dtype=torch.float32))

    # Original 3 vars + delta/rolling mean/rolling std for 2 continuous vars.
    assert out.shape == (32, 9)
    # First causal delta is zero; second delta uses only t and t-1.
    assert torch.equal(out[0, 3:5], torch.zeros(2))
    assert torch.equal(out[1, 3:5], torch.as_tensor([2.0, 10.0]))
    assert transform.output_n_vars == 9


def test_delta_rolling_rejects_short_feature_matrices():
    dataset = TinyDataset([np.ones((14, 3), dtype=np.float32)])

    with pytest.raises(ValueError, match="raw temporal windows"):
        fit_classification_window_transform(dataset, [0], profile="delta_rolling")
