from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from offshore_dl.training.supcon import SupConPreTrainer


EXPECTED_ERROR = (
    "SupConPreTrainer requires a representation extractor; "
    "refusing to train on classification logits"
)


class TinySupConDataset(Dataset):
    def __init__(self) -> None:
        self.features = torch.arange(48, dtype=torch.float32).reshape(4, 6, 2) / 48.0
        self.labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict[str, int]]:
        return self.features[index], int(self.labels[index].item()), {"index": index}


class DummyLogitsOnlyClassifier(nn.Module):
    n_vars = 2

    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(12, 3)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(features.flatten(start_dim=1))


class DummyFeatureExtractorModel(nn.Module):
    n_vars = 2
    forward_calls = 0
    feature_calls = 0

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(2, 5)
        self.classifier = nn.Linear(5, 3)

    def forward_features(self, features: torch.Tensor) -> torch.Tensor:
        type(self).feature_calls += 1
        return self.encoder(features.mean(dim=1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        type(self).forward_calls += 1
        raise AssertionError("SupCon pretraining must not use classification logits")


def test_supcon_logits_only_classifier_raises_exact_runtime_error() -> None:
    # Given: a classifier that exposes only classification logits.
    dataset = TinySupConDataset()
    pretrainer = SupConPreTrainer(DummyLogitsOnlyClassifier, {}, projection_dim=4)

    # When / Then: pretraining refuses to use logits as representations.
    with pytest.raises(RuntimeError, match=EXPECTED_ERROR):
        pretrainer.pretrain(dataset, [0, 1, 2, 3], epochs=1, batch_size=4)


def test_supcon_representation_extractor_trains_without_logits_forward() -> None:
    # Given: a model with an explicit feature extractor and a forbidden logits path.
    DummyFeatureExtractorModel.forward_calls = 0
    DummyFeatureExtractorModel.feature_calls = 0
    dataset = TinySupConDataset()
    pretrainer = SupConPreTrainer(DummyFeatureExtractorModel, {}, projection_dim=4)

    # When: SupCon pretraining runs for one full batch.
    encoder_state = pretrainer.pretrain(dataset, [0, 1, 2, 3], epochs=1, batch_size=4)

    # Then: representations came from forward_features, not forward logits.
    assert DummyFeatureExtractorModel.feature_calls > 0
    assert DummyFeatureExtractorModel.forward_calls == 0
    assert "encoder.weight" in encoder_state
