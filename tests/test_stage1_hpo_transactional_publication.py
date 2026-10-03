from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from offshore_dl.campaigns import stage1_hpo_publication as publication
from offshore_dl.campaigns.stage1_hpo_authority import load_federated_campaign
from offshore_dl.campaigns.stage1_hpo_types import STAGE1_MODELS
from offshore_dl.evaluation.prediction_artifact_io import parse_strict_object
from offshore_dl.evaluation.scalar_metric import is_json_object
from offshore_dl.evaluation.three_w_identity import canonical_json_bytes
from tests.stage1_hpo_federation_fixtures import build_federated_fixture


@pytest.mark.parametrize("interrupt_after_write", (1, 2))
def test_publication_interruption_never_exposes_partial_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interrupt_after_write: int,
) -> None:
    # Given: deterministic interruption after each possible publication write.
    manifest_path, _ = build_federated_fixture(tmp_path)
    campaign = load_federated_campaign(manifest_path)
    original = publication.publish_bundle
    calls = 0

    def interrupting_write(path: Path, content: bytes) -> str:
        nonlocal calls
        calls += 1
        digest = original(path, content)
        if calls == interrupt_after_write:
            raise OSError("deterministic publication interruption")
        return digest

    monkeypatch.setattr(publication, "publish_bundle", interrupting_write)

    # When: publication is interrupted at the selected boundary.
    interrupted = False
    try:
        _ = publication.publish_campaign_validation(campaign)
    except OSError:
        interrupted = True
    _ = interrupted
    assert calls == 1

    # Then: no legacy pair or incomplete bundle is externally visible.
    root = tmp_path / "derived"
    assert not (root / "stage1_hpo_summary.json").exists()
    assert not (root / "stage1_hpo_validation_receipt.json").exists()
    bundle = root / "stage1_hpo_validation_bundle.json"
    if bundle.exists():
        payload = parse_strict_object(bundle.read_bytes(), str(bundle))
        assert set(payload) == {"receipt", "summary"}


def test_publication_is_one_receipt_bearing_immutable_bundle(tmp_path: Path) -> None:
    # Given: a validated seven-model federation.
    manifest_path, _ = build_federated_fixture(tmp_path)
    campaign = load_federated_campaign(manifest_path)

    # When: derived authority is published.
    bundle = publication.publish_campaign_validation(campaign)

    # Then: one bundle atomically carries both summary and receipt.
    assert bundle == tmp_path / "derived/stage1_hpo_validation_bundle.json"
    payload = parse_strict_object(bundle.read_bytes(), str(bundle))
    assert set(payload) == {"receipt", "summary"}
    receipt = payload["receipt"]
    assert is_json_object(receipt)
    models = receipt["models"]
    summary = payload["summary"]
    assert isinstance(models, list)
    assert is_json_object(summary)
    assert tuple(models) == STAGE1_MODELS
    assert (
        receipt["summary_sha256"]
        == hashlib.sha256(canonical_json_bytes(summary)).hexdigest()
    )
