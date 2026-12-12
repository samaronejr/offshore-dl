from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path

import pytest

from offshore_dl.campaigns.stage1_hpo_authority import (
    Stage1AuthorityError,
    load_federated_campaign,
)
from offshore_dl.campaigns.stage1_hpo_publication import publish_campaign_validation
from offshore_dl.evaluation.scalar_metric import JsonObject, is_json_object
from tests.stage1_hpo_adversarial_fixtures import mutate_artifact
from tests.stage1_hpo_federation_fixtures import (
    ArtifactMutation,
    build_federated_fixture,
    rewrite_manifest,
)


@pytest.mark.parametrize(
    "mutation",
    (
        "29_trials",
        "31_trials",
        "four_trial_folds",
        "six_trial_folds",
        "four_final_folds",
        "six_final_folds",
        "running",
        "waiting",
        "foreign",
        "diagnostic",
    ),
)
def test_campaign_rejects_non_stage1_artifact_when_protocol_drifts(
    tmp_path: Path,
    mutation: ArtifactMutation,
) -> None:
    # Given: a frozen seven-model manifest with one semantically drifted artifact.
    manifest_path, manifest = build_federated_fixture(tmp_path)
    mutate_artifact(manifest, "lstm", mutation)
    rewrite_manifest(manifest_path, manifest)

    # When: the immutable federation authority validates the manifest.
    with pytest.raises(Stage1AuthorityError):
        _ = load_federated_campaign(manifest_path)

    # Then: no derived summary is published.
    assert not (tmp_path / "derived/stage1_hpo_summary.json").exists()


@pytest.mark.parametrize(
    "field,value",
    (
        ("seed", 7),
        ("final_evaluation", False),
        ("trials", 29),
        ("trial_folds", 4),
        ("final_folds", 6),
    ),
)
def test_campaign_rejects_frozen_protocol_drift(
    tmp_path: Path,
    field: str,
    value: int | bool,
) -> None:
    # Given: a manifest whose frozen protocol differs from Stage-1.
    manifest_path, manifest = build_federated_fixture(tmp_path)
    protocol = manifest["protocol"]
    assert is_json_object(protocol)
    protocol[field] = value
    rewrite_manifest(manifest_path, manifest)

    # When/Then: validation rejects before publication.
    with pytest.raises(Stage1AuthorityError):
        _ = load_federated_campaign(manifest_path)
    assert not (tmp_path / "derived/stage1_hpo_summary.json").exists()


def _wrong_model_set(manifest: JsonObject, _tmp_path: Path) -> None:
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list)
    _ = artifacts.pop()


def _duplicate_ref(manifest: JsonObject, _tmp_path: Path) -> None:
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list)
    artifacts.append(copy.deepcopy(artifacts[0]))


def _stale_source(manifest: JsonObject, _tmp_path: Path) -> None:
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list) and is_json_object(artifacts[0])
    source = artifacts[0]["source"]
    assert is_json_object(source)
    source["commit"] = "3" * 40


def _stale_tree(manifest: JsonObject, _tmp_path: Path) -> None:
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list) and is_json_object(artifacts[0])
    source = artifacts[0]["source"]
    assert is_json_object(source)
    source["tree"] = "4" * 40


def _hash_drift(manifest: JsonObject, _tmp_path: Path) -> None:
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list) and is_json_object(artifacts[0])
    artifact = artifacts[0]["artifact"]
    assert is_json_object(artifact)
    artifact["sha256"] = "0" * 64


def _relative_path(manifest: JsonObject, _tmp_path: Path) -> None:
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list) and is_json_object(artifacts[0])
    artifact = artifacts[0]["artifact"]
    assert is_json_object(artifact)
    artifact["path"] = "relative.json"


def _root_drift(manifest: JsonObject, _tmp_path: Path) -> None:
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list) and is_json_object(artifacts[0])
    artifacts[0]["source_root"] = str(_tmp_path / "source-patchtst")


def _symlink_drift(manifest: JsonObject, tmp_path: Path) -> None:
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list) and is_json_object(artifacts[0])
    artifact = artifacts[0]["artifact"]
    assert is_json_object(artifact)
    target = Path(str(artifact["path"]))
    link = tmp_path / "source-lstm/link.json"
    link.symlink_to(target)
    artifact["path"] = str(link)


def _missing_receipt(manifest: JsonObject, _tmp_path: Path) -> None:
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list) and is_json_object(artifacts[0])
    receipts = artifacts[0]["receipts"]
    assert is_json_object(receipts)
    del receipts["finish"]


def _missing_sidecar(manifest: JsonObject, _tmp_path: Path) -> None:
    artifacts = manifest["artifacts"]
    assert isinstance(artifacts, list)
    row = next(
        value
        for value in artifacts
        if is_json_object(value) and value.get("model") == "fkmad"
    )
    del row["prediction"]


def _cancelled(manifest: JsonObject, _tmp_path: Path) -> None:
    manifest["campaign_status"] = "cancelled"


def _invalid_frozen(manifest: JsonObject, _tmp_path: Path) -> None:
    manifest["validation_status"] = "invalid"


def _mutator_id(mutator: Callable[[JsonObject, Path], None]) -> str:
    return mutator.__name__


@pytest.mark.parametrize(
    "mutator",
    (
        _wrong_model_set,
        _duplicate_ref,
        _stale_source,
        _stale_tree,
        _hash_drift,
        _relative_path,
        _root_drift,
        _symlink_drift,
        _missing_receipt,
        _missing_sidecar,
        _cancelled,
        _invalid_frozen,
    ),
    ids=_mutator_id,
)
def test_campaign_rejects_identity_or_state_drift_before_summary(
    tmp_path: Path,
    mutator: Callable[[JsonObject, Path], None],
) -> None:
    # Given: one adversarial identity, path, receipt, or campaign-state mutation.
    manifest_path, manifest = build_federated_fixture(tmp_path)
    mutator(manifest, tmp_path)
    rewrite_manifest(manifest_path, manifest)

    # When/Then: authority rejects and leaves the derived root unpublished.
    with pytest.raises(Stage1AuthorityError):
        _ = load_federated_campaign(manifest_path)
    assert not (tmp_path / "derived/stage1_hpo_summary.json").exists()


def test_valid_campaign_writes_hash_bound_summary_and_receipt(tmp_path: Path) -> None:
    # Given: seven immutable, valid Stage-1 references.
    manifest_path, _ = build_federated_fixture(tmp_path)

    # When: validation and publication complete.
    campaign = load_federated_campaign(manifest_path)
    receipt_path = publish_campaign_validation(campaign)

    # Then: only derived campaign-root outputs exist.
    assert receipt_path == tmp_path / "derived/stage1_hpo_validation_bundle.json"
    assert not (tmp_path / "derived/stage1_hpo_summary.json").exists()
    assert receipt_path.is_file()
