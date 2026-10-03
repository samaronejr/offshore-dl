from __future__ import annotations

from pathlib import Path

import pytest

from offshore_dl.campaigns.stage1_hpo_authority import (
    Stage1AuthorityError,
    load_federated_campaign,
)
from tests.stage1_hpo_adversarial_fixtures import (
    add_arbitrary_source_equivalence,
    mutate_artifact,
    mutate_receipt,
    substitute_authenticated_identity,
)
from tests.stage1_hpo_federation_fixtures import (
    TREE,
    ArtifactMutation,
    ReceiptMutation,
    add_valid_source_equivalence,
    build_federated_fixture,
    rewrite_manifest,
)


@pytest.mark.parametrize(
    "mutation",
    (
        ReceiptMutation("lstm", "authority", "status", "cancelled"),
        ReceiptMutation("lstm", "validator", "status", "invalid"),
        ReceiptMutation("lstm", "start", "status", "cancelled"),
        ReceiptMutation("lstm", "finish", "status", "cancelled"),
        ReceiptMutation("lstm", "finish", "terminal", False),
        ReceiptMutation("lstm", "validator", "model", "patchtst"),
        ReceiptMutation("lstm", "validator", "campaign_id", "fallback-campaign"),
        ReceiptMutation("lstm", "validator", "attempt_id", "attempt-fallback-1"),
        ReceiptMutation(
            "lstm",
            "validator",
            "artifact",
            {"path": "/tmp/rebound.json", "sha256": "3" * 64},
        ),
        ReceiptMutation(
            "lstm",
            "validator",
            "source",
            {"commit": "3" * 40, "tree": TREE},
        ),
        ReceiptMutation(
            "lstm",
            "validator",
            "source",
            {"commit": "1" * 40, "tree": "3" * 40},
        ),
    ),
    ids=(
        "cancelled-authority",
        "invalid-validator",
        "invalid-start",
        "cancelled-finish",
        "nonterminal-finish",
        "wrong-model",
        "wrong-campaign",
        "wrong-attempt",
        "rebound-artifact",
        "stale-source",
        "stale-tree",
    ),
)
def test_semantically_invalid_receipt_rejects_after_hash_rebinding(
    tmp_path: Path,
    mutation: ReceiptMutation,
) -> None:
    # Given: a receipt with invalid semantics and a recomputed manifest hash.
    manifest_path, manifest = build_federated_fixture(tmp_path)
    mutate_receipt(manifest, mutation)
    rewrite_manifest(manifest_path, manifest)

    # When/Then: semantic authority rejects before derived publication.
    with pytest.raises(Stage1AuthorityError):
        _ = load_federated_campaign(manifest_path)
    assert not any((tmp_path / "derived").iterdir())


@pytest.mark.parametrize(
    "field,attacker_value",
    (
        ("config", "attacker-config-not-default"),
        ("preprocessing", "attacker-preprocessing-not-default"),
        ("search_space", "attacker-search-not-default"),
        ("split", "attacker-split-not-default"),
        ("dataset", "attacker-dataset-not-default"),
        ("environment", "attacker-environment-not-default"),
    ),
)
def test_globally_consistent_unbound_identity_substitution_rejects(
    tmp_path: Path,
    field: str,
    attacker_value: str,
) -> None:
    # Given: manifest, rows, and all receipt hashes agree on an attacker value.
    manifest_path, manifest = build_federated_fixture(tmp_path)
    substitute_authenticated_identity(manifest, field, attacker_value)
    rewrite_manifest(manifest_path, manifest)

    # When/Then: immutable artifact authority still detects the substitution.
    with pytest.raises(Stage1AuthorityError):
        _ = load_federated_campaign(manifest_path)


def test_typed_binary_source_equivalence_binds_exact_sources_and_paths(
    tmp_path: Path,
) -> None:
    # Given: a typed binary source-equivalence receipt with exact path coverage.
    manifest_path, manifest = build_federated_fixture(tmp_path)
    add_valid_source_equivalence(manifest, "lstm")
    rewrite_manifest(manifest_path, manifest)

    # When: federation authority parses the receipt.
    campaign = load_federated_campaign(manifest_path)

    # Then: exact from/to identities and path set are retained as typed evidence.
    evidence = campaign.artifacts[0].source_equivalence
    assert evidence is not None
    assert evidence.from_source.commit == "1" * 40
    assert evidence.to_source.commit == "4" * 40
    assert evidence.paths == (
        "configs/models/lstm.yaml",
        "src/offshore_dl/models/lstm.py",
    )


def test_arbitrary_source_equivalence_object_rejects(tmp_path: Path) -> None:
    # Given: a hash-correct but untyped source-equivalence object.
    manifest_path, manifest = build_federated_fixture(tmp_path)
    add_arbitrary_source_equivalence(manifest, "lstm")
    rewrite_manifest(manifest_path, manifest)

    # When/Then: it cannot authenticate source equivalence.
    with pytest.raises(Stage1AuthorityError):
        _ = load_federated_campaign(manifest_path)


@pytest.mark.parametrize(
    "mutation",
    ("seed_7", "final_evaluation_false"),
)
def test_explicit_artifact_execution_contradiction_rejects(
    tmp_path: Path,
    mutation: ArtifactMutation,
) -> None:
    # Given: receipts claim Stage-1 while the artifact explicitly contradicts it.
    manifest_path, manifest = build_federated_fixture(tmp_path)
    mutate_artifact(manifest, "lstm", mutation)
    rewrite_manifest(manifest_path, manifest)

    # When/Then: immutable artifact evidence wins over manifest assertions.
    with pytest.raises(Stage1AuthorityError):
        _ = load_federated_campaign(manifest_path)
