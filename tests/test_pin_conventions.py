from __future__ import annotations

import hashlib
import json

import pytest

from offshore_dl.campaigns.pin_conventions import (
    PIP_FREEZE_IDENTITY_ALGORITHM,
    PIP_FREEZE_IDENTITY_COMMAND,
    STAGE1_PARAM_IDENTITY_SCHEMA,
    STAGE1_PARAM_IDENTITY_SCHEMA_VERSION,
    PinConventionError,
    canonical_digest,
    canonical_pip_freeze_sha256,
    digest_of_text,
    normalize_historical_digest,
    stage1_hpo_param_identity,
)

CANONICAL = "sha256:" + "a" * 64
BARE = "b" * 64


def _payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "dataset": "3w",
        "task": "classification",
        "model": "lstm",
        "seed": 42,
        "n_trials": 30,
        "trial_folds": 5,
        "final_eval": True,
        "objective_metric": "f1_macro",
        "objective_direction": "maximize",
        "sampler": "TPESampler",
        "pruner": "MedianPruner",
        "search_space": {"hidden_size": [128, 256, 512]},
        "fixed_model_params": {"bidirectional": True},
        "fixed_training_params": {"batch_size": 64},
        "split_protocol_sha256": CANONICAL,
        "feature_schema_hash": CANONICAL,
        "preprocessing_profile": "A0_current_baseline",
        "imputation_policy": "train_only_median",
    }
    payload.update(overrides)
    return payload


def test_canonical_digest_accepts_only_the_prefixed_lowercase_form() -> None:
    # Given: one canonical digest and several non-canonical spellings.
    # When/Then: only the canonical form survives a new-identity boundary.
    assert canonical_digest(CANONICAL, field="f") == CANONICAL
    for bad in (BARE, CANONICAL.upper(), "sha256:" + "A" * 64, "sha256:xyz", 7):
        with pytest.raises(PinConventionError, match="canonical sha256"):
            canonical_digest(bad, field="f")


def test_historical_boundary_normalizes_bare_digest_without_mutating_the_source() -> None:
    # Given: a historical artifact recording a bare 64-hex digest.
    recorded = {"sif_sha256": BARE}
    original = json.dumps(recorded, sort_keys=True)

    # When: the value is read across the explicit historical boundary.
    normalized = normalize_historical_digest(recorded["sif_sha256"], field="sif_sha256")

    # Then: it is canonical downstream and the recorded bytes are untouched.
    assert normalized == f"sha256:{BARE}"
    assert json.dumps(recorded, sort_keys=True) == original
    assert normalize_historical_digest(CANONICAL, field="f") == CANONICAL
    with pytest.raises(PinConventionError):
        normalize_historical_digest("not-a-digest", field="f")


def test_pip_freeze_identity_is_the_declared_algorithm_and_command() -> None:
    # Given: the owner-declared command and canonicalization.
    assert PIP_FREEZE_IDENTITY_ALGORITHM == (
        "pip-freeze-all-sorted-nonempty-no-terminal-newline-v1"
    )
    assert PIP_FREEZE_IDENTITY_COMMAND == (
        "/opt/venv/bin/python",
        "-s",
        "-m",
        "pip",
        "freeze",
        "--all",
    )

    # When: unsorted input with blank lines and stray whitespace is hashed.
    text = "  zulu==1.0  \n\nalpha==2.0\n   \nmike==3.0\n"

    # Then: it equals sha256 of sorted non-empty stripped lines with no terminal newline.
    expected_body = "alpha==2.0\nmike==3.0\nzulu==1.0"
    assert not expected_body.endswith("\n")
    expected = "sha256:" + hashlib.sha256(expected_body.encode("utf-8")).hexdigest()
    assert canonical_pip_freeze_sha256(text) == expected


def test_pip_freeze_identity_ignores_input_line_order_and_blank_padding() -> None:
    # Given: the same package set presented two different ways.
    a = "b==2\na==1\n"
    b = "\n a==1 \n\nb==2\n\n"

    # When/Then: the identity is order and padding invariant.
    assert canonical_pip_freeze_sha256(a) == canonical_pip_freeze_sha256(b)


def test_stage1_param_identity_is_deterministic_and_schema_bound() -> None:
    # Given: the same protocol payload built twice with different key order.
    first = stage1_hpo_param_identity(_payload())
    shuffled = dict(reversed(list(_payload().items())))

    # When/Then: the identity is stable and matches an independent computation.
    assert first == stage1_hpo_param_identity(shuffled)
    body = {
        "schema": STAGE1_PARAM_IDENTITY_SCHEMA,
        "schema_version": STAGE1_PARAM_IDENTITY_SCHEMA_VERSION,
        **_payload(),
    }
    expected = digest_of_text(
        json.dumps(
            body,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    )
    assert first == expected


def test_stage1_param_identity_changes_when_any_owned_protocol_field_changes() -> None:
    # Given: the baseline protocol identity.
    baseline = stage1_hpo_param_identity(_payload())

    # When/Then: every owned field is load-bearing.
    for field, value in (
        ("model", "deeponet"),
        ("seed", 41),
        ("n_trials", 29),
        ("trial_folds", 3),
        ("final_eval", False),
        ("objective_direction", "minimize"),
        ("sampler", "RandomSampler"),
        ("search_space", {"hidden_size": [128]}),
        ("imputation_policy", "global_median"),
    ):
        assert stage1_hpo_param_identity(_payload(**{field: value})) != baseline, field


def test_stage1_param_identity_rejects_campaign_authority_fields() -> None:
    # Given: payloads contaminated with identities the authority owns.
    for forbidden, value in (
        ("source_commit", "b88aa8e"),
        ("dataset_fingerprint", "ee6062d1"),
        ("environment_contract_sha256", CANONICAL),
        ("results_root", "/tmp/x"),
        ("slurm_job_id", "70"),
        ("hostname", "caloba50"),
        ("created_utc", "2026-08-26T00:00:00Z"),
    ):
        # When/Then: the identity refuses to absorb them.
        with pytest.raises(PinConventionError, match="must not own"):
            stage1_hpo_param_identity(_payload(**{forbidden: value}))


def test_stage1_param_identity_requires_every_owned_field_and_rejects_extras() -> None:
    # Given: a payload missing an owned field, and one carrying an undeclared field.
    incomplete = _payload()
    del incomplete["pruner"]
    with pytest.raises(PinConventionError, match="missing owned fields"):
        stage1_hpo_param_identity(incomplete)

    # When/Then: undeclared fields are refused rather than silently hashed.
    with pytest.raises(PinConventionError, match="undeclared fields"):
        stage1_hpo_param_identity(_payload(extra_knob=1))


def test_stage1_param_identity_requires_canonical_digests_for_bound_hashes() -> None:
    # Given: bound hashes supplied in the bare historical form.
    # When/Then: a NEW identity refuses them; they must be normalized first.
    with pytest.raises(PinConventionError, match="feature_schema_hash"):
        stage1_hpo_param_identity(_payload(feature_schema_hash=BARE))
    with pytest.raises(PinConventionError, match="split_protocol_sha256"):
        stage1_hpo_param_identity(_payload(split_protocol_sha256=BARE))
