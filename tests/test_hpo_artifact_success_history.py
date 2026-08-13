from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
import scripts.run_optuna_hpo as producer
import scripts.validate_hpo_3w_results as validator

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    JsonValue,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.hpo_result_schema import (
    ArtifactKind,
    ClaimGradeHpoResult,
    ValidationStatus,
    assess_hpo_model_result,
    parse_result_artifact,
)
from tests.test_hpo_artifact_pipeline import valid_v2_artifact


@pytest.mark.parametrize(
    ("extra_args", "allow_incomplete"),
    [
        ([], False),
        (["--skip-existing"], False),
        (["--skip-existing"], True),
        (["--force"], False),
    ],
    ids=["ordinary", "skip_existing", "diagnostic_environment", "force"],
)
def test_successful_rerun_preserves_legacy_bytes_and_publishes_versioned_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_args: list[str],
    allow_incomplete: bool,
) -> None:
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    artifact.parent.mkdir(parents=True)
    original = b'{"legacy":true,"hpo":{"best_params":{"lr":0.1},"n_trials":1}}\n'
    _ = artifact.write_bytes(original)
    before_sha = hashlib.sha256(original).hexdigest()

    def successful_result(*_args: JsonValue, **_kwargs: JsonValue) -> JsonObject:
        return valid_v2_artifact()

    monkeypatch.setattr(producer, "run_3w_hpo", successful_result)
    if allow_incomplete:
        monkeypatch.setenv("ALLOW_INCOMPLETE", "1")
    else:
        monkeypatch.delenv("ALLOW_INCOMPLETE", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "fkmad",
            "--n-trials",
            "1",
            "--device",
            "cpu",
            "--campaign-id",
            "campaign",
            "--output-dir",
            str(tmp_path),
            *extra_args,
        ],
    )

    producer.main()

    versioned = artifact.with_name("fkmad.hpo-v2.json")
    claim_payload = parse_json_value(versioned.read_text())
    summary = parse_json_value((artifact.parent / "summary.json").read_text())
    validation_summary, all_valid = validator.build_summary(
        output_dir=tmp_path,
        campaign_id="campaign",
        models=["fkmad"],
        allow_incomplete=False,
    )
    assert is_json_object(claim_payload)
    assert is_json_object(summary)
    summary_row = summary.get("fkmad")
    assert is_json_object(summary_row)
    assert artifact.read_bytes() == original
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == before_sha
    assert isinstance(
        assess_hpo_model_result(claim_payload, dataset="3w"),
        ClaimGradeHpoResult,
    )
    assert summary_row["status"] == "ok"
    assert summary_row["path"] == str(versioned)
    assert all_valid is True
    assert validation_summary["fkmad"]["status"] == "ok"
    assert validation_summary["fkmad"]["path"] == str(versioned)


def test_repeated_successful_rerun_preserves_prior_claim_and_versions_next(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: immutable legacy bytes and one previously published v2 claim.
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    artifact.parent.mkdir(parents=True)
    legacy_bytes = b'{"legacy":true,"hpo":{"n_trials":1}}\n'
    _ = artifact.write_bytes(legacy_bytes)
    first_claim = artifact.with_name("fkmad.hpo-v2.json")
    _ = first_claim.write_text(json.dumps(valid_v2_artifact(), allow_nan=False))
    first_claim_bytes = first_claim.read_bytes()

    def successful_result(*_args: JsonValue, **_kwargs: JsonValue) -> JsonObject:
        return valid_v2_artifact()

    monkeypatch.setattr(producer, "run_3w_hpo", successful_result)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "fkmad",
            "--n-trials",
            "1",
            "--device",
            "cpu",
            "--campaign-id",
            "campaign",
            "--output-dir",
            str(tmp_path),
        ],
    )

    # When: the producer performs another successful ordinary rerun.
    producer.main()

    # Then: both historical files survive and the new claim gets the next path.
    next_claim = artifact.with_name("fkmad.hpo-v2-2.json")
    summary = parse_json_value((artifact.parent / "summary.json").read_text())
    assert is_json_object(summary)
    summary_row = summary.get("fkmad")
    assert is_json_object(summary_row)
    assert artifact.read_bytes() == legacy_bytes
    assert first_claim.read_bytes() == first_claim_bytes
    assert next_claim.exists()
    assert summary_row["path"] == str(next_claim)


def test_conflicting_reserved_envelope_preserves_legacy_and_writes_typed_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    artifact.parent.mkdir(parents=True)
    original = b'{"legacy":true,"hpo":{"n_trials":1}}\n'
    _ = artifact.write_bytes(original)

    def conflicting_result(*_args: JsonValue, **_kwargs: JsonValue) -> JsonObject:
        payload = valid_v2_artifact()
        payload.update(
            {
                "artifact_kind": "fixed_parameter_result",
                "hpo_schema_version": 999,
                "trial_metric_schema_version": 999,
                "validation_status": "invalid",
                "claim_grade": False,
            }
        )
        return payload

    monkeypatch.setattr(producer, "run_3w_hpo", conflicting_result)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "fkmad",
            "--n-trials",
            "1",
            "--device",
            "cpu",
            "--campaign-id",
            "campaign",
            "--output-dir",
            str(tmp_path),
        ],
    )

    with pytest.raises(SystemExit) as raised:
        producer.main()

    error_payload = parse_json_value(artifact.with_suffix(".error.json").read_text())
    assert is_json_object(error_payload)
    error = error_payload.get("error")
    assert is_json_object(error)
    parsed_error = parse_result_artifact(
        {
            "artifact_kind": error_payload["artifact_kind"],
            "hpo_schema_version": error_payload["hpo_schema_version"],
            "validation_status": error_payload["validation_status"],
            "claim_grade": error_payload["claim_grade"],
        },
        expected_kind=ArtifactKind.HPO_ERROR,
    )
    assert raised.value.code == 1
    assert artifact.read_bytes() == original
    assert error_payload["artifact_kind"] == "hpo_error"
    assert error_payload["claim_grade"] is False
    assert parsed_error.validation_status is ValidationStatus.INVALID
    assert parsed_error.claim_grade is False
    assert error["code"] == "conflicting_reserved_metadata"
    assert not artifact.with_name("fkmad.hpo-v2.json").exists()
    assert not (artifact.parent / "summary.json").exists()


def test_keyboard_interrupt_preserves_legacy_and_writes_typed_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    artifact.parent.mkdir(parents=True)
    original = b'{"legacy":true,"hpo":{"n_trials":1}}\n'
    _ = artifact.write_bytes(original)

    def interrupted_result(*_args: JsonValue, **_kwargs: JsonValue) -> JsonObject:
        raise KeyboardInterrupt

    monkeypatch.setattr(producer, "run_3w_hpo", interrupted_result)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py",
            "--dataset",
            "3w",
            "--models",
            "fkmad",
            "--n-trials",
            "1",
            "--device",
            "cpu",
            "--campaign-id",
            "campaign",
            "--output-dir",
            str(tmp_path),
        ],
    )

    with pytest.raises(SystemExit) as raised:
        producer.main()

    error_payload = parse_json_value(artifact.with_suffix(".error.json").read_text())
    assert raised.value.code == 130
    assert artifact.read_bytes() == original
    assert is_json_object(error_payload)
    assert error_payload["artifact_kind"] == "hpo_error"
    assert error_payload["claim_grade"] is False
    error = error_payload.get("error")
    assert is_json_object(error)
    assert error["code"] == "producer_interrupted"
    assert error["exception_type"] == "KeyboardInterrupt"
    assert not artifact.with_name("fkmad.hpo-v2.json").exists()
    assert not (artifact.parent / "summary.json").exists()
