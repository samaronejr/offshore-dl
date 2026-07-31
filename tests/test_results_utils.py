"""Tests for result-root resolution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import scripts.run_optuna_hpo as producer
import torch

from offshore_dl.evaluation.scalar_metric import JsonObject, is_json_object
from offshore_dl.training.hpo_artifact_writer import atomic_write_json
from offshore_dl.utils.results import resolve_results_dir
from offshore_dl.utils.serialization import make_serializable
from tests.fkmad_canonical_fixtures import (
    canonical_hpo_result,
    merged_summary_row,
    summary_integrity_result,
    trial_metrics_reference,
    write_summary_integrity_result,
)


def test_make_serializable_preserves_recursive_type_boundary_behavior() -> None:
    payload = {
        "study": "filtered",
        "nested": (np.int64(7), {"enabled": True}),
    }

    serializable = make_serializable(payload)

    assert serializable == {"nested": [7, {"enabled": True}]}


def test_make_serializable_preserves_json_native_object_array_elements() -> None:
    payload = np.array(["well-a", 3, np.nan, None], dtype=object)

    serializable = make_serializable(payload)

    assert serializable == ["well-a", 3, None, None]


def test_serialization_contract_maps_nonfinite_values_to_json_null() -> None:
    payload = {
        "nan": np.float64(np.nan),
        "inf": float("inf"),
        "array": np.array([1.0, np.inf]),
    }

    serializable = make_serializable(payload)
    encoded = json.dumps(serializable, allow_nan=False)

    assert json.loads(encoded) == {"nan": None, "inf": None, "array": [1.0, None]}


def test_make_serializable_supports_concrete_recursive_inputs() -> None:
    payload = {
        "native": ("well-a", 3, 1.5, True, None),
        "numpy": (np.int64(7), np.float64(2.5), np.bool_(True)),
        "array": np.array([[1, 2], [3, 4]], dtype=np.int64),
        "tensor": torch.tensor([[5.0, 6.0]]),
        "mapping": {"nested": [np.float32(7.5)]},
    }

    serializable = make_serializable(payload)

    assert serializable == {
        "native": ["well-a", 3, 1.5, True, None],
        "numpy": [7, 2.5, True],
        "array": [[1, 2], [3, 4]],
        "tensor": [[5.0, 6.0]],
        "mapping": {"nested": [7.5]},
    }


def test_make_serializable_rejects_unsupported_nested_array_value() -> None:
    payload = np.array([Path("unsupported")], dtype=object)

    with pytest.raises(TypeError, match="unsupported serializable value: PosixPath"):
        _ = make_serializable(payload)


def test_write_results_default_to_post_fix(monkeypatch) -> None:
    monkeypatch.delenv("OFFSHORE_DL_RESULTS_DIR", raising=False)

    assert resolve_results_dir(for_write=True) == Path("results/post_fix")


def test_results_env_overrides_default(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("OFFSHORE_DL_RESULTS_DIR", str(tmp_path))

    assert resolve_results_dir(for_write=True) == tmp_path


def test_explicit_results_dir_has_priority(monkeypatch, tmp_path) -> None:
    explicit = tmp_path / "explicit"
    monkeypatch.setenv("OFFSHORE_DL_RESULTS_DIR", str(tmp_path / "env"))

    assert resolve_results_dir(explicit, for_write=True) == explicit


def test_read_results_prefers_nonempty_post_fix_then_pre_fix(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.delenv("OFFSHORE_DL_RESULTS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results" / "post_fix").mkdir(parents=True)
    pre = tmp_path / "results" / "pre_fix"
    (pre / "lstm").mkdir(parents=True)
    (pre / "lstm" / "ganymede.json").write_text("{}")

    assert resolve_results_dir(for_write=False) == Path("results/pre_fix")

    post = tmp_path / "results" / "post_fix"
    (post / "lstm").mkdir(parents=True)
    (post / "lstm" / "ganymede.json").write_text("{}")

    assert resolve_results_dir(for_write=False) == Path("results/post_fix")


def test_hpo_validator_default_stays_results_hpo(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("OFFSHORE_DL_RESULTS_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "results" / "pre_fix" / "lstm").mkdir(parents=True)
    (tmp_path / "results" / "pre_fix" / "lstm" / "3w.json").write_text("{}")

    import importlib
    import scripts.validate_hpo_3w_results as validator

    validator = importlib.reload(validator)
    assert validator.DEFAULT_OUTPUT_DIR == Path("results/hpo")


def test_hpo_validator_result_path_accepts_preprocessing_profile() -> None:
    import scripts.validate_hpo_3w_results as validator

    path = validator.result_path(
        Path("results/hpo"),
        "campaign",
        "fkmad",
        preprocessing_profile="robust_clip_scale",
    )

    assert path == Path("results/hpo/3w/campaign/robust_clip_scale/fkmad.json")


def test_hpo_validator_build_summary_reads_profile_scoped_result(tmp_path) -> None:
    import json
    import scripts.validate_hpo_3w_results as validator

    output_dir = tmp_path / "results" / "hpo"
    result = validator.result_path(
        output_dir,
        "campaign",
        "fkmad",
        preprocessing_profile="robust_clip_scale",
    )
    result.parent.mkdir(parents=True)
    result.write_text(
        json.dumps(
            canonical_hpo_result(
                "f1_macro",
                trial_values=(0.95, 0.95),
                final_cv_values=(0.95, 0.95),
                best_params={"lr": 0.001},
                test_metrics={"f1_macro": 0.96, "accuracy": 0.97},
                n_train=10,
                n_test=4,
            )
        )
    )

    summary, all_valid = validator.build_summary(
        output_dir=output_dir,
        campaign_id="campaign",
        models=["fkmad"],
        allow_incomplete=False,
        preprocessing_profile="robust_clip_scale",
    )

    assert all_valid is True
    row = summary.get("fkmad")
    assert is_json_object(row)
    metrics = row.get("test_metrics")
    assert is_json_object(metrics)
    assert row["status"] == "ok"
    assert metrics["f1_macro"] == 0.96


def test_hpo_validator_requires_named_best_param_only_when_requested(tmp_path) -> None:
    import json
    import scripts.validate_hpo_3w_results as validator

    output_dir = tmp_path / "results" / "hpo"
    result = validator.result_path(output_dir, "campaign", "fkmad")
    result.parent.mkdir(parents=True)
    result.write_text(
        json.dumps(
            canonical_hpo_result(
                "f1_macro",
                trial_values=(0.962,) * 5,
                final_cv_values=(0.953,) * 5,
                best_params={"d_model": 256},
                test_metrics={"f1_macro": 0.962, "accuracy": 0.965},
                n_train=167458,
                n_test=41515,
            )
        )
    )

    generic_summary, generic_valid = validator.build_summary(
        output_dir=output_dir,
        campaign_id="campaign",
        models=["fkmad"],
        allow_incomplete=False,
    )
    strict_summary, strict_valid = validator.build_summary(
        output_dir=output_dir,
        campaign_id="campaign",
        models=["fkmad"],
        allow_incomplete=False,
        required_best_params=("input_norm_mode",),
    )

    assert generic_valid is True
    assert generic_summary["fkmad"]["status"] == "ok"
    assert strict_valid is False
    assert strict_summary["fkmad"]["status"] == "invalid"
    assert strict_summary["fkmad"]["reasons"] == [
        "missing_hpo.best_params.input_norm_mode"
    ]


def test_hpo_validator_rejects_empty_required_best_param(tmp_path) -> None:
    import json
    import scripts.validate_hpo_3w_results as validator

    output_dir = tmp_path / "results" / "hpo"
    result = validator.result_path(output_dir, "campaign", "fkmad")
    result.parent.mkdir(parents=True)
    result.write_text(
        json.dumps(
            canonical_hpo_result(
                "f1_macro",
                trial_values=(0.962,) * 5,
                final_cv_values=(0.953,) * 5,
                best_params={"input_norm_mode": ""},
                test_metrics={"f1_macro": 0.962, "accuracy": 0.965},
                n_train=167458,
                n_test=41515,
            )
        )
    )

    summary, all_valid = validator.build_summary(
        output_dir=output_dir,
        campaign_id="campaign",
        models=["fkmad"],
        allow_incomplete=False,
        required_best_params=("input_norm_mode",),
    )

    assert all_valid is False
    assert summary["fkmad"]["status"] == "invalid"
    assert summary["fkmad"]["reasons"] == ["missing_hpo.best_params.input_norm_mode"]


def test_hpo_summary_hashes_exact_atomically_published_source_bytes(
    tmp_path: Path,
) -> None:
    # Given: one model artifact published through the production atomic writer.
    artifact = tmp_path / "3w" / "campaign" / "fkmad.json"
    payload = canonical_hpo_result(
        "f1_macro",
        trial_values=(0.71, 0.73),
        final_cv_values=(0.72, 0.74),
        best_params={"learning_rate": 0.001},
        test_metrics={"f1_macro": 0.74, "accuracy": 0.81},
        n_train=80,
        n_test=20,
    )
    atomic_write_json(artifact, payload)
    final_bytes = artifact.read_bytes()

    # When: the real producer creates a campaign row from the final path.
    summary, _ = producer.merge_summary(
        output_dir=tmp_path,
        dataset="3w",
        campaign_id="campaign",
        models=["fkmad"],
        horizon="h7",
    )

    # Then: the reference digest is over those exact durable bytes.
    row = summary.get("fkmad")
    assert is_json_object(row)
    reference = row.get("trial_metrics")
    assert is_json_object(reference)
    assert reference["sha256"] == hashlib.sha256(final_bytes).hexdigest()


@pytest.mark.parametrize(
    "updates",
    [
        {"validation_status": "incomplete", "claim_grade": False},
        None,
        {"hpo_schema_version": 1},
        {"trial_metric_schema_version": 999},
        {"artifact_kind": "fixed_parameter_result"},
    ],
    ids=["incomplete", "legacy", "wrong_hpo_version", "wrong_trial_version", "wrong_kind"],
)
def test_noncanonical_source_cannot_become_ok_or_claim_grade(
    tmp_path: Path,
    updates: JsonObject | None,
) -> None:
    # Given: trial-bearing source bytes with a noncanonical envelope.
    payload = summary_integrity_result()
    if updates is None:
        for field in (
            "artifact_kind",
            "hpo_schema_version",
            "trial_metric_schema_version",
            "validation_status",
            "claim_grade",
        ):
            _ = payload.pop(field)
    else:
        payload.update(updates)
    _, _ = write_summary_integrity_result(tmp_path, payload)

    # When: summary-only merging inspects the source.
    row = merged_summary_row(tmp_path)

    # Then: no invalid source is upgraded or allowed to copy trial rows.
    assert row["status"] != "ok"
    assert row["validation_status"] == "incomplete"
    assert row["claim_grade"] is False
    assert "hpo" not in row
    assert "trials" not in trial_metrics_reference(row)
