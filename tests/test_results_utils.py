"""Tests for result-root resolution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from offshore_dl.utils.results import resolve_results_dir
from offshore_dl.utils.serialization import make_serializable
from tests.fkmad_canonical_fixtures import canonical_cv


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
            {
                "hpo": {
                    "best_params": {"lr": 0.001},
                    "best_value": 0.95,
                    "n_trials": 2,
                },
                "test_metrics": {"f1_macro": 0.96, "accuracy": 0.97},
                "cv_aggregate": canonical_cv({"f1_macro": [0.95] * 2}),
                "split_metadata": {"n_train": 10, "n_test": 4, "n_cv_folds": 2},
            }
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
    assert summary["fkmad"]["status"] == "ok"
    assert summary["fkmad"]["test_f1_macro"] == 0.96


def test_hpo_validator_requires_named_best_param_only_when_requested(tmp_path) -> None:
    import json
    import scripts.validate_hpo_3w_results as validator

    output_dir = tmp_path / "results" / "hpo"
    result = validator.result_path(output_dir, "campaign", "fkmad")
    result.parent.mkdir(parents=True)
    result.write_text(
        json.dumps(
            {
                "hpo": {
                    "best_params": {"d_model": 256},
                    "best_value": 0.962,
                    "n_trials": 30,
                },
                "test_metrics": {"f1_macro": 0.962, "accuracy": 0.965},
                "cv_aggregate": canonical_cv({"f1_macro": [0.953] * 5}),
                "split_metadata": {"n_train": 167458, "n_test": 41515, "n_cv_folds": 5},
            }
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
            {
                "hpo": {
                    "best_params": {"input_norm_mode": ""},
                    "best_value": 0.962,
                    "n_trials": 30,
                },
                "test_metrics": {"f1_macro": 0.962, "accuracy": 0.965},
                "cv_aggregate": canonical_cv({"f1_macro": [0.953] * 5}),
                "split_metadata": {"n_train": 167458, "n_test": 41515, "n_cv_folds": 5},
            }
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
