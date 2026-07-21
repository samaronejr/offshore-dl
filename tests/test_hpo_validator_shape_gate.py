from __future__ import annotations

import json

import scripts.validate_hpo_3w_results as validator
from tests.fkmad_canonical_fixtures import canonical_cv


A2_PROFILE = "a2_dual_branch_raw_plus_preprocessed"


def test_hpo_validator_rejects_best_kwargs_shape_mismatch_when_required(
    tmp_path,
) -> None:
    output_dir = tmp_path / "results" / "hpo"
    result = validator.result_path(
        output_dir,
        "campaign",
        "fkmad",
        preprocessing_profile=A2_PROFILE,
    )
    result.parent.mkdir(parents=True)
    result.write_text(
        json.dumps(
            {
                "hpo": {
                    "best_params": {
                        "branch_mode": "raw_plus_preprocessed",
                        "input_norm_mode": "instance",
                    },
                    "best_value": 0.711,
                    "n_trials": 2,
                },
                "best_kwargs": {
                    "branch_mode": "raw_plus_preprocessed",
                    "n_vars": 27,
                },
                "model_shape_metadata": {
                    "branch_mode": "raw_plus_preprocessed",
                    "n_vars": 54,
                    "raw_n_vars": 27,
                    "profile_n_vars": 27,
                },
                "test_metrics": {"f1_macro": 0.738, "accuracy": 0.822},
                "cv_aggregate": canonical_cv({"f1_macro": [0.726] * 5}),
                "split_metadata": {"n_train": 167458, "n_test": 41515, "n_cv_folds": 5},
            }
        )
    )

    summary, all_valid = validator.build_summary(
        output_dir=output_dir,
        campaign_id="campaign",
        models=["fkmad"],
        allow_incomplete=False,
        preprocessing_profile=A2_PROFILE,
        require_best_kwargs_model_shape=True,
    )

    assert all_valid is False
    assert summary["fkmad"]["status"] == "invalid"
    assert summary["fkmad"]["reasons"] == [
        "mismatch_best_kwargs.n_vars_model_shape_metadata.n_vars",
        "mismatch_best_kwargs.raw_n_vars_model_shape_metadata.raw_n_vars",
        "mismatch_best_kwargs.profile_n_vars_model_shape_metadata.profile_n_vars",
    ]


def test_hpo_validator_accepts_best_kwargs_shape_match_when_required(tmp_path) -> None:
    output_dir = tmp_path / "results" / "hpo"
    result = validator.result_path(
        output_dir,
        "campaign",
        "fkmad",
        preprocessing_profile=A2_PROFILE,
    )
    result.parent.mkdir(parents=True)
    result.write_text(
        json.dumps(
            {
                "hpo": {
                    "best_params": {
                        "branch_mode": "raw_plus_preprocessed",
                        "input_norm_mode": "instance",
                    },
                    "best_value": 0.711,
                    "n_trials": 2,
                },
                "best_kwargs": {
                    "branch_mode": "raw_plus_preprocessed",
                    "n_vars": 54,
                    "raw_n_vars": 27,
                    "profile_n_vars": 27,
                },
                "model_shape_metadata": {
                    "branch_mode": "raw_plus_preprocessed",
                    "n_vars": 54,
                    "raw_n_vars": 27,
                    "profile_n_vars": 27,
                },
                "test_metrics": {"f1_macro": 0.738, "accuracy": 0.822},
                "cv_aggregate": canonical_cv({"f1_macro": [0.726] * 5}),
                "split_metadata": {"n_train": 167458, "n_test": 41515, "n_cv_folds": 5},
            }
        )
    )

    summary, all_valid = validator.build_summary(
        output_dir=output_dir,
        campaign_id="campaign",
        models=["fkmad"],
        allow_incomplete=False,
        preprocessing_profile=A2_PROFILE,
        require_best_kwargs_model_shape=True,
    )

    assert all_valid is True
    assert summary["fkmad"]["status"] == "ok"
