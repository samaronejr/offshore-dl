from __future__ import annotations

import json
from pathlib import Path

import scripts.validate_hpo_3w_results as validator
from offshore_dl.evaluation.aggregation import FoldResult
from offshore_dl.evaluation.scalar_metric import JsonObject, is_json_object
from offshore_dl.training.trial_metric_provenance import build_cv_metric_provenance
from tests.fkmad_canonical_fixtures import canonical_cv


A2_PROFILE = "a2_dual_branch_raw_plus_preprocessed"


def _claim_grade(payload: JsonObject) -> JsonObject:
    hpo_value = payload["hpo"]
    assert is_json_object(hpo_value)
    hpo = hpo_value
    best_value = hpo["best_value"]
    assert isinstance(best_value, (int, float)) and not isinstance(
        best_value,
        bool,
    )
    metric_value = float(best_value)
    trial_folds: list[FoldResult] = [
        {"metrics": {"f1_macro": metric_value}} for _ in range(5)
    ]
    hpo["best_trial"] = 0
    hpo["n_trials"] = 1
    hpo["trials"] = [
        {
            "number": 0,
            "state": "COMPLETE",
            "value": metric_value,
            "params": hpo["best_params"],
            "cv_aggregate": canonical_cv(
                {"f1_macro": [metric_value] * 5}
            ),
            "cv_metric_names": ["f1_macro"],
            "cv_metric_provenance": build_cv_metric_provenance(
                trial_folds,
                "f1_macro",
            ),
            "planned_fold_count": 5,
            "observed_fold_count": 5,
            "aggregate_stage": "complete",
        }
    ]
    payload.update(
        {
            "artifact_kind": "hpo_model_result",
            "hpo_schema_version": 2,
            "trial_metric_schema_version": 1,
            "validation_status": "complete",
            "claim_grade": True,
            "selection_metric": "f1_macro",
        }
    )
    return payload


def test_hpo_validator_rejects_best_kwargs_shape_mismatch_when_required(
    tmp_path: Path,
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
            _claim_grade({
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
            })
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


def test_hpo_validator_accepts_best_kwargs_shape_match_when_required(
    tmp_path: Path,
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
            _claim_grade({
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
            })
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
