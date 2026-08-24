from __future__ import annotations

import copy

import pytest

import scripts.aggregate_forecasting_results as forecasting
import scripts.validate_hpo_3w_results as hpo_validator
from offshore_dl.analysis import fkmad_confirmatory_gate as fkmad_gate
from offshore_dl.evaluation import three_w_hpo_publication as publication
from offshore_dl.evaluation.artifact_purpose_guard import (
    ArtifactPurposeError,
    reject_non_claim_artifact,
)


def hpo_payload() -> dict[str, object]:
    return {
        "artifact_kind": "hpo_model_result",
        "hpo_schema_version": 2,
        "trial_metric_schema_version": 1,
        "validation_status": "complete",
        "claim_grade": True,
        "hpo": {
            "trials": [{"number": 0}],
            "best_params": {"lr": 0.001},
            "best_value": 0.9,
            "best_trial": 0,
            "n_trials": 1,
        },
        "selection_metric": "f1_macro",
        "test_metrics": {"f1_macro": 0.9},
        "cv_aggregate": {"f1_macro_mean": 0.8},
        "split_metadata": {"n_train": 8, "n_test": 2, "n_cv_folds": 2},
    }


def forecasting_payload() -> dict[str, object]:
    return {
        "well_mode": "multi_well",
        "selected_wells": ["well-a"],
        "selection_fingerprint": "a" * 64,
        "data_fingerprint": "b" * 64,
        "preprocessing_fingerprint": "c" * 64,
        "split_contract": {},
        "split_fingerprint": "d" * 64,
        "dataset": "ganymede",
        "horizon": 7,
        "status": "ok",
        "test_metrics": {"mae": 1.0},
        "n_train": 3,
        "n_test": 1,
        "test_indices": [0],
        "test_predictions": [[0.0] * 7],
        "test_targets": [[1.0] * 7],
        "n_cv_folds": 1,
        "cv_fold_results": [{"fold_idx": 0, "metrics": {"mae": 1.0}}],
    }


def fkmad_payload() -> dict[str, object]:
    return {
        "hpo": {"best_params": {"input_norm_mode": "gated"}},
        "fixed_param_evaluation": {"seed": 42},
        "test_metrics": {"f1_macro": 0.9},
        "cv_aggregate": {"f1_macro_mean": 0.8},
        "split_metadata": {"n_train": 8, "n_test": 2, "n_cv_folds": 5},
        "baseline_kwargs": {},
        "best_kwargs": {},
    }


@pytest.mark.parametrize(
    ("consumer", "payload", "path"),
    (
        ("hpo_summary", hpo_payload(), "results/hpo/3w/campaign/model.json"),
        ("three_w_publication", hpo_payload(), "results/hpo/3w/campaign/model.json"),
        ("forecasting_aggregation", forecasting_payload(), "results/post_fix/lstm/result.json"),
        ("fkmad_confirmatory", fkmad_payload(), "results/hpo/3w/campaign/seed_42/fkmad.json"),
    ),
)
def test_genuine_legacy_acceptance(
    consumer: str, payload: dict[str, object], path: str
) -> None:
    reject_non_claim_artifact(
        payload,
        consumer,
        {"source_path": path, "campaign_id": "legacy-campaign"},
        legacy_pre_smoke=True,
    )


@pytest.mark.parametrize(
    "provenance",
    (
        {"source_path": "results/hpo/3w/ordinary/model.json", "campaign_id": "rrv1-smoke_3w-x"},
        {"source_path": "reports/rrv1/task-f-smoke/bundle/result.json", "campaign_id": "ordinary"},
        {"source_path": "results/hpo/3w/ordinary/model.smoke.json", "campaign_id": "ordinary"},
    ),
)
def test_fully_stripped_smoke_rejected_by_provenance(
    provenance: dict[str, str]
) -> None:
    with pytest.raises(ArtifactPurposeError):
        reject_non_claim_artifact(
            hpo_payload(), "hpo_summary", provenance, legacy_pre_smoke=True
        )


def test_rename_bypass_rejected_under_approved_root() -> None:
    stripped = {
        "cell_id": "cell-1",
        "model": "lstm",
        "dataset": "3w",
    }
    with pytest.raises(ArtifactPurposeError):
        reject_non_claim_artifact(
            stripped,
            "hpo_summary",
            {
                "source_path": "results/hpo/3w/ordinary/model.json",
                "campaign_id": "ordinary",
            },
            legacy_pre_smoke=True,
        )


@pytest.mark.parametrize(
    "mutation",
    (
        {"artifact_purpose": "functional_smoke_test_only"},
        {"slice_fingerprint": "sha256:" + "a" * 64},
        {"rows_consumed": 2},
        {"claim_grade": False},
    ),
)
def test_smoke_tagged_payloads_rejected(mutation: dict[str, object]) -> None:
    payload = hpo_payload()
    payload.update(mutation)
    with pytest.raises(ArtifactPurposeError):
        reject_non_claim_artifact(
            payload,
            "hpo_summary",
            {"source_path": "results/hpo/3w/c/model.json", "campaign_id": "c"},
            legacy_pre_smoke=True,
        )


def test_unknown_key_and_missing_required_rejected() -> None:
    unknown = hpo_payload()
    unknown["future_key"] = True
    missing = hpo_payload()
    del missing["test_metrics"]
    for payload in (unknown, missing):
        with pytest.raises(ArtifactPurposeError):
            reject_non_claim_artifact(
                payload,
                "hpo_summary",
                {"source_path": "results/hpo/3w/c/model.json", "campaign_id": "c"},
                legacy_pre_smoke=True,
            )


def test_approved_path_smoke_shape_and_unknown_consumer_rejected() -> None:
    smoke = hpo_payload()
    smoke["optimizer_steps"] = 2
    with pytest.raises(ArtifactPurposeError):
        reject_non_claim_artifact(
            smoke,
            "hpo_summary",
            {"source_path": "results/hpo/3w/c/model.json", "campaign_id": "c"},
            legacy_pre_smoke=True,
        )
    with pytest.raises(ArtifactPurposeError, match="unknown artifact consumer"):
        reject_non_claim_artifact(
            hpo_payload(),
            "unknown",
            {"source_path": "results/hpo/3w/c/model.json", "campaign_id": "c"},
            legacy_pre_smoke=True,
        )


def test_absent_purpose_needs_opt_in_and_approved_path() -> None:
    for legacy, path in (
        (False, "results/hpo/3w/c/model.json"),
        (True, "scratch/model.json"),
    ):
        with pytest.raises(ArtifactPurposeError):
            reject_non_claim_artifact(
                hpo_payload(),
                "hpo_summary",
                {"source_path": path, "campaign_id": "c"},
                legacy_pre_smoke=legacy,
            )


def test_all_four_boundaries_reference_the_guard() -> None:
    assert hpo_validator.reject_non_claim_artifact is reject_non_claim_artifact
    assert forecasting.reject_non_claim_artifact is reject_non_claim_artifact
    assert fkmad_gate.reject_non_claim_artifact is reject_non_claim_artifact
    assert publication.reject_non_claim_artifact is reject_non_claim_artifact


def test_non_smoke_exact_purpose_is_accepted() -> None:
    payload = copy.deepcopy(hpo_payload())
    payload["artifact_purpose"] = "benchmark_evaluation"
    reject_non_claim_artifact(
        payload,
        "hpo_summary",
        {"source_path": "outside/results.json", "campaign_id": None},
    )
