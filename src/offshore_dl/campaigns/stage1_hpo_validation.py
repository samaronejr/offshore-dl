"""Exact scientific validation for one referenced Stage-1 HPO artifact."""

from __future__ import annotations

import hashlib

from offshore_dl.campaigns.stage1_hpo_types import (
    ArtifactAuthority,
    fail,
    parse_object,
)
from offshore_dl.evaluation.prediction_artifact_io import parse_strict_object
from offshore_dl.evaluation.three_w_identity import canonical_json_bytes
from offshore_dl.training.hpo_result_schema import (
    ClaimGradeHpoResult,
    IncompleteHpoResult,
    assess_hpo_model_result,
)


def validate_claim(
    content: bytes,
    authority: ArtifactAuthority,
) -> ClaimGradeHpoResult:
    payload = parse_strict_object(content, str(authority.artifact.path))
    assessment = assess_hpo_model_result(payload, dataset="3w")
    if isinstance(assessment, IncompleteHpoResult):
        issue = assessment.issues[0]
        fail(issue.code, issue.field, issue.detail)
    if payload.get("artifact_purpose") != "benchmark_evaluation":
        fail(
            "artifact_purpose",
            "artifact_purpose",
            str(payload.get("artifact_purpose")),
        )
    expected_snapshot = hashlib.sha256(
        canonical_json_bytes(
            {
                "source_commit": authority.source.commit,
                "source_tree": authority.source.tree,
            }
        )
    ).hexdigest()
    if (
        payload.get("source_commit") != authority.source.commit
        or payload.get("repository_snapshot_sha256") != expected_snapshot
    ):
        fail(
            "source_drift",
            "source",
            f"{authority.source.commit}:{authority.source.tree}",
        )
    expected_identity = {
        "model": authority.model,
        "campaign_id": authority.campaign_id,
        "attempt_id": authority.attempt_id,
        "source": {
            "commit": authority.source.commit,
            "tree": authority.source.tree,
        },
        "identities": dict(authority.identities),
        "protocol": {
            "trials": authority.protocol.trials,
            "trial_folds": authority.protocol.trial_folds,
            "final_folds": authority.protocol.final_folds,
            "seed": authority.protocol.seed,
            "final_evaluation": authority.protocol.final_evaluation,
        },
    }
    if payload.get("federation_identity") != expected_identity:
        fail("artifact_identity", "federation_identity", "authority differs")
    if "seed" in payload and payload.get("seed") != 42:
        fail("seed", "seed", str(payload.get("seed")))
    if "final_evaluation" in payload and payload.get("final_evaluation") is not True:
        fail(
            "final_evaluation", "final_evaluation", str(payload.get("final_evaluation"))
        )
    hpo = parse_object(payload.get("hpo"), "hpo")
    trials = hpo.get("trials")
    if (
        not isinstance(trials, list)
        or len(trials) != 30
        or assessment.trial_count != 30
    ):
        fail("trial_count", "hpo.trials", str(assessment.trial_count))
    numbers: list[int] = []
    for index, value in enumerate(trials):
        trial = parse_object(value, f"hpo.trials[{index}]")
        number = trial.get("number")
        if isinstance(number, bool) or not isinstance(number, int):
            fail("trial_number", f"hpo.trials[{index}]", str(number))
        numbers.append(number)
        state = trial.get("state")
        if state not in {"COMPLETE", "PRUNED", "FAIL"}:
            fail("transient_trial", f"hpo.trials[{index}].state", str(state))
        if state == "COMPLETE" and (
            trial.get("planned_fold_count"),
            trial.get("observed_fold_count"),
        ) != (5, 5):
            fail("trial_folds", f"hpo.trials[{index}]", "expected 5/5")
    if sorted(numbers) != list(range(30)):
        fail("foreign_trial", "hpo.trials.number", str(sorted(numbers)))
    split = parse_object(payload.get("split_metadata"), "split_metadata")
    if split.get("n_cv_folds") != 5:
        fail("final_folds", "split_metadata.n_cv_folds", str(split.get("n_cv_folds")))
    return assessment
