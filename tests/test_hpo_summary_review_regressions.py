from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import scripts.validate_hpo_3w_results as validator
import offshore_dl.training.hpo_summary_integrity as summary_integrity

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, is_json_object
from offshore_dl.training.hpo_artifact_writer import (
    atomic_write_json,
    claim_grade_output_path,
    existing_claim_grade_path,
)
from offshore_dl.training.hpo_claim_parser import (
    HpoClaimContractError,
    parse_hpo_claim_fields,
)
from offshore_dl.training.hpo_result_schema import (
    HPO_SCHEMA_VERSION,
    ClaimGradeHpoResult,
    ResultContractError,
    assess_hpo_model_result,
)
from offshore_dl.training.hpo_summary_integrity import (
    SummaryArtifact,
    build_trial_metrics_reference,
)
from offshore_dl.training.hpo_summary_publication import complete_summary_row
from tests.fkmad_canonical_fixtures import (
    hpo_section,
    single_trial_summary_integrity_result,
)

ROOT = Path(__file__).resolve().parents[1]


def _claim_with_depth(depth: int | bool) -> JsonObject:
    payload = single_trial_summary_integrity_result()
    hpo = hpo_section(payload)
    hpo["best_params"] = {"depth": depth}
    trials = hpo.get("trials")
    if not isinstance(trials, list) or len(trials) != 1:
        raise AssertionError("canonical fixture has no single trial")
    trial = trials[0]
    if not is_json_object(trial):
        raise AssertionError("canonical fixture trial is malformed")
    trial["params"] = {"depth": depth}
    return payload


def _aliased_claim(
    boolean: bool,
    numeric: int,
    *,
    explicit_best_trial: bool,
) -> JsonObject:
    payload = _claim_with_depth(numeric)
    hpo = hpo_section(payload)
    hpo["best_params"] = {"depth": boolean}
    if not explicit_best_trial:
        _ = hpo.pop("best_trial")
    return payload


def _forged_claim(payload: JsonObject, boolean: bool) -> ClaimGradeHpoResult:
    valid = assess_hpo_model_result(_claim_with_depth(7), dataset="3w")
    if not isinstance(valid, ClaimGradeHpoResult):
        raise AssertionError("canonical fixture is not claim-grade")
    return ClaimGradeHpoResult(
        payload=payload,
        primary_metric=valid.primary_metric,
        complete_trial_count=valid.complete_trial_count,
        cv_aggregate=valid.cv_aggregate,
        best_params={"depth": boolean},
        best_value=valid.best_value,
        trial_count=valid.trial_count,
    )


def _versioned_path(base: Path, sequence: int) -> Path:
    suffix = "" if sequence == 1 else f"-{sequence}"
    return base.with_name(
        f"{base.stem}.hpo-v{HPO_SCHEMA_VERSION}{suffix}{base.suffix}"
    )


def _write_claim(path: Path, depth: int) -> None:
    atomic_write_json(path, _claim_with_depth(depth))


@pytest.mark.parametrize(
    ("boolean", "numeric"),
    [(True, 1), (False, 0)],
    ids=["true-versus-one", "false-versus-zero"],
)
def test_claim_parser_rejects_boolean_numeric_best_params(
    boolean: bool,
    numeric: int,
) -> None:
    payload = _aliased_claim(boolean, numeric, explicit_best_trial=True)

    with pytest.raises(HpoClaimContractError) as raised:
        _ = parse_hpo_claim_fields(payload, "3w")

    assert raised.value.code == "unproven_best_trial"


@pytest.mark.parametrize(
    ("boolean", "numeric"),
    [(True, 1), (False, 0)],
    ids=["true-versus-one", "false-versus-zero"],
)
@pytest.mark.parametrize(
    "explicit_best_trial",
    [True, False],
    ids=["explicit-best-trial", "no-best-trial-fallback"],
)
def test_resolver_rejects_boolean_numeric_best_params(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boolean: bool,
    numeric: int,
    explicit_best_trial: bool,
) -> None:
    payload = _aliased_claim(
        boolean,
        numeric,
        explicit_best_trial=explicit_best_trial,
    )
    forged = _forged_claim(payload, boolean)
    source = tmp_path / "campaign" / "fkmad.json"
    atomic_write_json(source, payload)

    def forged_assessment(
        value: JsonValue,
        *,
        dataset: str,
    ) -> ClaimGradeHpoResult:
        assert is_json_object(value)
        assert dataset == "3w"
        return forged

    monkeypatch.setattr(
        summary_integrity,
        "assess_hpo_model_result",
        forged_assessment,
    )
    artifact = SummaryArtifact("fkmad", "3w", source.with_name("summary.json"), source)

    with pytest.raises(ResultContractError) as raised:
        _ = build_trial_metrics_reference(artifact)

    expected = "inconsistent_best_trial" if explicit_best_trial else "ambiguous_best_trial"
    assert raised.value.code == expected


def test_identity_rejects_same_campaign_cross_model_leaf_symlink(
    tmp_path: Path,
) -> None:
    campaign = tmp_path / "campaign"
    target = campaign / "random_forest.json"
    _write_claim(target, 9)
    source = campaign / "fkmad.json"
    source.symlink_to(target.name)
    artifact = SummaryArtifact("fkmad", "3w", campaign / "summary.json", source)

    with pytest.raises(ResultContractError) as raised:
        _ = complete_summary_row(artifact)

    assert raised.value.code == "noncanonical_model_target"


def test_identity_allows_symlinked_campaign_root(tmp_path: Path) -> None:
    real_campaign = tmp_path / "real" / "campaign"
    _write_claim(real_campaign / "fkmad.json", 9)
    linked_campaign = tmp_path / "linked-campaign"
    linked_campaign.symlink_to(real_campaign, target_is_directory=True)
    source = linked_campaign / "fkmad.json"

    row = complete_summary_row(
        SummaryArtifact("fkmad", "3w", linked_campaign / "summary.json", source)
    )

    assert row["path"] == str(source)
    assert row["best_params"] == {"depth": 9}


def test_resolver_rejects_gapped_claim_history(tmp_path: Path) -> None:
    base = tmp_path / "campaign" / "fkmad.json"
    _write_claim(base, 0)
    _write_claim(_versioned_path(base, 2), 2)
    artifact = SummaryArtifact("fkmad", "3w", base.with_name("summary.json"), base)

    with pytest.raises(ResultContractError) as raised:
        _ = complete_summary_row(artifact)

    assert raised.value.code == "claim_history_gap"


def test_active_validator_refuses_to_publish_gapped_claim_history(
    tmp_path: Path,
) -> None:
    base = tmp_path / "3w" / "campaign" / "fkmad.json"
    _write_claim(base, 0)
    _write_claim(_versioned_path(base, 2), 2)
    summary = base.with_name("summary.json")

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/validate_hpo_3w_results.py",
            "--campaign-id",
            "campaign",
            "--output-dir",
            str(tmp_path),
            "--models",
            "fkmad",
            "--write-summary",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode != 0
    assert "claim_history_gap" in completed.stderr
    assert not summary.exists()


def test_claim_writer_rejects_gapped_history_before_refilling_gap(
    tmp_path: Path,
) -> None:
    base = tmp_path / "campaign" / "fkmad.json"
    _write_claim(base, 0)
    _write_claim(_versioned_path(base, 2), 2)

    with pytest.raises(ResultContractError) as raised:
        _ = claim_grade_output_path(base)

    assert raised.value.code == "claim_history_gap"


def test_contiguous_claim_history_selects_highest_numeric_version(
    tmp_path: Path,
) -> None:
    base = tmp_path / "3w" / "campaign" / "fkmad.json"
    _write_claim(base, 0)
    for sequence in range(1, 11):
        _write_claim(_versioned_path(base, sequence), sequence)
    highest = _versioned_path(base, 10)

    discovered = existing_claim_grade_path(base, "3w")
    active = validator.current_result_path(tmp_path, "campaign", "fkmad")
    row = complete_summary_row(
        SummaryArtifact("fkmad", "3w", base.with_name("summary.json"), highest)
    )

    assert discovered == highest
    assert active == highest
    assert row["best_params"] == {"depth": 10}


def test_claim_grade_selector_never_falls_back_from_latest_incomplete(
    tmp_path: Path,
) -> None:
    base = tmp_path / "3w" / "campaign" / "fkmad.json"
    _write_claim(base, 0)
    _write_claim(_versioned_path(base, 1), 1)
    latest = _claim_with_depth(2)
    latest["validation_status"] = "incomplete"
    latest["claim_grade"] = False
    atomic_write_json(_versioned_path(base, 2), latest)

    assert existing_claim_grade_path(base, "3w") is None


def test_claim_history_rejects_noncanonical_ambiguous_version(
    tmp_path: Path,
) -> None:
    base = tmp_path / "campaign" / "fkmad.json"
    _write_claim(base, 0)
    _write_claim(_versioned_path(base, 1), 1)
    ambiguous = base.with_name(
        f"{base.stem}.hpo-v{HPO_SCHEMA_VERSION}-02{base.suffix}"
    )
    _write_claim(ambiguous, 2)

    with pytest.raises(ResultContractError) as raised:
        _ = existing_claim_grade_path(base, "3w")

    assert raised.value.code == "ambiguous_claim_history"
