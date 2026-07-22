from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from scripts import run_optuna_hpo
from scripts import validate_hpo_3w_results as validator

from offshore_dl.evaluation.scalar_metric import JsonObject, is_json_object
from offshore_dl.training.hpo_artifact_writer import (
    atomic_write_json,
    claim_grade_output_path,
    should_skip_existing,
)
from offshore_dl.training.hpo_result_schema import (
    HPO_SCHEMA_VERSION,
    ResultContractError,
)
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from offshore_dl.training.hpo_summary_publication import complete_summary_row
from tests.fkmad_canonical_fixtures import (
    hpo_section,
    single_trial_summary_integrity_result,
)

ROOT = Path(__file__).resolve().parents[1]


def _versioned_path(base: Path, sequence: int) -> Path:
    suffix = "" if sequence == 1 else f"-{sequence}"
    return base.with_name(
        f"{base.stem}.hpo-v{HPO_SCHEMA_VERSION}{suffix}{base.suffix}"
    )


def _claim(depth: int, *, complete: bool = True) -> JsonObject:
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
    if not complete:
        payload["validation_status"] = "incomplete"
        payload["claim_grade"] = False
    return payload


def _history(root: Path, *, latest_complete: bool = False) -> tuple[Path, Path, Path]:
    base = root / "3w" / "campaign" / "fkmad.json"
    first = _versioned_path(base, 1)
    latest = _versioned_path(base, 2)
    atomic_write_json(base, _claim(0))
    atomic_write_json(first, _claim(1))
    atomic_write_json(latest, _claim(2, complete=latest_complete))
    return base, first, latest


def _summary_only_command(output_dir: Path) -> list[str]:
    return [
        sys.executable,
        "scripts/run_optuna_hpo.py",
        "--dataset",
        "3w",
        "--campaign-id",
        "campaign",
        "--models",
        "fkmad",
        "--output-dir",
        str(output_dir),
        "--summary-only",
    ]


def _validator_command(output_dir: Path) -> list[str]:
    return [
        sys.executable,
        "scripts/validate_hpo_3w_results.py",
        "--campaign-id",
        "campaign",
        "--output-dir",
        str(output_dir),
        "--models",
        "fkmad",
        "--write-summary",
    ]


def test_latest_incomplete_controls_merged_summary(tmp_path: Path) -> None:
    # Given: older complete artifacts followed by a contiguous incomplete version.
    _, _, latest = _history(tmp_path)

    # When: the producer merges existing model evidence.
    summary, sources = run_optuna_hpo.merge_summary(
        output_dir=tmp_path,
        dataset="3w",
        campaign_id="campaign",
        models=["fkmad"],
        horizon="h7",
    )

    # Then: the latest source remains authoritative and diagnostic-only.
    row = summary.get("fkmad")
    assert is_json_object(row)
    assert sources == {"fkmad": latest}
    assert (row["status"], row["validation_status"], row["claim_grade"]) == (
        "incomplete",
        "incomplete",
        False,
    )
    assert row["path"] == str(latest)


def test_latest_incomplete_is_never_skipped(tmp_path: Path) -> None:
    # Given: a claim-grade base with a newer incomplete contiguous version.
    base, _, _ = _history(tmp_path)

    # When: skip-existing inspects the canonical model path.
    skipped = should_skip_existing(base, "3w", skip_existing=True)

    # Then: stale complete evidence cannot suppress a rerun.
    assert skipped is False


def test_resolver_rejects_older_complete_when_latest_is_incomplete(
    tmp_path: Path,
) -> None:
    # Given: an older complete source and a newer incomplete source.
    _, older, latest = _history(tmp_path)
    artifact = SummaryArtifact(
        "fkmad",
        "3w",
        older.with_name("summary.json"),
        older,
    )

    # When: a compact row is requested for the stale complete source.
    with pytest.raises(ResultContractError) as raised:
        _ = complete_summary_row(artifact)

    # Then: latest-sequence authority rejects the stale source.
    assert raised.value.code == "stale_source"
    assert raised.value.detail == str(latest)


@pytest.mark.parametrize(
    "command_builder",
    [_summary_only_command, _validator_command],
    ids=["producer-summary-only", "active-validator"],
)
def test_latest_incomplete_refuses_canonical_summary_publication(
    tmp_path: Path,
    command_builder: Callable[[Path], list[str]],
) -> None:
    # Given: the latest contiguous source is explicitly nonclaim.
    base, _, latest = _history(tmp_path)
    summary_path = base.with_name("summary.json")

    # When: a real summary-writing CLI inspects the campaign.
    completed = subprocess.run(
        command_builder(tmp_path),
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    # Then: it fails closed and publishes no canonical summary.
    assert completed.returncode != 0
    assert not summary_path.exists()
    assert latest.exists()


def test_contiguous_latest_complete_is_selected(tmp_path: Path) -> None:
    # Given: three contiguous claim-grade artifacts.
    base, _, latest = _history(tmp_path, latest_complete=True)

    # When: producer and active validator discover current evidence.
    summary, sources = run_optuna_hpo.merge_summary(
        output_dir=tmp_path,
        dataset="3w",
        campaign_id="campaign",
        models=["fkmad"],
        horizon="h7",
    )
    active = validator.current_result_path(tmp_path, "campaign", "fkmad")

    # Then: the highest contiguous source is selected consistently.
    assert sources == {"fkmad": latest}
    assert active == latest
    row = summary.get("fkmad")
    assert is_json_object(row)
    assert row["best_params"] == {"depth": 2}
    assert should_skip_existing(base, "3w", skip_existing=True) is True


def test_recovery_append_preserves_all_historical_bytes(tmp_path: Path) -> None:
    # Given: immutable history ending in an incomplete artifact.
    base, first, latest = _history(tmp_path)
    historical = {path: path.read_bytes() for path in (base, first, latest)}

    # When: recovery appends the next claim-grade artifact.
    recovery = claim_grade_output_path(base)
    atomic_write_json(recovery, _claim(3))

    # Then: recovery is v3 and every Todo 9 historical byte is unchanged.
    assert recovery == _versioned_path(base, 3)
    assert {path: path.read_bytes() for path in historical} == historical


_UNSAFE_COMPONENTS = (
    "/absolute",
    ".",
    "..",
    "../escaped",
    r"..\escaped",
)


@pytest.mark.parametrize("value", _UNSAFE_COMPONENTS)
@pytest.mark.parametrize(
    "field",
    ["campaign_id", "preprocessing_profile", "evaluation_track", "model", "horizon"],
)
def test_producer_rejects_unsafe_path_components(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    # Given: one adversarial component among otherwise valid producer names.
    components = {
        "campaign_id": "campaign-1",
        "preprocessing_profile": "robust_clip_scale",
        "evaluation_track": "productive_filtered",
        "model": "patchtst",
        "horizon": "h7",
    }
    components[field] = value

    # When: the producer computes the model artifact path.
    with pytest.raises(ResultContractError) as raised:
        _ = run_optuna_hpo.merge_summary(
            output_dir=tmp_path,
            dataset="ganymede",
            campaign_id=components["campaign_id"],
            models=[components["model"]],
            horizon=components["horizon"],
            preprocessing_profile=components["preprocessing_profile"],
            evaluation_track=components["evaluation_track"],
        )

    # Then: rejection occurs before any filesystem mutation.
    assert raised.value.code == "invalid_path_component"
    assert raised.value.field == field
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", _UNSAFE_COMPONENTS)
@pytest.mark.parametrize("field", ["campaign_id", "preprocessing_profile", "model"])
def test_active_validator_rejects_unsafe_path_components(
    tmp_path: Path,
    field: str,
    value: str,
) -> None:
    # Given: one adversarial component among otherwise valid validator names.
    components = {
        "campaign_id": "campaign-1",
        "preprocessing_profile": "robust_clip_scale",
        "model": "fkmad",
    }
    components[field] = value

    # When: the active validator computes its source path.
    with pytest.raises(ResultContractError) as raised:
        _ = validator.result_path(
            tmp_path,
            components["campaign_id"],
            components["model"],
            components["preprocessing_profile"],
        )

    # Then: rejection occurs before any filesystem mutation.
    assert raised.value.code == "invalid_path_component"
    assert raised.value.field == field
    assert list(tmp_path.iterdir()) == []


def test_valid_path_components_preserve_existing_layout(tmp_path: Path) -> None:
    # Given: names already used by current campaigns.
    output_dir = tmp_path / "results"

    # When: producer and validator construct their artifact paths.
    _, sources = run_optuna_hpo.merge_summary(
        output_dir=output_dir,
        dataset="ganymede",
        campaign_id="campaign-1",
        models=["patchtst"],
        horizon="h7",
        preprocessing_profile="robust_clip_scale",
        evaluation_track="productive_filtered",
    )
    producer = sources["patchtst"]
    active = validator.result_path(
        output_dir,
        "campaign-1",
        "fkmad",
        "robust_clip_scale",
    )

    # Then: the established layouts are unchanged.
    assert producer == (
        output_dir
        / "ganymede"
        / "campaign-1"
        / "robust_clip_scale"
        / "productive_filtered"
        / "patchtst_h7.json"
    )
    assert active == (
        output_dir / "3w" / "campaign-1" / "robust_clip_scale" / "fkmad.json"
    )
