from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from scripts import run_optuna_hpo as producer
from scripts import validate_hpo_3w_results as validator

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, is_json_object, parse_json_value
from offshore_dl.training.hpo_artifact_writer import (
    atomic_write_json,
    claim_grade_output_path,
    current_artifact_path,
    existing_claim_grade_path,
)
from offshore_dl.training.hpo_result_schema import HPO_SCHEMA_VERSION, ResultContractError, ValidationStatus
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from offshore_dl.training.hpo_summary_publication import (
    SummaryPublication,
    complete_summary_row,
    diagnostic_summary_row,
    validated_summary_payload,
)
from tests.fkmad_canonical_fixtures import (
    canonical_hpo_result,
    single_trial_summary_integrity_result,
    summary_integrity_result,
    trial_metrics_reference,
)

ROOT = Path(__file__).resolve().parents[1]


def _forecast_claim() -> JsonObject:
    return canonical_hpo_result(
        "mae",
        trial_values=(1.1, 1.2),
        final_cv_values=(1.0, 1.1),
        best_params={"learning_rate": 0.001},
        test_metrics={"mae": 1.05, "rmse": 1.2},
        n_train=80,
        n_test=20,
    )


def _fkmad_claim(depth: int, *, complete: bool = True) -> JsonObject:
    payload = summary_integrity_result(
        {"depth": depth, "input_norm_mode": "per_fold"}
    )
    if not complete:
        payload["validation_status"] = "incomplete"
        payload["claim_grade"] = False
    return payload


def _versioned_path(base: Path, sequence: int) -> Path:
    suffix = "" if sequence == 1 else f"-{sequence}"
    return base.with_name(
        f"{base.stem}.hpo-v{HPO_SCHEMA_VERSION}{suffix}{base.suffix}"
    )


def _publish_two(root: Path, *, latest_complete: bool = True) -> tuple[Path, Path]:
    base = root / "3w" / "campaign" / "fkmad.json"
    atomic_write_json(base, _fkmad_claim(1))
    first = complete_summary_row(
        SummaryArtifact("fkmad", "3w", base.with_name("summary.json"), base)
    )
    assert first["status"] == "ok"
    latest = claim_grade_output_path(base)
    atomic_write_json(latest, _fkmad_claim(2, complete=latest_complete))
    assert current_artifact_path(base) == latest
    return base, latest


@pytest.mark.parametrize(
    ("campaign_id", "summary_name", "relative"),
    [
        ("campaign", "summary.json", "lstm_h7.json"),
        (None, "summary_ganymede.json", "ganymede/lstm_h7.json"),
    ],
)
def test_campaign_and_no_campaign_forecasting_layouts_resolve(tmp_path: Path, campaign_id: str | None, summary_name: str, relative: str) -> None:
    source_root = tmp_path / "ganymede" / campaign_id if campaign_id else tmp_path / "ganymede"
    source = source_root / "lstm_h7.json"
    atomic_write_json(source, _forecast_claim())
    summary_path = source_root / "summary.json" if campaign_id else tmp_path / summary_name

    summary, sources = producer.merge_summary(
        output_dir=tmp_path,
        dataset="ganymede",
        campaign_id=campaign_id,
        models=["lstm"],
        horizon="h7",
    )
    assert is_json_object(row := summary["lstm"])

    assert summary_path.name == summary_name
    assert sources == {"lstm": source}
    assert row["status"] == "ok"
    assert trial_metrics_reference(row)["artifact_path"] == relative


def test_authority_keeps_older_source_stale_after_newer_source_moves(tmp_path: Path) -> None:
    base, latest = _publish_two(tmp_path)
    historical = {path: path.read_bytes() for path in (base, latest)}
    authority_files = list(base.parent.glob("*authority*.json"))
    moved = latest.with_suffix(".moved")
    _ = latest.rename(moved)

    selected = existing_claim_grade_path(base, "3w")
    with pytest.raises(ResultContractError) as raised:
        _ = complete_summary_row(
            SummaryArtifact("fkmad", "3w", base.with_name("summary.json"), base)
        )

    assert selected is None
    assert raised.value.code == "stale_source"
    assert len(authority_files) == 3
    assert all('"trials"' not in authority.read_text() for authority in authority_files)
    assert base.read_bytes() == historical[base]
    assert moved.exists()


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("missing", "waiting"),
        pytest.param("incomplete", "invalid", id="incomplete-incomplete"),
        ("malformed", "invalid"),
        ("wrong_contract", "invalid"),
        ("complete", "ok"),
    ],
)
def test_standalone_validator_reports_truthful_source_state(
    tmp_path: Path, case: str, expected: str,
) -> None:
    output_dir = (
        tmp_path / "results" / "hpo"
        if case in {"incomplete", "complete"}
        else tmp_path
    )
    source = validator.result_path(output_dir, "campaign", "fkmad")
    if case == "incomplete":
        atomic_write_json(source, _fkmad_claim(1, complete=False))
    elif case == "malformed":
        source.parent.mkdir(parents=True)
        _ = source.write_text("{")
    elif case == "wrong_contract":
        atomic_write_json(source, {"artifact_kind": "fixed_parameter_result"})
    elif case == "complete":
        atomic_write_json(source, _fkmad_claim(1))

    summary, all_valid = validator.build_summary(
        output_dir=output_dir,
        campaign_id="campaign",
        models=["fkmad"],
        allow_incomplete=False,
    )

    assert summary["fkmad"]["status"] == expected
    assert all_valid is (expected == "ok")


def test_standalone_validator_marks_missing_published_head_invalid(tmp_path: Path) -> None:
    base, latest = _publish_two(tmp_path)
    _ = latest.rename(latest.with_suffix(".moved"))

    summary, all_valid = validator.build_summary(
        output_dir=tmp_path,
        campaign_id="campaign",
        models=["fkmad"],
        allow_incomplete=False,
    )
    merged, _ = producer.merge_summary(
        output_dir=tmp_path, dataset="3w", campaign_id="campaign",
        models=["fkmad"], horizon="h7",
    )

    assert all_valid is False
    assert summary["fkmad"]["status"] == "invalid"
    assert summary["fkmad"]["path"] != str(base)
    assert is_json_object(merged_row := merged["fkmad"])
    assert merged_row["status"] == "invalid"


@pytest.mark.parametrize("latest_state", ["incomplete", "missing"])
def test_fixed_params_consumer_rejects_nonclaim_authoritative_head_before_output(tmp_path: Path, latest_state: str) -> None:
    base, latest = _publish_two(tmp_path, latest_complete=latest_state == "missing")
    if latest_state == "missing":
        _ = latest.rename(latest.with_suffix(".moved"))
    output = tmp_path / "fixed-output"

    completed = subprocess.run(
        [
            sys.executable, "scripts/run_fkmad_fixed_params_eval.py",
            "--source-result", str(base), "--campaign-id", "r2-check",
            "--output-dir", str(output), "--device", "cpu", "--dry-run",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert completed.returncode != 0
    assert not output.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "bogus"),
        ("status", "incomplete"),
        ("skipped", 0),
        ("skipped", 1),
        ("skipped", "false"),
        ("skipped", True),
    ],
)
def test_diagnostic_rows_reject_mismatched_status_and_nonboolean_skip(
    tmp_path: Path, field: str, value: JsonValue,
) -> None:
    source = tmp_path / "campaign" / "fkmad.json"
    artifact = SummaryArtifact("fkmad", "3w", source.with_name("summary.json"), source)
    row = diagnostic_summary_row(artifact, ValidationStatus.WAITING)
    row[field] = value
    publication = SummaryPublication(artifact.summary_path, "3w", {"fkmad": source})

    with pytest.raises(ResultContractError):
        _ = validated_summary_payload(publication, {"fkmad": row})


def test_no_campaign_diagnostic_rejects_symlinked_dataset_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    result_root = tmp_path / "result"
    result_root.mkdir()
    (result_root / "ganymede").symlink_to(outside, target_is_directory=True)
    source = result_root / "ganymede" / "lstm_h7.json"
    artifact = SummaryArtifact("lstm", "ganymede", result_root / "summary_ganymede.json", source)
    publication = SummaryPublication(artifact.summary_path, "ganymede", {"lstm": source})

    with pytest.raises(ResultContractError) as raised:
        _ = validated_summary_payload(publication, {"lstm": diagnostic_summary_row(artifact, ValidationStatus.WAITING)})

    assert raised.value.code == "symlink_escape"


def test_skip_existing_row_is_nonclaim_but_resolves_claim_grade_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "ganymede" / "lstm_h7.json"
    atomic_write_json(source, _forecast_claim())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_optuna_hpo.py", "--dataset", "ganymede", "--models", "lstm",
            "--horizon", "h7", "--output-dir", str(tmp_path), "--skip-existing",
        ],
    )

    producer.main()

    summary_path = tmp_path / "summary_ganymede.json"
    assert is_json_object(summary := parse_json_value(summary_path.read_text()))
    assert is_json_object(row := summary.get("lstm"))
    publication = SummaryPublication(summary_path, "ganymede", {"lstm": source})
    assert (row["status"], row["validation_status"], row["claim_grade"]) == (
        "skipped", "complete", False,
    )
    assert row["skipped"] is True
    assert validated_summary_payload(publication, {"lstm": row})["lstm"] == row


def test_sparse_version_gap_has_bounded_deterministic_diagnostic(tmp_path: Path) -> None:
    base = tmp_path / "campaign" / "fkmad.json"
    atomic_write_json(_versioned_path(base, 200_000), single_trial_summary_integrity_result())

    with pytest.raises(ResultContractError) as raised:
        _ = current_artifact_path(base)

    assert raised.value.code in {"claim_history_gap", "invalid_claim_sequence"}
    assert len(raised.value.detail) < 256


def test_parser_limit_version_suffix_fails_closed_without_unbounded_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = tmp_path / "campaign" / "fkmad.json"
    candidate = base.with_name(f"fkmad.hpo-v{HPO_SCHEMA_VERSION}-{'9' * 5_000}.json")

    def discovered(_path: Path, _pattern: str) -> tuple[Path, ...]:
        return (candidate,)

    monkeypatch.setattr(Path, "glob", discovered)
    with pytest.raises(ResultContractError) as raised:
        _ = current_artifact_path(base)

    assert raised.value.code == "invalid_claim_sequence"
    assert len(raised.value.detail) < 256
