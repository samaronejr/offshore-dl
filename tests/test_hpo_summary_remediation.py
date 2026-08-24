from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from offshore_dl.evaluation.scalar_metric import JsonObject, JsonValue, is_json_object, parse_json_value
from offshore_dl.training.hpo_artifact_writer import atomic_write_json
from offshore_dl.training.hpo_result_schema import ResultContractError
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from offshore_dl.training.hpo_summary_publication import (
    SummaryPublication,
    complete_summary_row,
    validated_summary_payload,
)
from tests.fkmad_canonical_fixtures import (
    single_trial_summary_integrity_result,
    trial_metrics_reference,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_model(campaign_dir: Path, model: str, payload: JsonObject) -> Path:
    source = campaign_dir / f"{model}.json"
    atomic_write_json(source, payload)
    return source


def _artifact(summary_path: Path, source: Path, model: str = "fkmad") -> SummaryArtifact:
    return SummaryArtifact(model, "3w", summary_path, source)


def _complete_row(artifact: SummaryArtifact) -> JsonObject:
    return complete_summary_row(artifact)


def _validate(artifact: SummaryArtifact, row: JsonObject) -> JsonObject:
    publication = SummaryPublication(
        artifact.summary_path,
        artifact.dataset,
        {artifact.model: artifact.source_path},
    )
    return validated_summary_payload(publication, {artifact.model: row})


def test_validator_write_summary_publishes_resolvable_compact_rows(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "results" / "hpo"
    campaign_dir = output_dir / "3w" / "campaign"
    source = _write_model(
        campaign_dir,
        "fkmad",
        single_trial_summary_integrity_result(),
    )

    completed = subprocess.run(
        [
            sys.executable,
            "scripts/validate_hpo_3w_results.py",
            "--campaign-id",
            "campaign",
            "--output-dir",
            str(output_dir),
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

    assert completed.returncode == 0, completed.stderr
    summary_path = campaign_dir / "summary.json"
    summary = parse_json_value(summary_path.read_text())
    assert is_json_object(summary)
    row = summary.get("fkmad")
    assert is_json_object(row)
    reference = trial_metrics_reference(row)
    assert "hpo" not in row
    assert "trials" not in row
    assert "trials" not in reference
    assert _validate(_artifact(summary_path, source), row) == summary


@pytest.mark.parametrize(
    "field_path",
    [
        ("hpo_schema_version",),
        ("trial_metric_schema_version",),
        ("trial_count",),
        ("complete_trial_count",),
        ("best_trial_number",),
        ("coverage",),
        ("state_counts", "COMPLETE"),
        ("best_trial_cv_aggregate", "f1_macro_valid_count"),
        (
            "best_trial_cv_metric_provenance",
            "primary_metric_present_count",
        ),
    ],
)
def test_reference_rejects_boolean_numeric_aliases(
    tmp_path: Path,
    field_path: tuple[str, ...],
) -> None:
    campaign_dir = tmp_path / "3w" / "campaign"
    source = _write_model(
        campaign_dir,
        "fkmad",
        single_trial_summary_integrity_result(),
    )
    summary_path = campaign_dir / "summary.json"
    artifact = _artifact(summary_path, source)
    row = _complete_row(artifact)
    target = trial_metrics_reference(row)
    for field in field_path[:-1]:
        nested = target.get(field)
        assert is_json_object(nested)
        target = nested
    target[field_path[-1]] = True

    with pytest.raises(ResultContractError) as raised:
        _ = _validate(artifact, row)

    assert raised.value.code == "invalid_type"


def test_complete_row_rejects_forged_test_metrics(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "3w" / "campaign"
    source = _write_model(
        campaign_dir,
        "fkmad",
        single_trial_summary_integrity_result(),
    )
    summary_path = campaign_dir / "summary.json"
    artifact = _artifact(summary_path, source)
    row = _complete_row(artifact)
    metrics = row.get("test_metrics")
    assert is_json_object(metrics)
    metrics["f1_macro"] = 0.01

    with pytest.raises(ResultContractError) as raised:
        _ = _validate(artifact, row)

    assert raised.value.field == "test_metrics"


@pytest.mark.parametrize(
    ("field", "forged"),
    [
        ("unknown_claim", True),
        ("hpo", {"trials": []}),
        ("trials", []),
    ],
)
def test_complete_row_rejects_unknown_or_trial_bearing_fields(
    tmp_path: Path,
    field: str,
    forged: JsonValue,
) -> None:
    campaign_dir = tmp_path / "3w" / "campaign"
    source = _write_model(
        campaign_dir,
        "fkmad",
        single_trial_summary_integrity_result(),
    )
    summary_path = campaign_dir / "summary.json"
    artifact = _artifact(summary_path, source)
    row = _complete_row(artifact)
    row[field] = forged

    with pytest.raises(ResultContractError) as raised:
        _ = _validate(artifact, row)

    assert raised.value.code == "additional_fields"


def test_summary_rejects_cross_model_source(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "3w" / "campaign"
    source = _write_model(
        campaign_dir,
        "random_forest",
        single_trial_summary_integrity_result(),
    )
    summary_path = campaign_dir / "summary.json"
    row = _complete_row(_artifact(summary_path, source, "random_forest"))
    expected = _artifact(summary_path, campaign_dir / "fkmad.json")

    with pytest.raises(ResultContractError) as raised:
        _ = _validate(expected, row)

    assert raised.value.code == "unexpected_artifact"


def test_summary_rejects_adjacent_campaign_source(tmp_path: Path) -> None:
    target_dir = tmp_path / "3w" / "campaign-a"
    target_dir.mkdir(parents=True)
    source_dir = tmp_path / "3w" / "campaign-b"
    source = _write_model(
        source_dir,
        "fkmad",
        single_trial_summary_integrity_result(),
    )
    summary_path = target_dir / "summary.json"
    row = _complete_row(_artifact(source_dir / "summary.json", source))
    trial_metrics_reference(row)["artifact_path"] = "../campaign-b/fkmad.json"
    expected = _artifact(summary_path, target_dir / "fkmad.json")

    with pytest.raises(ResultContractError) as raised:
        _ = _validate(expected, row)

    assert raised.value.code == "campaign_root_escape"


def test_summary_rejects_dot_dot_traversal(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "3w" / "campaign"
    source = _write_model(
        campaign_dir,
        "fkmad",
        single_trial_summary_integrity_result(),
    )
    (campaign_dir / "nested").mkdir()
    summary_path = campaign_dir / "summary.json"
    artifact = _artifact(summary_path, source)
    row = _complete_row(artifact)
    trial_metrics_reference(row)["artifact_path"] = "nested/../fkmad.json"

    with pytest.raises(ResultContractError) as raised:
        _ = _validate(artifact, row)

    assert raised.value.code == "path_traversal"


def test_summary_rejects_symlink_escape(tmp_path: Path) -> None:
    campaign_dir = tmp_path / "3w" / "campaign"
    outside = _write_model(
        tmp_path / "outside",
        "fkmad",
        single_trial_summary_integrity_result(),
    )
    campaign_dir.mkdir(parents=True)
    source = campaign_dir / "fkmad.json"
    source.symlink_to(outside)
    summary_path = campaign_dir / "summary.json"
    outside_summary = outside.parent / "summary.json"
    row = _complete_row(_artifact(outside_summary, outside))
    row["path"] = str(source)
    trial_metrics_reference(row)["artifact_path"] = "fkmad.json"

    with pytest.raises(ResultContractError) as raised:
        _ = _validate(_artifact(summary_path, source), row)

    assert raised.value.code == "symlink_escape"
