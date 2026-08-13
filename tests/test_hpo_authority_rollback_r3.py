from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from offshore_dl.evaluation.scalar_metric import (
    JsonObject,
    is_json_object,
    parse_json_value,
)
from offshore_dl.training.hpo_artifact_authority import authority_record_path
from offshore_dl.training.hpo_artifact_writer import (
    atomic_write_json,
    claim_grade_output_path,
    claim_grade_payload,
    current_artifact_path,
    existing_claim_grade_path,
)
from offshore_dl.training.hpo_result_schema import (
    HPO_SCHEMA_VERSION,
    ResultContractError,
)
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact
from offshore_dl.training.hpo_summary_publication import complete_summary_row
from tests.fkmad_canonical_fixtures import canonical_hpo_result


def _claim(dataset: str, depth: int) -> JsonObject:
    metric = "f1_macro" if dataset == "3w" else "mae"
    return canonical_hpo_result(
        metric,
        trial_values=(0.7, 0.8),
        final_cv_values=(0.72, 0.82),
        best_params={"depth": depth},
        test_metrics={metric: 0.75},
        n_train=80,
        n_test=20,
    )


def _layout(root: Path, layout: str) -> tuple[Path, SummaryArtifact]:
    if layout == "campaign":
        base = root / "3w" / "campaign" / "fkmad.json"
        summary = base.with_name("summary.json")
        return base, SummaryArtifact("fkmad", "3w", summary, base)
    base = root / "ganymede" / "lstm_h7.json"
    summary = root / "summary_ganymede.json"
    return base, SummaryArtifact("lstm", "ganymede", summary, base)


def _versioned_path(base: Path, sequence: int) -> Path:
    suffix = "" if sequence == 1 else f"-{sequence}"
    return base.with_name(
        f"{base.stem}.hpo-v{HPO_SCHEMA_VERSION}{suffix}{base.suffix}"
    )


def _anchors(base: Path) -> list[Path]:
    return sorted(base.parent.glob(f"{base.stem}.hpo-authority-v1-*.json"))


def _publish_two(root: Path, layout: str = "campaign") -> tuple[Path, Path]:
    base, artifact = _layout(root, layout)
    atomic_write_json(base, _claim(artifact.dataset, 1))
    assert complete_summary_row(artifact)["status"] == "ok"
    latest = claim_grade_output_path(base)
    atomic_write_json(latest, _claim(artifact.dataset, 2))
    assert current_artifact_path(base) == latest
    return base, latest


def _rewrite_pointer_to_base(base: Path) -> None:
    pointer = authority_record_path(base)
    value = parse_json_value(pointer.read_text(encoding="utf-8"))
    if not is_json_object(value):
        raise AssertionError("authority pointer is not an object")
    value["sequence"] = 0
    value["artifact_name"] = base.name
    value["sha256"] = hashlib.sha256(base.read_bytes()).hexdigest()
    atomic_write_json(pointer, value)


def test_missing_selected_trial_identity_remains_nonclaim() -> None:
    payload = _claim("3w", 1)
    hpo = payload.get("hpo")
    assert is_json_object(hpo)
    _ = hpo.pop("best_trial")

    with pytest.raises(ResultContractError) as raised:
        _ = claim_grade_payload(payload, "3w")

    assert raised.value.code == "missing_best_trial"
    assert raised.value.field == "hpo.best_trial"


@pytest.mark.parametrize("layout", ["campaign", "no-campaign"])
def test_rewriting_current_pointer_cannot_revive_older_claim(
    tmp_path: Path,
    layout: str,
) -> None:
    base, latest = _publish_two(tmp_path, layout)
    moved = latest.with_suffix(".moved")
    _ = latest.rename(moved)
    _rewrite_pointer_to_base(base)

    assert current_artifact_path(base) == latest
    assert existing_claim_grade_path(base, "3w" if layout == "campaign" else "ganymede") is None
    with pytest.raises(ResultContractError) as raised:
        _ = complete_summary_row(_layout(tmp_path, layout)[1])

    assert raised.value.code == "stale_source"
    assert len(_anchors(base)) == 2
    assert all('"trials"' not in anchor.read_text() for anchor in _anchors(base))


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("sequence", 0),
        ("artifact_sha256", "0" * 64),
        ("predecessor_anchor_sha256", "0" * 64),
        ("series_name", "other.json"),
        ("artifact_name", "other.json"),
        ("result_root_sha256", "0" * 64),
    ],
)
def test_latest_anchor_metadata_tamper_fails_closed(
    tmp_path: Path,
    field: str,
    replacement: str | int,
) -> None:
    base, _ = _publish_two(tmp_path)
    anchors = _anchors(base)
    assert len(anchors) == 2
    latest_anchor = anchors[-1]
    value = parse_json_value(latest_anchor.read_text(encoding="utf-8"))
    if not is_json_object(value):
        raise AssertionError("authority anchor is not an object")
    value[field] = replacement
    atomic_write_json(latest_anchor, value)

    with pytest.raises(ResultContractError):
        _ = current_artifact_path(base)


def test_missing_latest_anchor_is_not_silently_truncated(tmp_path: Path) -> None:
    base, _ = _publish_two(tmp_path)
    anchors = _anchors(base)
    assert len(anchors) == 2
    anchors[-1].unlink()

    with pytest.raises(ResultContractError) as raised:
        _ = current_artifact_path(base)

    assert raised.value.code == "authority_history_truncated"


def test_conflicting_same_sequence_anchor_fails_closed(tmp_path: Path) -> None:
    base, _ = _publish_two(tmp_path)
    latest = _anchors(base)[-1]
    conflict = latest.with_name(
        f"{base.stem}.hpo-authority-v1-01{base.suffix}"
    )
    atomic_write_json(conflict, _claim("3w", 9))

    with pytest.raises(ResultContractError) as raised:
        _ = current_artifact_path(base)

    assert raised.value.code == "ambiguous_authority_history"


@pytest.mark.parametrize("layout", ["campaign", "no-campaign"])
def test_unanchored_contiguous_publication_recovers_monotonically(
    tmp_path: Path,
    layout: str,
) -> None:
    base, artifact = _layout(tmp_path, layout)
    atomic_write_json(base, _claim(artifact.dataset, 1))
    assert current_artifact_path(base) == base
    latest = _versioned_path(base, 1)
    atomic_write_json(latest, _claim(artifact.dataset, 2))

    assert current_artifact_path(base) == latest
    assert len(_anchors(base)) == 2


def test_missing_latest_source_remains_authoritative(tmp_path: Path) -> None:
    base, latest = _publish_two(tmp_path)
    _ = latest.rename(latest.with_suffix(".moved"))

    assert current_artifact_path(base) == latest
    assert existing_claim_grade_path(base, "3w") is None


def test_huge_sparse_anchor_sequence_is_bounded(
    tmp_path: Path,
) -> None:
    base = tmp_path / "campaign" / "fkmad.json"
    candidate = base.with_name(
        f"{base.stem}.hpo-authority-v1-{'9' * 180}{base.suffix}"
    )
    candidate.parent.mkdir(parents=True)
    _ = candidate.write_text("{}", encoding="utf-8")
    with pytest.raises(ResultContractError) as raised:
        _ = current_artifact_path(base)

    assert raised.value.code == "invalid_authority_sequence"
    assert len(raised.value.detail) < 256
