from __future__ import annotations

import os
from pathlib import Path
from typing import Never

from offshore_dl.training.hpo_result_schema import HPO_SCHEMA_VERSION, ResultContractError
from offshore_dl.training.hpo_summary_integrity import SummaryArtifact


def _fail(code: str, field: str, detail: str) -> Never:
    raise ResultContractError(code, field, detail)


def _base_stem(path: Path) -> str:
    marker = f".hpo-v{HPO_SCHEMA_VERSION}"
    prefix, found, suffix = path.stem.partition(marker)
    if found and (not suffix or suffix.startswith("-") and suffix[1:].isdigit()):
        return prefix
    return path.stem


def summary_artifact_paths(artifact: SummaryArtifact) -> tuple[Path, Path, Path]:
    root = Path(os.path.abspath(artifact.summary_path.parent))
    expected = Path(os.path.abspath(artifact.source_path))
    dataset_root = Path(os.path.abspath(root / artifact.dataset))
    no_campaign = (
        artifact.dataset not in {"", ".", ".."}
        and Path(artifact.dataset).name == artifact.dataset
        and artifact.summary_path.name == f"summary_{artifact.dataset}.json"
        and expected.parent == dataset_root
    )
    source_root = dataset_root if no_campaign else root
    if expected.parent != source_root:
        _fail("campaign_root_escape", "trial_metrics.artifact_path", str(expected))
    stem = _base_stem(expected)
    matches = stem == artifact.model or (
        artifact.dataset != "3w" and stem.startswith(f"{artifact.model}_h")
    )
    if not matches:
        _fail("model_mismatch", "trial_metrics.artifact_path", artifact.model)
    return root, source_root, expected


def validate_summary_artifact_identity(
    artifact: SummaryArtifact,
    relative: str | None = None,
    *,
    source_required: bool = True,
) -> None:
    root, source_root, expected = summary_artifact_paths(artifact)
    if relative is not None:
        path = Path(relative)
        if path.is_absolute():
            _fail("absolute_source_path", "trial_metrics.artifact_path", relative)
        candidate = Path(os.path.abspath(root / path))
        if ".." in path.parts:
            code = (
                "path_traversal"
                if candidate.resolve().is_relative_to(root.resolve())
                else "campaign_root_escape"
            )
            _fail(code, "trial_metrics.artifact_path", relative)
        if candidate != expected:
            _fail("unexpected_artifact", "trial_metrics.artifact_path", relative)
    try:
        resolved_root = root.resolve()
        resolved_source_root = source_root.resolve()
        resolved_expected = expected.resolve()
    except (OSError, RuntimeError) as error:
        _fail("unresolvable_source_path", "trial_metrics.artifact_path", str(error))
    if not resolved_source_root.is_relative_to(resolved_root):
        _fail("symlink_escape", "trial_metrics.artifact_path", str(expected))
    if not resolved_expected.is_relative_to(resolved_source_root):
        _fail("symlink_escape", "trial_metrics.artifact_path", str(expected))
    if resolved_expected != resolved_source_root / expected.name:
        _fail(
            "noncanonical_model_target",
            "trial_metrics.artifact_path",
            str(resolved_expected),
        )
    if source_required and not expected.exists():
        _fail("source_missing", "trial_metrics.artifact_path", str(expected))
