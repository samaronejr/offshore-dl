"""Paths, report stems, and provenance helpers for FK-MAD confirmation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final


DEFAULT_REPORT_DIR: Final = Path("reports/fkmad_improvement")
DEFAULT_REPORT_STEM: Final = "fkmad_a0_confirmatory_multiseed"
REPORT_STEM_CHARS: Final = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
)


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON object from ``path``."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        msg = f"Expected JSON object at {path}"
        raise ValueError(msg)
    return data


def sha256_file(path: str | Path) -> str:
    """Return a SHA256 checksum for provenance."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_report_stem(report_stem: str) -> str:
    stem = report_stem.strip()
    if not stem:
        msg = "report_stem must be non-empty"
        raise ValueError(msg)
    if any(char not in REPORT_STEM_CHARS for char in stem):
        msg = "report_stem must contain only letters, numbers, hyphens, or underscores"
        raise ValueError(msg)
    return stem


def seed_result_path(output_dir: str | Path, campaign_id: str, seed: int) -> Path:
    """Return the canonical fixed-parameter result path for one seed."""
    return Path(output_dir) / "3w" / campaign_id / f"seed_{int(seed)}" / "fkmad.json"


def trusted_fkmad_baseline(baseline_report: str | Path) -> dict[str, Any]:
    """Return the trusted FK-MAD held-out baseline from an inventory report."""
    report = load_json(baseline_report)
    for artifact in report.get("artifacts", []):
        if (
            artifact.get("valid_direct_heldout_baseline")
            and artifact.get("name") == "fkmad_feature_pre_fix"
        ):
            return dict(artifact)
    msg = f"No trusted fkmad_feature_pre_fix baseline found in {baseline_report}"
    raise ValueError(msg)
