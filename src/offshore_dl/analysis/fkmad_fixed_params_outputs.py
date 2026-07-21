"""Output helpers for FK-MAD fixed-parameter confirmation runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from offshore_dl.utils.serialization import make_serializable


def result_path(output_dir: str | Path, campaign_id: str, seed: int) -> Path:
    """Return the canonical output path for one fixed-param seed."""
    return Path(output_dir) / "3w" / campaign_id / f"seed_{int(seed)}" / "fkmad.json"


def source_profile(source: dict[str, Any]) -> str | None:
    """Return the non-default preprocessing profile stored in a source result."""
    profile = source.get("preprocessing_profile")
    if profile in (None, "", "A0_current_baseline"):
        return None
    return str(profile)


def write_summary(
    *,
    output_dir: str | Path,
    campaign_id: str,
    seeds: list[int],
    source_result_label: str,
) -> Path:
    """Write a compact completion summary for available seed outputs."""
    rows: dict[str, Any] = {}
    for seed in seeds:
        path = result_path(output_dir, campaign_id, seed)
        if path.exists():
            data = json.loads(path.read_text())
            rows[str(seed)] = {
                "status": "ok",
                "path": str(path),
                "test_metrics": data.get("test_metrics", {}),
                "cv_aggregate": data.get("cv_aggregate", {}),
                "split_metadata": data.get("split_metadata", {}),
            }
        else:
            rows[str(seed)] = {"status": "missing", "path": str(path)}
    summary = {
        "campaign_id": campaign_id,
        "source_result": source_result_label,
        "seeds": rows,
    }
    summary_path = Path(output_dir) / "3w" / campaign_id / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(
            make_serializable(summary), indent=2, sort_keys=True, allow_nan=False
        )
    )
    return summary_path
