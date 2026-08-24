"""Helpers for benchmark result roots.

Post-repair benchmark runs must not overwrite historical artifacts.  Writers
therefore default to ``results/post_fix`` unless an explicit output directory or
``OFFSHORE_DL_RESULTS_DIR`` is provided.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_RESULTS_ROOT = Path("results")
DEFAULT_WRITE_RESULTS_DIR = DEFAULT_RESULTS_ROOT / "post_fix"
_QUARANTINED_RESULT_CHILDREN = frozenset({"pre_fix", "post_fix", "hpo"})


def authoritative_rrv1_results_root(
    value: str | Path | None,
    *,
    manifest_root: str | Path | None = None,
    taskf_smoke_campaign_id: str | None = None,
) -> Path:
    if value is None or not str(value):
        raise ValueError("results_root is required")
    path = Path(value)
    if not path.is_absolute():
        raise ValueError("results_root must be an explicit absolute path")
    resolved = path.resolve(strict=False)
    if str(path) != str(resolved):
        raise ValueError("results_root must be normalized")
    parts = resolved.parts
    for index, part in enumerate(parts):
        if part != "results":
            continue
        if index == len(parts) - 1 or (
            index + 1 < len(parts)
            and parts[index + 1] in _QUARANTINED_RESULT_CHILDREN
        ):
            is_taskf_smoke_root = (
                taskf_smoke_campaign_id is not None
                and index == len(parts) - 1
                and index >= 2
                and parts[index - 1] == taskf_smoke_campaign_id
                and parts[index - 2] == "taskf-smoke"
            )
            if not is_taskf_smoke_root:
                raise ValueError(
                    "results_root is a generic or quarantined historical root"
                )
    if manifest_root is not None:
        manifest = authoritative_rrv1_results_root(
            manifest_root,
            taskf_smoke_campaign_id=taskf_smoke_campaign_id,
        )
        if resolved != manifest:
            raise ValueError("results_root does not match the manifest-declared root")
    return resolved


def resolve_results_dir(
    output_dir: str | Path | None = None,
    *,
    for_write: bool = True,
) -> Path:
    """Resolve the benchmark result root.

    Priority: explicit argument, ``OFFSHORE_DL_RESULTS_DIR``, then repaired
    write default (``results/post_fix``).  Read callers may pass
    ``for_write=False`` to prefer an existing post-fix tree while remaining
    compatible with legacy flat ``results`` layouts.
    """
    if output_dir is not None:
        return Path(output_dir)

    env_dir = os.environ.get("OFFSHORE_DL_RESULTS_DIR")
    if env_dir:
        return Path(env_dir)

    if for_write:
        return DEFAULT_WRITE_RESULTS_DIR

    if _contains_result_jsons(DEFAULT_WRITE_RESULTS_DIR):
        return DEFAULT_WRITE_RESULTS_DIR

    pre_fix = DEFAULT_RESULTS_ROOT / "pre_fix"
    if _contains_result_jsons(pre_fix):
        return pre_fix

    return DEFAULT_RESULTS_ROOT


def _contains_result_jsons(path: Path) -> bool:
    """Return True when a result root contains JSON artifacts."""
    try:
        return path.exists() and any(path.rglob("*.json"))
    except OSError:
        return False
