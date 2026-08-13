from __future__ import annotations

import json

from offshore_dl.analysis.fkmad_a1_common import JsonMapping


def render_markdown(result: JsonMapping) -> str:
    lines = [
        "# FK-MAD A3 single-branch decision",
        "",
        f"- Decision: `{result.get('decision')}`",
        f"- Mode: `{result.get('mode')}`",
        "",
        "## Failed thresholds",
        *(f"- `{item}`" for item in result.get("failed_thresholds", [])),
        "",
        "## Metrics",
        "```json",
        json.dumps(result.get("metrics"), indent=2, sort_keys=True, allow_nan=False),
        "```",
        "",
        "## CV aggregate",
        "```json",
        json.dumps(
            result.get("cv_aggregate"), indent=2, sort_keys=True, allow_nan=False
        ),
        "```",
        "",
        "## Normal-Hydrate diagnostics",
        "```json",
        json.dumps(
            result.get("normal_hydrate_errors"),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        "```",
        "",
        "## Claim boundary",
        json.dumps(
            result.get("claim_boundary"), indent=2, sort_keys=True, allow_nan=False
        ),
        "",
    ]
    return "\n".join(str(line) for line in lines)
