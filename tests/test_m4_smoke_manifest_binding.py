from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_ROOT = PROJECT_ROOT / "reports"
AUTHORITY_NAMES = frozenset(
    {
        "manifest.json",
        "events.jsonl",
        "state.json",
        "controller.json",
        ".controller.lock",
    }
)


def test_no_campaign_authority_markers_survive_under_reports() -> None:
    offending_paths = sorted(
        path.relative_to(PROJECT_ROOT).as_posix()
        for path in REPORTS_ROOT.rglob("*")
        if path.is_file() and path.name in AUTHORITY_NAMES
    )

    assert not offending_paths, (
        "campaign authority marker files survive under reports: "
        + ", ".join(offending_paths)
    )
