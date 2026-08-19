"""campaign_ctl schema-v3 revision support. No production campaign is created."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from offshore_dl.campaigns import CampaignManifest
from scripts.campaign_ctl import _revise
from tests.test_campaign_manifest_schema_dispatch import synthetic_v3_header
from tests.test_campaign_manifest_v2_golden import golden_v2_header, golden_v2_jobs

NEW_ID = "rrv1-canary_fc-20260901T090000Z"
NEW_UTC = "2026-09-01T09:00:00Z"


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def _sha(value: object) -> str:
    return "sha256:" + hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _args(tmp_path: Path, source: Path, **over: Any) -> argparse.Namespace:
    header = golden_v2_header()
    ns = argparse.Namespace(
        campaign_dir=source,
        new_campaign_dir=tmp_path / "revised",
        campaign_id=NEW_ID,
        created_utc=NEW_UTC,
        results_root=str(tmp_path / "rrv1" / "campaigns" / NEW_ID / "artifacts"),
        controller_id="controller-b",
        reason="synthetic revision",
        environment_contract=_canonical(header["environment_contract"]),
        execution_contract=None,
        manifest_schema_version=None,
    )
    for key, value in over.items():
        setattr(ns, key, value)
    return ns


def _v2_campaign(tmp_path: Path) -> Path:
    authority = CampaignManifest.create(
        tmp_path / "source", golden_v2_header(), golden_v2_jobs())
    return authority.campaign_dir


def _v3_campaign(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    header = synthetic_v3_header()
    authority = CampaignManifest.create(tmp_path / "source3", header, golden_v2_jobs())
    return authority.campaign_dir, header


def test_v2_revision_remains_schema_two(tmp_path: Path, capsys) -> None:
    source = _v2_campaign(tmp_path)
    assert _revise(_args(tmp_path, source)) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["manifest_schema_version"] == 2
    assert report["campaign_revision"] == 2
    revised = CampaignManifest.load(Path(report["campaign_dir"]))
    header = revised.manifest()["header"]
    assert "execution_contract" not in header
    assert header["supersedes_campaign_id"] == golden_v2_header()["campaign_id"]


def test_explicit_v2_to_v3_revision(tmp_path: Path, capsys) -> None:
    source = _v2_campaign(tmp_path)
    v3 = synthetic_v3_header()
    args = _args(
        tmp_path, source,
        manifest_schema_version=3,
        execution_contract=_canonical(v3["execution_contract"]),
        environment_contract=_canonical(v3["environment_contract"]),
    )
    assert _revise(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["manifest_schema_version"] == 3
    header = CampaignManifest.load(Path(report["campaign_dir"])).manifest()["header"]
    assert header["manifest_schema_version"] == 3
    assert header["execution_contract_sha256"] == _sha(v3["execution_contract"])


def test_v3_to_v3_revision_increments_revision(tmp_path: Path, capsys) -> None:
    source, v3 = _v3_campaign(tmp_path)
    args = _args(
        tmp_path, source,
        execution_contract=_canonical(v3["execution_contract"]),
        environment_contract=_canonical(v3["environment_contract"]),
    )
    assert _revise(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["manifest_schema_version"] == 3
    assert report["campaign_revision"] == 2


def test_v3_to_v2_revision_is_rejected(tmp_path: Path) -> None:
    source, _ = _v3_campaign(tmp_path)
    with pytest.raises(ValueError, match="cannot be revised down"):
        _revise(_args(tmp_path, source, manifest_schema_version=2))


def test_v3_revision_requires_execution_contract(tmp_path: Path) -> None:
    source = _v2_campaign(tmp_path)
    with pytest.raises(ValueError, match="requires --execution-contract"):
        _revise(_args(tmp_path, source, manifest_schema_version=3))


def test_execution_contract_requires_schema_three(tmp_path: Path) -> None:
    source = _v2_campaign(tmp_path)
    v3 = synthetic_v3_header()
    with pytest.raises(ValueError, match="requires manifest schema 3"):
        _revise(_args(tmp_path, source,
                      execution_contract=_canonical(v3["execution_contract"])))


@pytest.mark.parametrize("version", [0, 1, 4])
def test_unsupported_target_schema_version_is_rejected(
    tmp_path: Path, version: int
) -> None:
    source = _v2_campaign(tmp_path)
    with pytest.raises(ValueError, match="must be 2 or 3"):
        _revise(_args(tmp_path, source, manifest_schema_version=version))


def test_unresolved_cells_carry_forward_unchanged(tmp_path: Path, capsys) -> None:
    source = _v2_campaign(tmp_path)
    before = CampaignManifest.load(source).manifest()["cells"]
    assert _revise(_args(tmp_path, source)) == 0
    report = json.loads(capsys.readouterr().out)
    after = CampaignManifest.load(Path(report["campaign_dir"])).manifest()["cells"]
    assert report["cell_count"] == len(before)
    strip = lambda rows: [  # noqa: E731 - local projection for comparison only
        {k: v for k, v in row.items() if k not in {"cell_id"}} for row in rows
    ]
    assert strip(after) == strip(before)


def test_revision_does_not_touch_the_source_campaign(tmp_path: Path, capsys) -> None:
    source = _v2_campaign(tmp_path)
    before = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    _revise(_args(tmp_path, source))
    capsys.readouterr()
    after = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    assert after == before
