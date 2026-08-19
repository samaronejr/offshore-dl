"""Golden-byte compatibility tests for campaign manifest schema v2.

These fixtures were produced by the unmodified schema-v2 implementation at commit
140fd5e4c15cd42ba50834c255f34d70a391537d, BEFORE any schema-dispatch refactor.

If a change to the manifest implementation makes these tests fail, repair the
implementation. Never regenerate the fixtures to make a failing implementation
pass; that would destroy the only evidence that schema v2 is byte-stable.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from offshore_dl.campaigns.manifest import CampaignManifest

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "campaign_manifest_v2"

CAMPAIGN_ID = "rrv1-canary_fc-20260813T120000Z"
CREATED_UTC = "2026-08-13T12:00:00Z"
RESULTS_ROOT = (
    f"/tmp/offshore-dl-schema-v2-golden/rrv1/campaigns/{CAMPAIGN_ID}/artifacts"
)
SIDECARS = ("manifest.json", "events.jsonl", "state.json", "controller.json")


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _golden_environment_contract() -> dict[str, object]:
    return {
        "container_digest": None,
        "sif_sha256": None,
        "pip_freeze_sha256": f"sha256:{'a' * 64}",
    }


def golden_v2_header() -> dict[str, object]:
    """The exact fixed-input header used to produce the golden bytes."""
    contract = _golden_environment_contract()
    return {
        "manifest_schema_version": 2,
        "campaign_id": CAMPAIGN_ID,
        "family": "canary_fc",
        "source_commit": "c006575a5a4e8e6b7b9460e5d89b1e74d92b4d86",
        "repository_tree_hash": "dd4d9f2126f208e00113ae953ad74ffa3b232123",
        "created_utc": CREATED_UTC,
        "created_by": "pytest",
        "results_root": RESULTS_ROOT,
        "dataset_fingerprints": {"ganymede": "sha256:dataset"},
        "notes": "deterministic fixture",
        "controller_id": "controller-a",
        "campaign_revision": 1,
        "supersedes_campaign_id": None,
        "revision_reason": None,
        "environment_contract": contract,
        "environment_contract_sha256": "sha256:"
        + hashlib.sha256(_canonical(contract).encode("utf-8")).hexdigest(),
    }


def golden_v2_job(**overrides: object) -> dict[str, object]:
    job: dict[str, object] = {
        "dataset": "ganymede",
        "dataset_fingerprint": "sha256:dataset",
        "model": "lstm",
        "task": "forecasting",
        "horizon": 7,
        "well_mode": "multi_well",
        "selected_well": None,
        "selected_well_token": None,
        "seed": 42,
        "param_identity": "sha256:params",
        "preprocessing_profile": "baseline",
        "config_hash": "sha256:config",
        "artifact_relpath": "metrics.json",
        "validator": "validate_forecasting",
    }
    job.update(overrides)
    return job


def golden_v2_jobs() -> list[dict[str, object]]:
    return [golden_v2_job(seed=42), golden_v2_job(seed=7)]


def _expected() -> dict[str, object]:
    return json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))


def _recreate(tmp_path: Path) -> CampaignManifest:
    return CampaignManifest.create(
        tmp_path / "campaign", golden_v2_header(), golden_v2_jobs()
    )


def test_golden_fixture_files_exist() -> None:
    for name in (*SIDECARS, "expected.json"):
        assert (FIXTURES / name).is_file(), f"missing golden fixture: {name}"


def test_fresh_v2_creation_reproduces_golden_manifest_bytes(tmp_path: Path) -> None:
    authority = _recreate(tmp_path)
    produced = authority.manifest_path.read_bytes()
    golden = (FIXTURES / "manifest.json").read_bytes()
    assert produced == golden


def test_fresh_v2_creation_reproduces_golden_content_hash(tmp_path: Path) -> None:
    authority = _recreate(tmp_path)
    assert authority.content_hash == _expected()["content_hash"]


def test_golden_manifest_sha256_is_stable(tmp_path: Path) -> None:
    authority = _recreate(tmp_path)
    digest = hashlib.sha256(authority.manifest_path.read_bytes()).hexdigest()
    assert digest == _expected()["manifest_sha256"]


@pytest.mark.parametrize("name", SIDECARS)
def test_initial_authority_sidecars_are_byte_identical(
    tmp_path: Path, name: str
) -> None:
    """All four initial authority files are deterministic for fixed inputs.

    events.jsonl, state.json and controller.json contain no wall-clock, host,
    process or random component: every timestamp is the fixed created_utc and
    every path is relative to the fixed results_root.
    """
    authority = _recreate(tmp_path)
    produced = (authority.campaign_dir / name).read_bytes()
    assert produced == (FIXTURES / name).read_bytes()


def test_cell_order_and_ids_are_identical(tmp_path: Path) -> None:
    authority = _recreate(tmp_path)
    payload = json.loads(authority.manifest_path.read_text(encoding="utf-8"))
    assert [cell["cell_id"] for cell in payload["cells"]] == _expected()["cell_ids"]


def test_header_field_set_is_unchanged(tmp_path: Path) -> None:
    authority = _recreate(tmp_path)
    payload = json.loads(authority.manifest_path.read_text(encoding="utf-8"))
    assert sorted(payload["header"].keys()) == _expected()["header_field_names"]


def test_golden_manifest_is_canonical_and_reserializes_identically() -> None:
    text = (FIXTURES / "manifest.json").read_text(encoding="utf-8")
    payload = json.loads(text)
    assert text == f"{_canonical(payload)}\n"


def test_loading_the_golden_fixture_does_not_rewrite_it(tmp_path: Path) -> None:
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    for name in SIDECARS:
        shutil.copy2(FIXTURES / name, campaign / name)
    before = {name: (campaign / name).read_bytes() for name in SIDECARS}

    authority = CampaignManifest.load(campaign)
    _ = authority.manifest()
    _ = authority.content_hash

    after = {name: (campaign / name).read_bytes() for name in SIDECARS}
    assert after == before


def test_golden_content_hash_matches_recomputed_plan_hash() -> None:
    payload = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    plan = {key: value for key, value in payload.items() if key != "content_hash"}
    expected = (
        "sha256:" + hashlib.sha256(_canonical(plan).encode("utf-8")).hexdigest()
    )
    assert payload["content_hash"] == expected


def test_v2_authority_behaviour_remains_available(tmp_path: Path) -> None:
    authority = _recreate(tmp_path)
    state = authority.state()
    assert authority.results_root == Path(RESULTS_ROOT)
    assert isinstance(state, dict)
    assert len(authority.manifest()["cells"]) == 2
    with authority.acquire_controller("controller-a") as lease:
        assert lease.controller_id == "controller-a"
