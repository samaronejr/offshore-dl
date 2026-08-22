from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import TypedDict, cast

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_ROOT = PROJECT_ROOT / "reports" / "rrv1"
REVIEWS_ROOT = REPORTS_ROOT / "reviews"
DIGEST_PATTERN = re.compile(r"^(sha256:)?[0-9a-f]{64}$")


class ReviewPin(TypedDict):
    filename: str
    file_sha256: str


class SupersededPin(TypedDict):
    manifest: str
    content_hash: str
    file_sha256: str
    campaign_id: str


class SupersessionSidecar(TypedDict):
    superseded_for_execution: bool
    m4_authorized: bool
    promotion_allowed: bool
    effective: bool
    claim_eligible: bool
    claim_grade: bool
    preserved_as: str
    reason: str
    successor_profile: str
    reviews: list[ReviewPin]
    superseded: list[SupersededPin]


EXPECTED_REVIEWS: list[ReviewPin] = [
    {
        "filename": "AI_engineer_Governance_Review_Issue_17_Final_Binding.md",
        "file_sha256": (
            "637af3ec98024b81de54ed97a9f6a55dd675f0372f3bb6572772ded12972eed9"
        ),
    },
    {
        "filename": "AI_Scientist_Governance_Review_Issue_17_Final_Binding.md",
        "file_sha256": (
            "9e487cc1e8dcb8cb2bb84787982c81be33cf7bbaad41222cfa3e33fc27dd4c03"
        ),
    },
]
EXPECTED_SUPERSEDED: list[SupersededPin] = [
    {
        "manifest": "reports/rrv1/m4-final-manifest-canary-fc-e4b03de0.json",
        "content_hash": (
            "sha256:e23f45c9a611bf8c4cca79e01572b569ac4129d064f4b459bdc2c9c9f0ea756a"
        ),
        "file_sha256": (
            "4437fd50ea48804dcea1f0dbebb37884c1e9141ed1aa7a6271fe83ab7fa1f858"
        ),
        "campaign_id": "rrv1-canary_fc-20260821T203000Z",
    },
    {
        "manifest": "reports/rrv1/m4-final-manifest-canary-3w-e4b03de0.json",
        "content_hash": (
            "sha256:d6e7ab2de9bdbee476a48c97578cbc2e953c2672df81c9ed92ce1ab8696bea1e"
        ),
        "file_sha256": (
            "6a986fa7051b5e9b425bb693605198265870ff90b76c4cd4b900915c56a30c29"
        ),
        "campaign_id": "rrv1-canary_3w-20260821T203000Z",
    },
    {
        "manifest": "reports/rrv1/m4-final-manifest-canary-cdf-e4b03de0.json",
        "content_hash": (
            "sha256:4fca254f8ecae944e538f144a4c0b2d28edca67f43368d3a06f6b1775e52aeba"
        ),
        "file_sha256": (
            "8a8543fa3b529da206350292f3232cc075c045fba693dfad8b4cb85d22404836"
        ),
        "campaign_id": "rrv1-canary_cdf-20260821T203000Z",
    },
]
PRESERVED_FILE_SHA256 = {
    "reports/rrv1/m4-final-manifest-canary-fc-e4b03de0.json": (
        "4437fd50ea48804dcea1f0dbebb37884c1e9141ed1aa7a6271fe83ab7fa1f858"
    ),
    "reports/rrv1/m4-final-manifest-canary-3w-e4b03de0.json": (
        "6a986fa7051b5e9b425bb693605198265870ff90b76c4cd4b900915c56a30c29"
    ),
    "reports/rrv1/m4-final-manifest-canary-cdf-e4b03de0.json": (
        "8a8543fa3b529da206350292f3232cc075c045fba693dfad8b4cb85d22404836"
    ),
    "reports/rrv1/m4-final-source-binding.json": (
        "c62882590c5dc48322561dbe18bc83cf6c07cb3dff7626d4e71b55d306adff09"
    ),
    "reports/rrv1/m4-final-source-binding.md": (
        "c0e4fba9c9bc55887c92a505ac641eb154ec03b90a98fc521f062e8bd466463c"
    ),
}
REVIEW_SOURCES = {
    EXPECTED_REVIEWS[0]["filename"]: Path("/home/samarone/Downloads")
    / EXPECTED_REVIEWS[0]["filename"],
    EXPECTED_REVIEWS[1]["filename"]: Path("/home/samarone/Downloads")
    / EXPECTED_REVIEWS[1]["filename"],
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sidecar_path(pytestconfig: pytest.Config) -> Path:
    configured = Path(str(pytestconfig.getoption("--sidecar")))
    return configured if configured.is_absolute() else PROJECT_ROOT / configured


def _load_sidecar(pytestconfig: pytest.Config) -> SupersessionSidecar:
    return cast(
        SupersessionSidecar,
        json.loads(_sidecar_path(pytestconfig).read_text(encoding="utf-8")),
    )


def test_supersession_policy_flags(pytestconfig: pytest.Config) -> None:
    sidecar = _load_sidecar(pytestconfig)

    assert sidecar["superseded_for_execution"] is True
    for field in (
        "m4_authorized",
        "promotion_allowed",
        "effective",
        "claim_eligible",
        "claim_grade",
    ):
        assert sidecar[field] is False
    assert "m4_launch_authorized" not in sidecar
    assert sidecar["preserved_as"] == "immutable historical evidence"
    assert sidecar["successor_profile"] == "rrv1-smoke_{fc,3w,cdf}"
    assert sidecar["reason"] == (
        "Production-grade canary cells are superseded by the bounded "
        "functional-smoke profile per the scientist review."
    )


def test_supersession_records_are_exact(pytestconfig: pytest.Config) -> None:
    sidecar = _load_sidecar(pytestconfig)

    assert sidecar["reviews"] == EXPECTED_REVIEWS
    assert sidecar["superseded"] == EXPECTED_SUPERSEDED


def test_supersession_pins_live(pytestconfig: pytest.Config) -> None:
    sidecar = _load_sidecar(pytestconfig)

    for pin in sidecar["superseded"]:
        manifest_path = PROJECT_ROOT / pin["manifest"]
        recomputed_file_sha256 = _sha256(manifest_path)
        assert recomputed_file_sha256 == pin["file_sha256"], (
            f"file_sha256 recompute mismatch for {pin['manifest']}: "
            f"expected {pin['file_sha256']}, got {recomputed_file_sha256}"
        )
        manifest = cast(
            dict[str, object],
            json.loads(manifest_path.read_text(encoding="utf-8")),
        )
        assert manifest["content_hash"] == pin["content_hash"]
        header = cast(dict[str, object], manifest["header"])
        assert header["campaign_id"] == pin["campaign_id"]


def test_supersession_preserves_historical_files() -> None:
    for relative_path, expected_sha256 in PRESERVED_FILE_SHA256.items():
        assert _sha256(PROJECT_ROOT / relative_path) == expected_sha256


def test_supersession_review_copies_match_sources() -> None:
    for pin in EXPECTED_REVIEWS:
        source = REVIEW_SOURCES[pin["filename"]]
        copied = REVIEWS_ROOT / pin["filename"]
        assert copied.read_bytes() == source.read_bytes()
        assert _sha256(copied) == pin["file_sha256"]


def test_supersession_digest_values_are_full(pytestconfig: pytest.Config) -> None:
    sidecar = _load_sidecar(pytestconfig)
    digests = [review["file_sha256"] for review in sidecar["reviews"]]
    for pin in sidecar["superseded"]:
        digests.extend((pin["content_hash"], pin["file_sha256"]))

    assert all(DIGEST_PATTERN.fullmatch(digest) for digest in digests)


def test_supersession_human_readable_companion_exists() -> None:
    companion = REPORTS_ROOT / "m4-canary-supersession-e4b03de0.md"
    text = companion.read_text(encoding="utf-8")

    assert "bounded functional-smoke profile" in text
    assert "immutable historical evidence" in text
