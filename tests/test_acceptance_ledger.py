"""Enforce the schema-v3 acceptance ledger.

The ledger maps every one of the 90 merged-policy acceptance checks to
executable test node ids. These tests fail if a check becomes unmapped, if a
mapped node id stops existing, or if the ledger drifts from the proposal.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = REPO_ROOT / "tests" / "fixtures" / "rrv1_acceptance_ledger.json"
PROPOSAL_PATH = (
    REPO_ROOT / "reports" / "rrv1" / "gcp-authoritative-execution-contract-proposal.json"
)


def _ledger() -> dict:
    return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))


def _proposal_checks() -> list[dict]:
    payload = json.loads(PROPOSAL_PATH.read_text(encoding="utf-8"))
    return payload["implementation_acceptance_checks"]


def test_ledger_exists_and_is_strict_json() -> None:
    ledger = _ledger()
    assert ledger["gate"] == "rrv1-schema-v3-acceptance-ledger"
    assert ledger["total_checks"] == 90


def test_ledger_covers_every_proposal_check_exactly_once() -> None:
    proposal_ids = [check["id"] for check in _proposal_checks()]
    ledger_ids = [check["id"] for check in _ledger()["checks"]]
    assert len(proposal_ids) == 90
    assert ledger_ids == proposal_ids


def test_ledger_has_no_unmapped_checks() -> None:
    ledger = _ledger()
    assert ledger["unmapped_checks"] == []
    for check in ledger["checks"]:
        assert check["test_node_ids"], check["id"]


def test_ledger_preserves_each_declared_expectation() -> None:
    expectations = {c["id"]: c["expectation"] for c in _proposal_checks()}
    for check in _ledger()["checks"]:
        assert check["expectation"] == expectations[check["id"]]


def test_every_mapped_node_id_exists() -> None:
    """Collect the referenced suites and prove every mapped node id is real."""
    nodes = {n for c in _ledger()["checks"] for n in c["test_node_ids"]}
    files = sorted({n.split("::", 1)[0] for n in nodes})
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-o", "addopts=", *files],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )
    if result.returncode != 0:
        pytest.fail(f"collection failed:\n{result.stdout[-2000:]}")
    available = {line.split("[")[0] for line in result.stdout.splitlines() if "::" in line}
    missing = sorted(nodes - available)
    assert not missing, f"ledger references {len(missing)} unknown nodes: {missing[:5]}"


def test_fail_closed_checks_are_mapped_to_negative_tests() -> None:
    """Every reject/invariant check must cite at least one test."""
    negative = [
        c for c in _ledger()["checks"]
        if c["expectation"] in {"reject", "invariant", "reject_without_revision"}
    ]
    assert len(negative) >= 55
    for check in negative:
        assert check["test_node_ids"], check["id"]
