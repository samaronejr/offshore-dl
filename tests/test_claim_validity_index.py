from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "reports" / "dissertation_claim_ledger_2026-05.md"

AFFECTED_CLAIMS = {
    "C-3W-S1-001",
    "C-3W-S1-002",
    "C-FC-GAN-001",
    "C-FC-GAN-002",
    "C-FC-FULL-001",
    "C-FC-FULL-002",
    "C-FC-BORDA-001",
    "C-FC-BORDA-002",
    "C-FC-BORDA-003",
    "C-FC-SPARSE-001",
    "C-CDF-002",
}
REQUIRED_STATUS_CLAIMS = AFFECTED_CLAIMS | {"C-CDF-001"}
REQUIRED_AUDIT_IDS = {
    *(f"A{number}" for number in range(1, 8)),
    *(f"B{number}" for number in range(1, 10)),
}
FKMAD_A0_CLAIMS = {
    f"C-3W-FKMAD-A0-{number:03d}" for number in range(1, 7)
}
NONPROMOTABLE_STATUSES = {
    "historical",
    "invalid",
    "pending_rerun",
    "provenance_only",
}
PROTECTED_BASELINES = {
    "reports/cdf_post_fix_summary_2026-05.json": (
        "ac9e041f7e1b9f2ba8eea211bb38f45a7029beabcbfc55871b6b04e9617546da"
    ),
    "reports/forecasting_borda.json": (
        "07d22f9cdff72849ffdd4ec775b4b7686833ba14a56a8782ac291e5aa41bfdc5"
    ),
    "reports/forecasting_performance_audit/forecasting_post_fix_sha256_manifest.txt": (
        "b5481cdd7f2c5eddf9e61e270f70489b42fce317a9f48ebd1e73eb7d8cc4c3f7"
    ),
    "results/post_fix/forecasting_summary.csv": (
        "4205912a1dd450723e2900eb9bd3a22b19e9b33a607f27714098d66b7f001779"
    ),
}


def _table_after_heading(text: str, heading: str) -> list[dict[str, str]]:
    marker = f"## {heading}"
    if marker not in text:
        raise ValueError(f"missing section: {heading}")
    section = text.split(marker, 1)[1]
    section = re.split(r"\n## ", section, maxsplit=1)[0]
    lines = [line for line in section.splitlines() if line.startswith("|")]
    if len(lines) < 3:
        raise ValueError(f"missing table: {heading}")

    def cells(line: str) -> list[str]:
        return [cell.strip() for cell in line.strip().strip("|").split("|")]

    headers = cells(lines[0])
    rows: list[dict[str, str]] = []
    for line in lines[2:]:
        values = cells(line)
        if len(values) != len(headers):
            raise ValueError(f"malformed table row in {heading}: {line}")
        rows.append(dict(zip(headers, values, strict=True)))
    return rows


def _indexed(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        value = row[key].strip("`")
        if value in result:
            raise ValueError(f"duplicate {key}: {value}")
        result[value] = row
    return result


def _release_metadata(text: str) -> dict[str, str]:
    rows = _table_after_heading(text, "Source-only release metadata")
    return {
        row["Field"].strip("`"): row["Value"].strip("`") for row in rows
    }


def _validate_claim_index(text: str) -> None:
    claims = _indexed(_table_after_heading(text, "Claim validity index"), "Claim ID")
    missing_claims = (REQUIRED_STATUS_CLAIMS | FKMAD_A0_CLAIMS) - claims.keys()
    if missing_claims:
        raise ValueError(f"missing claims: {sorted(missing_claims)}")
    for claim_id in AFFECTED_CLAIMS:
        status = claims[claim_id]["Machine status"].strip("`")
        if status not in NONPROMOTABLE_STATUSES:
            raise ValueError(f"affected claim is promotable: {claim_id}={status}")
        if claims[claim_id]["Promotion allowed"].strip("`") != "false":
            raise ValueError(f"affected claim permits promotion: {claim_id}")
        if not claims[claim_id]["Rerun requirement"].strip():
            raise ValueError(f"affected claim lacks rerun requirement: {claim_id}")
    preserved = claims["C-CDF-001"]
    if preserved["Machine status"].strip("`") != "preserved":
        raise ValueError("C-CDF-001 must be explicitly preserved")
    if not preserved["Unaffected rationale"].strip():
        raise ValueError("C-CDF-001 lacks unaffected rationale")

    issues = _indexed(_table_after_heading(text, "Audit issue disposition map"), "Issue ID")
    if set(issues) != REQUIRED_AUDIT_IDS:
        raise ValueError(
            f"audit IDs differ: missing={sorted(REQUIRED_AUDIT_IDS - issues.keys())}; "
            f"extra={sorted(issues.keys() - REQUIRED_AUDIT_IDS)}"
        )
    for issue_id, row in issues.items():
        if not re.fullmatch(r"`?[0-9a-f]{40}`?", row["Source fix commit"]):
            raise ValueError(f"invalid source fix commit for {issue_id}")
        for field in ("Focused test", "Affected claim family", "Disposition"):
            if not row[field].strip():
                raise ValueError(f"missing {field} for {issue_id}")

    metadata = _release_metadata(text)
    expected_metadata = {
        "source_fix_range": (
            "c7f96d41f72bffd239963c9238e0d410fb5b58b4.."
            "864b300a9428deb9169e53ebcf2ed90cd4c6d9e1"
        ),
        "source_fix_commit_count": "22",
        "release_status": "source_only",
        "rerun_required": "true",
        "performance_status": "unknown",
        "benchmark_rerun_performed": "false",
        "promotion_allowed": "false",
    }
    for field, expected in expected_metadata.items():
        if metadata.get(field) != expected:
            raise ValueError(f"release metadata mismatch: {field}")

    baselines = _indexed(
        _table_after_heading(text, "Protected artifact baselines"), "Path"
    )
    if set(baselines) != set(PROTECTED_BASELINES):
        raise ValueError("protected baseline path set changed")
    for path, expected_hash in PROTECTED_BASELINES.items():
        if baselines[path]["SHA256"].strip("`") != expected_hash:
            raise ValueError(f"protected baseline hash changed in ledger: {path}")


def test_claim_validity_index_is_complete_and_nonpromotable() -> None:
    _validate_claim_index(LEDGER.read_text(encoding="utf-8"))


def test_validator_rejects_affected_claim_marked_current() -> None:
    text = LEDGER.read_text(encoding="utf-8")
    mutated = text.replace(
        "| `C-3W-S1-001` | `pending_rerun` |",
        "| `C-3W-S1-001` | `current` |",
        1,
    )
    assert mutated != text
    with pytest.raises(ValueError, match="affected claim is promotable"):
        _validate_claim_index(mutated)


def test_validator_rejects_omitted_audit_id() -> None:
    text = LEDGER.read_text(encoding="utf-8")
    mutated = re.sub(r"^\| `B9` \|.*\n", "", text, count=1, flags=re.MULTILINE)
    assert mutated != text
    with pytest.raises(ValueError, match="audit IDs differ"):
        _validate_claim_index(mutated)


def test_protected_artifact_baseline_hashes_are_immutable() -> None:
    text = LEDGER.read_text(encoding="utf-8")
    _validate_claim_index(text)
    for relative_path, expected_hash in PROTECTED_BASELINES.items():
        digest = hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        assert digest == expected_hash, relative_path


def test_validator_rejects_altered_protected_baseline_hash() -> None:
    text = LEDGER.read_text(encoding="utf-8")
    path, expected_hash = next(iter(PROTECTED_BASELINES.items()))
    mutated = text.replace(expected_hash, "0" * 64, 1)
    assert mutated != text, path
    with pytest.raises(ValueError, match="protected baseline hash changed"):
        _validate_claim_index(mutated)
