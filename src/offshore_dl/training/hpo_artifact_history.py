from __future__ import annotations

import re
from pathlib import Path
from typing import Final, Never

from offshore_dl.training.hpo_artifact_authority_schema import (
    MAX_AUTHORITY_SEQUENCE,
    expected_artifact_path,
)
from offshore_dl.training.hpo_result_schema import HPO_SCHEMA_VERSION, ResultContractError

_MAX_GAP_RANGES: Final = 8
_MAX_SEQUENCE_DIGITS: Final = len(str(MAX_AUTHORITY_SEQUENCE))


def _fail(code: str, field: str, detail: str) -> Never:
    raise ResultContractError(code, field, detail)


def versioned_claim_path(path: Path, sequence: int) -> Path:
    return expected_artifact_path(path, sequence)


def _sequence_token(token: str, candidate: Path) -> int:
    if len(token) > _MAX_SEQUENCE_DIGITS:
        _fail(
            "invalid_claim_sequence",
            "artifact",
            f"name={candidate.name[:96]!r};digits={len(token)}",
        )
    try:
        sequence = int(token)
    except ValueError:
        _fail(
            "invalid_claim_sequence",
            "artifact",
            f"name={candidate.name[:96]!r};digits={len(token)}",
        )
    if (
        sequence < 2
        or sequence > MAX_AUTHORITY_SEQUENCE
        or token != str(sequence)
    ):
        _fail("ambiguous_claim_history", "artifact", str(candidate)[:160])
    return sequence


def _version_match(path: Path, candidate: Path) -> int:
    prefix = f"{path.stem}.hpo-v{HPO_SCHEMA_VERSION}"
    pattern = re.compile(
        rf"{re.escape(prefix)}(?:-(?P<sequence>[0-9]+))?{re.escape(path.suffix)}"
    )
    matched = pattern.fullmatch(candidate.name)
    if matched is None:
        _fail("ambiguous_claim_history", "artifact", str(candidate)[:160])
    token = matched.group("sequence")
    return 1 if token is None else _sequence_token(token, candidate)


def base_artifact_path(path: Path) -> Path:
    marker = f".hpo-v{HPO_SCHEMA_VERSION}"
    prefix, found, suffix = path.stem.partition(marker)
    if not found:
        return path
    if not suffix:
        return path.with_name(f"{prefix}{path.suffix}")
    if suffix.startswith("-") and suffix[1:].isdigit():
        _ = _sequence_token(suffix[1:], path)
        return path.with_name(f"{prefix}{path.suffix}")
    return path


def discovered_artifact_paths(path: Path) -> dict[int, Path]:
    prefix = f"{path.stem}.hpo-v{HPO_SCHEMA_VERSION}"
    found: dict[int, Path] = {}
    for candidate in path.parent.glob(f"{prefix}*{path.suffix}"):
        sequence = _version_match(path, candidate)
        if sequence in found:
            _fail("ambiguous_claim_history", "artifact", str(candidate)[:160])
        found[sequence] = candidate
    return found


def _gap_ranges(
    sequences: tuple[int, ...],
    covered: int,
) -> tuple[tuple[int, int], ...]:
    gaps: list[tuple[int, int]] = []
    previous = 0
    for sequence in sequences:
        start = previous + 1
        end = sequence - 1
        if end > covered and start <= end:
            gaps.append((max(start, covered + 1), end))
        previous = sequence
    return tuple(gaps)


def reject_artifact_gaps(discovered: dict[int, Path], covered: int) -> None:
    gaps = _gap_ranges(tuple(sorted(discovered)), covered)
    if not gaps:
        return
    missing_count = sum(end - start + 1 for start, end in gaps)
    shown = gaps[:_MAX_GAP_RANGES]
    ranges = ",".join(
        str(start) if start == end else f"{start}-{end}"
        for start, end in shown
    )
    omitted = len(gaps) - len(shown)
    suffix = "" if omitted == 0 else f",...(+{omitted}_ranges)"
    _fail(
        "claim_history_gap",
        "artifact",
        f"missing_count={missing_count};missing_ranges={ranges}{suffix}",
    )
