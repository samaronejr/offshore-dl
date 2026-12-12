"""Read exact M4 source objects without importing historical implementations.

Full-history source distribution must retain the original M4 producer commits.
Missing objects are errors, including in shallow or single-branch checkouts.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Final

CANDIDATE: Final = "c342ca75bead46a0bc0e15ff08ee1aeb19a8f5a4"
HPO_REBIND: Final = "8c66094380ad0f19792dd207015f9b71e8fe659c"
REPOSITORY: Final = Path(__file__).resolve().parents[1]


def source_bytes(
    revision: str,
    logical_path: str,
    *,
    expected_revision: str,
    repository: Path = REPOSITORY,
) -> bytes:
    """Require the independently pinned revision and its original Git object."""
    assert revision == expected_revision, f"incorrect M4 source pin: {revision}"
    return subprocess.run(
        ["git", "-C", str(repository), "show", f"{revision}:{logical_path}"],
        capture_output=True,
        check=True,
    ).stdout


def assert_source_hash(content: bytes, expected_sha256: str) -> None:
    """Compare exact bytes with an independently recorded historical digest."""
    actual = hashlib.sha256(content).hexdigest()
    assert actual == expected_sha256, f"M4 source digest mismatch: {actual}"
