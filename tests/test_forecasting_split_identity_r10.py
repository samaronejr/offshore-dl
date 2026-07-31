from __future__ import annotations

import hashlib
from pathlib import Path
from types import TracebackType
from typing import BinaryIO, Self

import pytest

from offshore_dl.data.forecasting_split_identity import file_sha256


def test_chunked_file_hash_matches_one_shot_sha256(tmp_path: Path) -> None:
    # Given: content spanning several deliberately small hash chunks.
    content = bytes(range(251)) * 17
    path = tmp_path / "selected.parquet"
    _ = path.write_bytes(content)

    # When: selected-input identity hashes the file incrementally.
    observed = file_sha256(path, chunk_size=97)

    # Then: the identity is byte-for-byte equivalent to canonical SHA-256.
    assert observed == hashlib.sha256(content).hexdigest()


def test_chunked_file_hash_bounds_every_binary_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a selected input larger than the configured read bound.
    path = tmp_path / "selected.parquet"
    _ = path.write_bytes(b"bounded-read" * 100)
    original_open = Path.open
    read_sizes: list[int] = []

    class TrackingReader:
        def __init__(self, stream: BinaryIO) -> None:
            self.stream: BinaryIO = stream

        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc_value: BaseException | None,
            traceback: TracebackType | None,
        ) -> None:
            self.stream.close()

        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            return self.stream.read(size)

    def tracked_open(selected: Path, mode: str = "r") -> TrackingReader:
        assert mode == "rb"
        return TrackingReader(original_open(selected, "rb"))

    monkeypatch.setattr(Path, "open", tracked_open)

    # When: split identity hashes through the binary-reader seam.
    _ = file_sha256(path, chunk_size=64)

    # Then: every read is explicitly bounded and termination is observable.
    assert read_sizes
    assert all(size == 64 for size in read_sizes)
