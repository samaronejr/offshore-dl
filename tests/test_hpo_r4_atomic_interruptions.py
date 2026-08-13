from __future__ import annotations

import os
import tempfile
from pathlib import Path
from types import TracebackType
from typing import Never, Self

import pytest

from offshore_dl.training.hpo_artifact_writer import atomic_write_json


class _InterruptingStream:
    name: str
    _path: Path
    _interruption: KeyboardInterrupt

    def __init__(self, path: Path, interruption: KeyboardInterrupt) -> None:
        self.name = str(path)
        self._path = path
        self._interruption = interruption

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback

    def write(self, value: str) -> Never:
        _ = self._path.write_text(value[:8])
        raise self._interruption


def test_atomic_write_keyboard_interrupt_during_write_removes_owned_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "claim.json"
    original = b'{"historical":true}\n'
    _ = target.write_bytes(original)
    temporary = tmp_path / ".claim.json.keyboard.tmp"
    interruption = KeyboardInterrupt("write interrupted")

    def interrupting_tempfile(
        *,
        mode: str,
        encoding: str,
        dir: Path,
        prefix: str,
        suffix: str,
        delete: bool,
    ) -> _InterruptingStream:
        del mode, encoding, prefix, suffix, delete
        assert dir == tmp_path
        _ = temporary.touch()
        return _InterruptingStream(temporary, interruption)

    monkeypatch.setattr(tempfile, "NamedTemporaryFile", interrupting_tempfile)

    with pytest.raises(KeyboardInterrupt) as raised:
        atomic_write_json(target, {"replacement": True})

    assert raised.value is interruption
    assert target.read_bytes() == original
    assert not temporary.exists()


def test_atomic_write_keyboard_interrupt_during_file_fsync_removes_owned_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "claim.json"
    original = b'{"historical":true}\n'
    _ = target.write_bytes(original)
    interruption = KeyboardInterrupt("file fsync interrupted")

    def interrupting_fsync(_descriptor: int) -> Never:
        raise interruption

    monkeypatch.setattr(os, "fsync", interrupting_fsync)

    with pytest.raises(KeyboardInterrupt) as raised:
        atomic_write_json(target, {"replacement": True})

    assert raised.value is interruption
    assert target.read_bytes() == original
    assert list(tmp_path.glob(".claim.json.*.tmp")) == []


def test_atomic_write_keyboard_interrupt_during_replace_removes_owned_temp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "claim.json"
    original = b'{"historical":true}\n'
    _ = target.write_bytes(original)
    interruption = KeyboardInterrupt("replace interrupted")
    original_replace = Path.replace

    def interrupting_replace(source: Path, destination: Path) -> Path:
        if source.name.startswith(".claim.json."):
            raise interruption
        return original_replace(source, destination)

    monkeypatch.setattr(Path, "replace", interrupting_replace)

    with pytest.raises(KeyboardInterrupt) as raised:
        atomic_write_json(target, {"replacement": True})

    assert raised.value is interruption
    assert target.read_bytes() == original
    assert list(tmp_path.glob(".claim.json.*.tmp")) == []


def test_atomic_write_keyboard_interrupt_during_directory_fsync_restores_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "claim.json"
    original = b'{"historical":true}\n'
    _ = target.write_bytes(original)
    interruption = KeyboardInterrupt("directory fsync interrupted")
    original_fsync = os.fsync
    call_count = 0

    def interrupting_second_fsync(descriptor: int) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise interruption
        original_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", interrupting_second_fsync)

    with pytest.raises(KeyboardInterrupt) as raised:
        atomic_write_json(target, {"replacement": True})

    assert raised.value is interruption
    assert target.read_bytes() == original
    assert list(tmp_path.glob(".claim.json.*.tmp")) == []
