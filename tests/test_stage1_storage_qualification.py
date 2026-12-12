"""DECLARED SYNTHETIC qualification tests; real bounded local I/O, not Lustre proof."""
import copy
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from datetime import UTC
from pathlib import Path
from unittest import mock

from scripts.lib import stage1_storage_qualification as storage

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/lib/stage1_storage_qualification.py"


class StorageQualificationTests(unittest.TestCase):
    data: dict[str, object]

    def __init__(self, methodName="runTest"):
        super().__init__(methodName)
        self.temp = tempfile.TemporaryDirectory(prefix="task15b-synthetic-")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "campaign"
        self.root.mkdir()
        (self.root / ".stage1-storage-prior").write_bytes(b"KEEP")
        self.record = self.base / "qualification.json"
        self.identity = {"type": "lustre", "fsid": "1234abcd"}
        self.data = {
            "schema": "offshore_dl.stage1_storage_qualification", "schema_version": 1,
            "verdict": "qualified", "campaign_root": str(self.root),
            "filesystem": self.identity.copy(),
            "valid_from_utc": "2020-01-01T00:00:00Z",
            "valid_until_utc": "2099-01-01T00:00:00Z",
            "basis": {"reviewer": "DECLARED SYNTHETIC TEST ONLY",
                      "non_cow": True, "allocated_overwrite_zero_free_blocks": True,
                      "fsync_durable": True, "identity_stable_across_clients": True,
                      "evidence": [{"reference": "synthetic:review", "sha256": "a" * 64}]},
        }

    def save(self):
        self.record.write_text(json.dumps(self.data))
        return hashlib.sha256(self.record.read_bytes()).hexdigest()

    def check(self, digest=None):
        with mock.patch.object(storage, "observe_filesystem", return_value=self.identity):
            return storage.qualify(str(self.root), str(self.record), digest or self.save())

    def unchanged(self):
        self.assertEqual(list(self.root.iterdir()), [self.root / ".stage1-storage-prior"])
        self.assertEqual((self.root / ".stage1-storage-prior").read_bytes(), b"KEEP")

    def test_valid_synthetic_real_io_bounded_and_clean(self):
        real_allocate = os.posix_fallocate
        observed = []

        def allocate(fd, offset, size):
            observed.append((offset, size, os.fstat(fd).st_size))
            self.assertEqual(len(list(self.root.iterdir())), 2)
            return real_allocate(fd, offset, size)

        with mock.patch.object(storage.os, "posix_fallocate", side_effect=allocate):
            result = self.check()
        self.assertEqual(observed, [(0, 4096, 0)])
        self.assertEqual(result["probe_bytes"], 4096)
        self.assertEqual(result["blocks_before"], result["blocks_after"])
        blocks = result["blocks_before"]
        assert isinstance(blocks, int)
        self.assertGreaterEqual(blocks, 8)
        self.unchanged()

    def test_invalid_records_never_probe(self):
        changes = [
            ("verdict", "pending"), ("verdict", "unknown"), ("verdict", "unqualified"),
            ("campaign_root", str(self.base)), ("valid_until_utc", "2020-01-02T00:00:00Z"),
            ("valid_from_utc", "2098-01-01T00:00:00Z"), ("valid_from_utc", "invalid"),
            ("filesystem", {"type": "btrfs", "fsid": "1234abcd"}),
            ("filesystem", {"type": "unknown", "fsid": "1234abcd"}),
            ("filesystem", {"type": "lustre", "fsid": "different"}),
            ("filesystem", {"type": "lustre", "fsid": "abcd"}),
            ("filesystem", {"type": "lustre", "fsid": "0"}),
            ("basis", {}), ("schema_version", True), ("extra", 1),
        ]
        original = copy.deepcopy(self.data)
        for key, value in changes:
            with self.subTest(key=key, value=value):
                self.data = copy.deepcopy(original)
                self.data[key] = value
                with mock.patch.object(storage, "compatibility_probe") as probe:
                    with self.assertRaises(storage.StorageRefusal):
                        self.check()
                    probe.assert_not_called()
                self.unchanged()

    def test_each_basis_decision_and_evidence_required(self):
        original = copy.deepcopy(self.data)
        original_basis = self.data["basis"]
        assert isinstance(original_basis, dict)
        for key in original_basis:
            for value in (None, False, "", [], 1):
                with self.subTest(key=key, value=value):
                    self.data = copy.deepcopy(original)
                    basis = self.data["basis"]
                    assert isinstance(basis, dict)
                    basis[key] = value
                    with mock.patch.object(storage, "compatibility_probe") as probe:
                        with self.assertRaises(storage.StorageRefusal):
                            self.check()
                        probe.assert_not_called()
        self.unchanged()

    def test_missing_hash_malformed_and_duplicate_leave_root_untouched(self):
        with mock.patch.object(storage, "compatibility_probe") as probe:
            with self.assertRaises(storage.StorageRefusal) as error:
                self.check("a" * 64)
            self.assertEqual(error.exception.code, "qualification_read")
            self.save()
            with self.assertRaises(storage.StorageRefusal) as error:
                self.check("b" * 64)
            self.assertEqual(error.exception.code, "qualification_hash")
            for raw in (b"{", b'{"schema":1,"schema":2}', b"[]", b"x" * 65537):
                self.record.write_bytes(raw)
                with self.assertRaises(storage.StorageRefusal):
                    self.check(hashlib.sha256(raw).hexdigest())
            probe.assert_not_called()
        self.unchanged()

    def test_normal_space_probe_cannot_issue_record_or_bypass_evidence(self):
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            storage.compatibility_probe(fd)
        finally:
            os.close(fd)
        self.assertFalse(self.record.exists())
        with self.assertRaises(storage.StorageRefusal):
            self.check("a" * 64)
        self.unchanged()

    def test_io_failures_and_short_io_cleanup(self):
        for primitive in ("posix_fallocate", "write", "fsync", "pwrite", "pread", "fstat"):
            with self.subTest(primitive=primitive):
                with mock.patch.object(storage.os, primitive, side_effect=OSError(5, "injected I/O")), self.assertRaises(storage.StorageRefusal):
                    self.check()
                self.unchanged()
        for primitive, value in (("write", 1), ("pwrite", 0), ("pread", b"wrong")):
            with self.subTest(primitive=primitive):
                with mock.patch.object(storage.os, primitive, return_value=value), self.assertRaises(storage.StorageRefusal):
                    self.check()
                self.unchanged()

    def test_second_fsync_error_real_first_write(self):
        real_fsync = os.fsync
        calls = []

        def fsync(fd):
            calls.append(fd)
            if len(calls) == 2:
                raise OSError(5, "overwrite fsync")
            real_fsync(fd)

        with mock.patch.object(storage.os, "fsync", side_effect=fsync), self.assertRaises(storage.StorageRefusal):
            self.check()
        self.assertEqual(len(calls), 2)
        self.unchanged()

    def test_allocation_change_refuses(self):
        real_stat = os.fstat
        calls = []

        def stat(fd):
            value = real_stat(fd)
            calls.append(value)
            return mock.Mock(st_size=value.st_size, st_blocks=value.st_blocks + (8 if len(calls) == 2 else 0))

        with mock.patch.object(storage.os, "fstat", side_effect=stat), self.assertRaises(storage.StorageRefusal) as error:
            self.check()
        self.assertEqual(error.exception.code, "probe_allocation")
        self.unchanged()

    def test_unsupported_primitive_refuses(self):
        with mock.patch.object(storage.os, "posix_fallocate", side_effect=NotImplementedError("unsupported")), self.assertRaises(storage.StorageRefusal) as error:
            self.check()
        self.assertEqual(error.exception.code, "probe_unsupported")
        self.unchanged()

    def test_exclusive_collision_never_adopts_prior_file(self):
        with mock.patch.object(storage.uuid, "uuid4", return_value=mock.Mock(hex="prior")), self.assertRaises(storage.StorageRefusal):
            self.check()
        self.unchanged()

    def test_alias_root_refuses_before_probe(self):
        alias = self.base / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        self.data["campaign_root"] = str(alias)
        digest = self.save()
        with mock.patch.object(storage, "compatibility_probe") as probe:
            with self.assertRaises(storage.StorageRefusal) as error:
                storage.qualify(str(alias), str(self.record), digest)
            self.assertEqual(error.exception.code, "qualification_root")
            probe.assert_not_called()
        self.unchanged()

    def test_interval_boundaries(self):
        from datetime import datetime
        start = datetime(2020, 1, 1, tzinfo=UTC)
        end = datetime(2099, 1, 1, tzinfo=UTC)
        self.assertEqual(storage.validate_record(self.data, str(self.root), start), self.identity)
        with self.assertRaises(storage.StorageRefusal):
            storage.validate_record(self.data, str(self.root), end)

    def test_required_window_boundaries_and_types(self):
        from datetime import datetime, timedelta
        end = datetime(2099, 1, 1, tzinfo=UTC)
        now = end - timedelta(seconds=7200)
        self.assertEqual(storage.validate_record(self.data, str(self.root), now, 7200), self.identity)
        for duration in (7201, -1, True, 1.5, 86401):
            with self.subTest(duration=duration), self.assertRaises(storage.StorageRefusal) as error:
                storage.validate_record(self.data, str(self.root), now, duration)
            self.assertEqual(error.exception.code, "qualification_window")

    def test_required_window_rechecked_before_and_after_real_io(self):
        from datetime import datetime, timedelta
        end = datetime(2099, 1, 1, tzinfo=UTC)
        good, late = end - timedelta(seconds=7201), end - timedelta(seconds=7199)
        digest = self.save()
        real_probe = storage.compatibility_probe
        for times, writes in (([good, late], 0), ([good, good, late], 1)):
            with mock.patch.object(storage, "datetime", wraps=datetime) as clock, \
                    mock.patch.object(storage, "observe_filesystem", return_value=self.identity), \
                    mock.patch.object(storage, "compatibility_probe", wraps=real_probe) as probe:
                clock.now.side_effect = times
                with self.assertRaises(storage.StorageRefusal) as error:
                    storage.qualify(str(self.root), str(self.record), digest, 7200)
                self.assertEqual(error.exception.code, "qualification_window")
                self.assertEqual(probe.call_count, writes)
            self.unchanged()

    def test_missing_keys_and_evidence_hash_refuse_before_probe(self):
        original = copy.deepcopy(self.data)
        for key in original:
            self.data = copy.deepcopy(original)
            del self.data[key]
            with mock.patch.object(storage, "compatibility_probe") as probe:
                with self.assertRaises(storage.StorageRefusal):
                    self.check()
                probe.assert_not_called()
        self.data = copy.deepcopy(original)
        basis = self.data["basis"]
        assert isinstance(basis, dict)
        basis["evidence"] = [{"reference": "synthetic:review", "sha256": "not-a-digest"}]
        with self.assertRaises(storage.StorageRefusal):
            self.check()
        self.unchanged()

    def test_signals_cleanup_without_timing(self):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGUSR1):
            with self.subTest(signal=sig):
                def interrupt(fd, sig=sig):
                    os.kill(os.getpid(), sig)
                with mock.patch.object(storage.os, "fsync", side_effect=interrupt), self.assertRaises(storage.StorageRefusal) as error:
                    self.check()
                self.assertEqual(error.exception.code, "interrupted")
                self.unchanged()

    def test_observer_unknown_malformed_failed_and_synthetic_identity(self):
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, fd)
        for output in ("794c7630:1234", "bd00bd0:0", "bd00bd0:xyz", "bd00bd0:1234\nextra"):
            with mock.patch.object(storage.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, output, "")), self.assertRaises(storage.StorageRefusal):
                storage.observe_filesystem(fd)
        with mock.patch.object(storage.subprocess, "run", side_effect=FileNotFoundError("stat")), self.assertRaises(storage.StorageRefusal):
            storage.observe_filesystem(fd)
        with mock.patch.object(storage.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "bd00bd0:1234abcd\n", "")):
            self.assertEqual(storage.observe_filesystem(fd), self.identity)

    def test_cli_synthetic_stat_real_probe_and_refusals(self):
        # Only the read-only identity utility is synthetic. All file I/O is real.
        tools = self.base / "bin"
        tools.mkdir()
        stat = tools / "stat"
        stat.write_text("#!/bin/sh\nprintf 'bd00bd0:1234abcd\\n'\n")
        stat.chmod(0o700)
        env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"])
        digest = self.save()
        argv = [sys.executable, str(SCRIPT), "--campaign-root", str(self.root),
                "--qualification", str(self.record), "--expected-sha256", digest]
        passed = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(passed.returncode, 0, passed.stderr + passed.stdout)
        self.assertEqual(passed.stdout.splitlines()[0], "STORAGE_QUALIFICATION=passed")
        self.unchanged()
        self.record.unlink()
        refused = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=10, check=False)
        self.assertEqual(refused.returncode, 4)
        self.assertEqual(json.loads(refused.stdout.splitlines()[1])["reason"], "qualification_read")
        for flags in ([], ["--help"]):
            invalid = subprocess.run([sys.executable, str(SCRIPT)] + flags,
                                     capture_output=True, text=True, timeout=10, check=False)
            self.assertEqual(invalid.returncode, 4)
            self.assertIn("STORAGE_QUALIFICATION=refused", invalid.stdout.splitlines())
        self.unchanged()


if __name__ == "__main__":
    unittest.main()
