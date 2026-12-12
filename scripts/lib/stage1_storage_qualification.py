"""Consume a reviewed Lustre qualification; NEVER qualify storage from probe I/O.

Host-side Python 3.9+, stdlib and GNU stat only. The caller must bind the reviewed
record byte hash in its authorized argv. This is not origin authentication or a
zero-free-block/backend test. See task-15/rework/storage/interface.json.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

UTC = timezone(timedelta(0))
SCHEMA = "offshore_dl.stage1_storage_qualification"
PROBE_BYTES = 4096
MAX_RECORD_BYTES = 65536
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGUSR1)
HEX = re.compile(r"[0-9a-f]{64}\Z")
FSID = re.compile(r"[0-9a-f]{1,32}\Z")


class StorageRefusal(Exception):
    """A fail-closed pre-science rejection."""

    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code


def require(condition, code, detail):
    if not condition:
        raise StorageRefusal(code, detail)


def exact_keys(value, keys, code="qualification_schema"):
    require(isinstance(value, dict) and set(value) == set(keys), code, "object keys differ")


def text(value):
    return isinstance(value, str) and bool(value.strip())


def digest_string(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "qualification_schema", "duplicate JSON key")
        result[key] = value
    return result


def utc_time(value):
    require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value),
            "qualification_interval", "UTC seconds required")
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    except ValueError as error:
        raise StorageRefusal("qualification_interval", str(error)) from error


def validate_record(record, root: str, now: datetime, required_duration_seconds: object = 0):
    exact_keys(record, ("schema", "schema_version", "verdict", "campaign_root", "filesystem",
                        "valid_from_utc", "valid_until_utc", "basis"))
    require(record["schema"] == SCHEMA and type(record["schema_version"]) is int
            and record["schema_version"] == 1, "qualification_schema", "unsupported schema")
    require(record["verdict"] == "qualified", "qualification_verdict", "not explicitly qualified")
    require(record["campaign_root"] == root, "qualification_root", "record root mismatch")
    filesystem = record["filesystem"]
    exact_keys(filesystem, ("type", "fsid"))
    require(filesystem["type"] == "lustre", "qualification_filesystem", "only reviewed Lustre supported")
    fsid = filesystem["fsid"]
    require(isinstance(fsid, str) and FSID.fullmatch(fsid) is not None and int(fsid, 16) != 0,
            "qualification_filesystem", "unknown filesystem identity")
    basis = record["basis"]
    decisions = ("non_cow", "allocated_overwrite_zero_free_blocks", "fsync_durable",
                 "identity_stable_across_clients")
    exact_keys(basis, ("reviewer", "evidence") + decisions, "qualification_basis")
    require(text(basis["reviewer"]) and all(basis[key] is True for key in decisions),
            "qualification_basis", "reviewed non-CoW, zero-free overwrite, fsync and identity basis required")
    evidence = basis["evidence"]
    require(isinstance(evidence, list) and bool(evidence), "qualification_basis", "missing evidence")
    for item in evidence:
        exact_keys(item, ("reference", "sha256"), "qualification_basis")
        require(text(item["reference"]) and digest_string(item["sha256"]),
                "qualification_basis", "immutable evidence reference and hash required")
    start, end = utc_time(record["valid_from_utc"]), utc_time(record["valid_until_utc"])
    require(start <= now < end, "qualification_interval", "outside qualification validity interval")
    if type(required_duration_seconds) is not int or not 0 <= required_duration_seconds <= 86400:
        raise StorageRefusal("qualification_window", "required duration must be integer seconds in 0..86400")
    require(now + timedelta(seconds=required_duration_seconds) <= end,
            "qualification_window", "qualification expires before required allocation window")
    return filesystem


def observe_filesystem(root_fd):
    """fsid stability/uniqueness across target clients remains a REVIEW requirement."""
    try:
        result = subprocess.run(
            ["stat", "--file-system", "--format=%t:%i", "--", f"/proc/self/fd/{root_fd}"],
            pass_fds=(root_fd,), capture_output=True, text=True, timeout=10, check=False,
            env=dict(os.environ, LC_ALL="C"),
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError) as error:
        raise StorageRefusal("filesystem_observation", str(error)) from error
    require(result.returncode == 0, "filesystem_observation", "stat failed: " + result.stderr.strip())
    match = re.fullmatch(r"bd00bd0:([0-9a-f]{1,32})\n?", result.stdout)
    if match is None:
        raise StorageRefusal("filesystem_observation", "unknown/non-Lustre stat identity")
    fsid = match.group(1)
    require(int(fsid, 16) != 0, "filesystem_observation", "zero fsid is unknown")
    return {"type": "lustre", "fsid": fsid}


@contextmanager
def blocked_signals():
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


@contextmanager
def refusal_signals():
    def interrupted(signum, frame):
        raise StorageRefusal("interrupted", f"signal {signum}")

    previous = {}
    try:
        for signum in SIGNALS:
            previous[signum] = signal.signal(signum, interrupted)
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def compatibility_probe(root_fd):
    """One exclusive owned file, bounded normal-space compatibility ONLY."""
    require(all(hasattr(os, name) for name in ("posix_fallocate", "pwrite", "pread")),
            "probe_unsupported", "allocated positional I/O primitives unavailable")
    fd = None
    owned = False
    name = f".stage1-storage-{uuid.uuid4().hex}"
    step = "create"
    try:
        with blocked_signals():
            fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=root_fd)
            owned = True
        step = "preallocate"
        os.posix_fallocate(fd, 0, PROBE_BYTES)
        step = "write"
        require(os.write(fd, b"U" * PROBE_BYTES) == PROBE_BYTES, "probe_write", "short payload write")
        step = "initial_fsync"
        os.fsync(fd)
        before = os.fstat(fd)
        require(before.st_size == PROBE_BYTES and before.st_blocks * 512 >= PROBE_BYTES,
                "probe_allocation", "payload not fully allocated")
        step = "overwrite"
        require(os.pwrite(fd, b"F", 0) == 1, "probe_write", "short allocated-byte overwrite")
        step = "overwrite_fsync"
        os.fsync(fd)
        step = "readback"
        require(os.pread(fd, PROBE_BYTES, 0) == b"F" + b"U" * (PROBE_BYTES - 1),
                "probe_readback", "payload mismatch or short read")
        after = os.fstat(fd)
        require(after.st_size == before.st_size and after.st_blocks == before.st_blocks,
                "probe_allocation", "allocation/size changed")
        return {"probe_bytes": PROBE_BYTES, "blocks_before": before.st_blocks,
                "blocks_after": after.st_blocks}
    except NotImplementedError as error:
        raise StorageRefusal("probe_unsupported", f"{step}: {error}") from error
    except OSError as error:
        raise StorageRefusal("probe_io", f"{step}: {error}") from error
    finally:
        # Never inspect/adopt/remove a prior file. An O_EXCL collision owns nothing.
        with blocked_signals():
            try:
                if owned:
                    os.unlink(name, dir_fd=root_fd)
            except OSError as error:
                raise StorageRefusal("probe_cleanup", str(error)) from error
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError as error:
                        raise StorageRefusal("probe_cleanup", str(error)) from error


def qualify(campaign_root: str, qualification: str, expected_sha256: str,
            required_duration_seconds: int = 0):
    with refusal_signals():
        require(digest_string(expected_sha256), "qualification_hash", "expected lowercase SHA256 required")
        try:
            with open(qualification, "rb") as stream:
                raw = stream.read(MAX_RECORD_BYTES + 1)
        except OSError as error:
            raise StorageRefusal("qualification_read", str(error)) from error
        require(len(raw) <= MAX_RECORD_BYTES, "qualification_schema", "record exceeds 65536 bytes")
        require(hashlib.sha256(raw).hexdigest() == expected_sha256,
                "qualification_hash", "record byte hash mismatch")
        try:
            record = json.loads(raw, object_pairs_hook=unique_object)
        except (ValueError, UnicodeError, RecursionError) as error:
            raise StorageRefusal("qualification_schema", str(error)) from error
        try:
            canonical = str(Path(campaign_root).resolve(strict=True))
        except (OSError, RuntimeError, ValueError) as error:
            raise StorageRefusal("qualification_root", str(error)) from error
        require(canonical == campaign_root, "qualification_root", "exact canonical absolute host root required")
        expected = validate_record(record, canonical, datetime.now(UTC), required_duration_seconds)
        root_fd = None
        try:
            with blocked_signals():
                root_fd = os.open(canonical, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            observed = observe_filesystem(root_fd)
            require(observed == expected, "filesystem_mismatch", "current filesystem differs from review")
            # Observation can take time: recheck expiry before the first probe write.
            validate_record(record, canonical, datetime.now(UTC), required_duration_seconds)
            result = compatibility_probe(root_fd)
            validate_record(record, canonical, datetime.now(UTC), required_duration_seconds)
            return dict(result, filesystem=observed, qualification_sha256=expected_sha256)
        except OSError as error:
            raise StorageRefusal("qualification_root", str(error)) from error
        finally:
            if root_fd is not None:
                with blocked_signals():
                    try:
                        os.close(root_fd)
                    except OSError as error:
                        raise StorageRefusal("root_cleanup", str(error)) from error


def grant_binding(grant_path: str, model: str, campaign_root: str,
                  duration: int) -> tuple[str, str]:
    """Re-derive the batch binding from digest-covered argv, never ambient opt-in.

    Source/identity gates must precede this call. The trusted grant/host utilities
    are not authenticated against a malicious account controlling those files.
    """
    try:
        grant = json.loads(Path(grant_path).read_bytes(), object_pairs_hook=unique_object)
        require(grant["schema"] == "offshore_dl.stage1_segment_grant"
                and type(grant["schema_version"]) is int and grant["schema_version"] == 1,
                "grant_binding", "unsupported grant")
        lines = grant["sbatch_lines"]
        digest = hashlib.sha256(json.dumps(lines, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        require(digest == grant["sbatch_lines_sha256"], "grant_binding", "argv digest mismatch")
        require(model in grant["models"] and grant["campaign_roots"][model] == campaign_root,
                "grant_binding", "model/root mismatch")
        binding = grant["storage_qualification"][model]
        exact_keys(binding, ("path", "sha256"), "grant_binding")
        path, sha256 = binding["path"], binding["sha256"]
        require(isinstance(path, str) and Path(path).is_absolute() and digest_string(sha256),
                "grant_binding", "pending or malformed storage binding")
        require(duration > 0 and duration <= 86400 and duration % 60 == 0,
                "grant_binding", "walltime must be whole minutes in 60..86400")
        for line in lines[model]:
            args = shlex.split(line)
            exports = [a[len("--export="):] for a in args if a.startswith("--export=")]
            require(len(exports) == 1, "grant_binding", "ambiguous exports")
            items = exports[0].split(",")
            require(items.pop(0) == "ALL", "grant_binding", "unexpected export mode")
            values = unique_object([item.split("=", 1) for item in items])
            expected = {"SEGMENT_GRANT": grant_path, "STORAGE_QUALIFICATION_PATH": path,
                        "STORAGE_QUALIFICATION_SHA256": sha256,
                        "CAMPAIGN_ROOT": campaign_root, "MODEL": model,
                        "SEGMENT_WALLTIME_SECONDS": str(duration)}
            if any(values.get(key) != value for key, value in expected.items()):
                continue
            if any(os.environ.get(key) != value for key, value in values.items()):
                continue
            if "FIRST_UNIT_RESERVE_SECONDS" not in values and "FIRST_UNIT_RESERVE_SECONDS" in os.environ:
                continue
            job_name = os.environ.get("SLURM_JOB_NAME")
            if job_name is not None:
                names = [a[len("--job-name="):] for a in args if a.startswith("--job-name=")]
                if len(names) != 1 or re.fullmatch(re.escape(names[0]).replace(
                        re.escape("{nonce}"), r"[A-Za-z0-9-]+"), job_name) is None:
                    continue
            return path, sha256
        raise StorageRefusal("grant_binding", "batch exports differ from granted argv")
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise StorageRefusal("grant_binding", str(error)) from error


class RefusalParser(argparse.ArgumentParser):
    def exit(self, status=0, message=None):
        # Even --help must not produce the executable success exit code.
        raise StorageRefusal("arguments", message or "no storage verification performed")

    def error(self, message):
        raise StorageRefusal("arguments", message)


def main(argv=None):
    parser = RefusalParser(description=__doc__)
    parser.add_argument("--campaign-root", required=True)
    parser.add_argument("--qualification")
    parser.add_argument("--expected-sha256")
    parser.add_argument("--required-duration-seconds", type=int, default=0)
    parser.add_argument("--grant")
    parser.add_argument("--model")
    try:
        args = parser.parse_args(argv)
        if args.grant:
            require(args.model and not args.qualification and not args.expected_sha256,
                    "arguments", "grant mode derives qualification; explicit override forbidden")
            qualification, expected_sha256 = grant_binding(
                args.grant, args.model, args.campaign_root, args.required_duration_seconds)
        else:
            require(args.qualification and args.expected_sha256 and not args.model,
                    "arguments", "qualification path/hash required")
            qualification, expected_sha256 = args.qualification, args.expected_sha256
        result = qualify(args.campaign_root, qualification, expected_sha256, args.required_duration_seconds)
    except StorageRefusal as error:
        print("STORAGE_QUALIFICATION=refused")
        print(json.dumps({"reason": error.code, "detail": str(error)}, sort_keys=True))
        return 4
    print("STORAGE_QUALIFICATION=passed")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
