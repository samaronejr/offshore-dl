from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/forecasting_sd2_direct_launch"
COLLECT = LAUNCH / "collect_forecasting_receipts.sh"
WATCH = LAUNCH / "watch_campaign.sh"
SLOTS = LAUNCH / "watch_slots.sh"

SACCT_ROW = "123_0|123_0|fsd2-test-s1|COMPLETED|0:0|1682|2026-09-14T01:00:00|2026-09-14T01:28:02|sdumont2nd2035|1000|cpu=8,gres/gpu=1\n"

# Scripted ssh double. Behaviour is driven by files under FAKE_SSH_DIR:
#   ssh.fail        - next invocation exits 255 (transport failure), one-shot
#   <name>.out      - static stdout for a command
#   <name>.seq/<n>  - stdout consumed in order, the last file repeating
# `test -e <path>` commands are evaluated against FAKE_SSH_REMOTE/<path>,
# which mirrors the remote filesystem the rsync prefix points at.
FAKE_SSH = r"""#!/usr/bin/env bash
set -u
dir=${FAKE_SSH_DIR:?}
remote=${FAKE_SSH_REMOTE:?}
if [[ -f $dir/ssh.fail ]]; then
  rm -f "$dir/ssh.fail"
  exit 255
fi
cmd=${!#}
serve() {
  local name=$1 seq="$dir/$1.seq" idx=0 file
  if [[ -d $seq ]]; then
    [[ -f $seq/idx ]] && idx=$(cat "$seq/idx")
    file="$seq/$idx"
    if [[ ! -f $file ]]; then
      file="$seq/$(ls -v "$seq" | grep -v '^idx$' | tail -1)"
    fi
    cat "$file"
    printf '%s' $((idx + 1)) >"$seq/idx"
  elif [[ -f $dir/$name.out ]]; then
    cat "$dir/$name.out"
  else
    exit 1
  fi
}
case $cmd in
  *"JobIDRaw,JobID,JobName,State"*) serve sacct ;;
  *"JobID,State"*) serve sacct ;;
  *squeue*) serve squeue ;;
  "test -e "*) eval "test -e $remote${cmd#test -e }" ;;
  *) printf 'fake-ssh: unhandled command %s\n' "$cmd" >&2; exit 2 ;;
esac
"""

REMOTE_ROOT = "/scratch/hubdigital_coppe/samarone.lima/fsd2-test"


def _fake_ssh(tmp_path: Path, remote: Path) -> Path:
    fake_dir = tmp_path / "fake-ssh"
    fake_dir.mkdir()
    script = fake_dir / "ssh"
    script.write_text(FAKE_SSH, encoding="utf-8")
    script.chmod(0o755)
    return script


def _env(fake_dir: Path, remote: Path, script: Path, **extra: str) -> dict[str, str]:
    env = {
        **os.environ,
        "FSD2_SSH": str(script),
        "FSD2_RSYNC_PREFIX": str(remote),
        "FSD2_WATCH_INTERVAL": "0",
        "FAKE_SSH_DIR": str(fake_dir),
        "FAKE_SSH_REMOTE": str(remote),
    }
    env.update(extra)
    return env


def _remote(remote: Path, *parts: str) -> Path:
    base = remote / REMOTE_ROOT.lstrip("/")
    return base.joinpath(*parts)


def _populate_remote(remote: Path, *, go_file: bool = True, staging: bool = True) -> None:
    root = _remote(remote)
    for directory in ("receipts", "submissions", "logs", "results/cell-00/attempt-1"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    (root / "receipts/cell-00.attempt-1.json").write_text('{"disposition":"artifact_ready"}', encoding="utf-8")
    (root / "receipts/cell-00.attempt-1.d").mkdir()
    (root / "receipts/cell-00.attempt-1.d/producer.log").write_text("producer ok\n", encoding="utf-8")
    (root / "submissions/fsd2-test-s1.intent.json").write_text('{"kind":"intent"}', encoding="utf-8")
    (root / "submissions/fsd2-test-s1.sbatch.stdout").write_text("123\n", encoding="utf-8")
    (root / "logs/fsd2-test-s1-123_0.out").write_text("slurm out\n", encoding="utf-8")
    (root / "results/cell-00/attempt-1/artifact.json").write_text('{"status":"ok"}', encoding="utf-8")
    (root / "results/cell-00/attempt-1/intermediate.bin").write_bytes(b"\x00\x01")
    (root / "campaign.json").write_text('{"schema":"fsd2-campaign-v1"}', encoding="utf-8")
    (root / "manifest.json").write_text('{"cells":[]}', encoding="utf-8")
    (root / "submissions.jsonl").write_text('{"kind":"intent","stage":"s1"}\n{"kind":"submitted","stage":"s1"}\n', encoding="utf-8")
    if go_file:
        (root / "GO-stage-2.json").write_text('{"decision":"GO"}', encoding="utf-8")
    if staging:
        (root / "staging-receipt.json").write_text('{"schema":"fsd2-staging-v1"}', encoding="utf-8")


def _sacct_seq(fake_dir: Path, *states_per_poll: str) -> None:
    seq = fake_dir / "sacct.seq"
    seq.mkdir()
    for index, states in enumerate(states_per_poll):
        rows = "".join(f"123_{task}|{state}\n" for task, state in enumerate(states.split()))
        (seq / str(index)).write_text(rows, encoding="utf-8")


def _squeue_seq(fake_dir: Path, *queued_counts: int) -> None:
    seq = fake_dir / "squeue.seq"
    seq.mkdir()
    for index, count in enumerate(queued_counts):
        (seq / str(index)).write_text("".join(f"60{i:04d}\n" for i in range(count)), encoding="utf-8")


def _fetch_listing(evid: Path) -> dict[Path, str]:
    fetch = sorted(evid.glob("fetch-*.sha256"))
    assert fetch, "no fetch-<utc>.sha256 written"
    listed: dict[Path, str] = {}
    for line in fetch[-1].read_text(encoding="utf-8").splitlines():
        listed[Path(line[66:])] = line[:64]
    return listed


def _run(argv: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, env=env, check=False, capture_output=True, text=True, timeout=60)


class TestCollectWatch:
    def test_collect_fetches_accounting_directories_and_files(self, tmp_path: Path) -> None:
        # Given: a remote root holding every collectable source.
        remote = tmp_path / "remote"
        _populate_remote(remote)
        fake_dir = tmp_path / "fake-ssh"
        script = _fake_ssh(tmp_path, remote)
        (fake_dir / "sacct.out").write_text(SACCT_ROW, encoding="utf-8")
        evid = tmp_path / "evid"
        env = _env(fake_dir, remote, script)

        # When: the collector runs against it.
        result = _run(["bash", str(COLLECT), str(evid), REMOTE_ROOT, "s1", "123"], env)

        # Then: accounting, all four directories, and all five single files land.
        assert result.returncode == 0, result.stderr
        assert "COLLECT=passed" in result.stdout
        assert "ABSENT" not in result.stdout
        assert (evid / "accounting/s1.sacct.txt").read_text(encoding="utf-8") == SACCT_ROW
        assert (evid / "accounting/s1.sacct.meta").read_text(encoding="utf-8").strip()
        assert (evid / "receipts/cell-00.attempt-1.json").is_file()
        assert (evid / "receipts/cell-00.attempt-1.d/producer.log").is_file()
        assert (evid / "submissions/fsd2-test-s1.sbatch.stdout").is_file()
        assert (evid / "logs/fsd2-test-s1-123_0.out").is_file()
        assert (evid / "results/cell-00/attempt-1/artifact.json").is_file()
        assert not (evid / "results/cell-00/attempt-1/intermediate.bin").exists()
        for name in ("GO-stage-2.json", "staging-receipt.json", "campaign.json", "manifest.json", "submissions.jsonl"):
            assert (evid / name).is_file(), name
        assert (evid / ".last-fetch").is_file()

        # And: the fetch list names every fetched file with its real sha256.
        listed = _fetch_listing(evid)
        expected = {
            path
            for path in evid.rglob("*")
            if path.is_file() and not path.name.startswith("fetch-") and path.name != ".last-fetch"
        }
        assert set(listed) == expected
        for path, digest in listed.items():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest

    def test_collect_first_fetch_logs_absent_and_fails_on_transport_error(self, tmp_path: Path) -> None:
        # Given: a fresh EVID and a remote without GO files or a staging receipt.
        remote = tmp_path / "remote"
        _populate_remote(remote, go_file=False, staging=False)
        fake_dir = tmp_path / "fake-ssh"
        script = _fake_ssh(tmp_path, remote)
        (fake_dir / "sacct.out").write_text(SACCT_ROW, encoding="utf-8")
        evid = tmp_path / "evid"
        env = _env(fake_dir, remote, script)

        # When: the first collection runs.
        result = _run(["bash", str(COLLECT), str(evid), REMOTE_ROOT, "s1", "123"], env)

        # Then: the absent sources are logged, never silently treated as collected.
        assert result.returncode == 0, result.stderr
        assert "ABSENT:GO-*.json" in result.stdout
        assert "ABSENT:staging-receipt.json" in result.stdout
        assert not (evid / "staging-receipt.json").exists()
        assert not list(evid.glob("GO-*.json"))
        assert (evid / ".last-fetch").is_file()
        listed = _fetch_listing(evid)
        assert evid / "accounting/s1.sacct.txt" in listed
        assert evid / "submissions.jsonl" in listed

        # When: the ssh transport fails outright.
        (fake_dir / "ssh.fail").write_text("1", encoding="utf-8")
        failed = _run(["bash", str(COLLECT), str(evid), REMOTE_ROOT, "s1", "123"], env)

        # Then: the failure propagates non-zero instead of logging ABSENT.
        assert failed.returncode != 0
        assert not list((evid / "accounting").glob("*.tmp.*"))

    def test_collect_is_idempotent_and_never_touches_journal_local(self, tmp_path: Path) -> None:
        # Given: a local-only journal annotation seeded before any collection.
        remote = tmp_path / "remote"
        _populate_remote(remote)
        fake_dir = tmp_path / "fake-ssh"
        script = _fake_ssh(tmp_path, remote)
        (fake_dir / "sacct.out").write_text(SACCT_ROW, encoding="utf-8")
        evid = tmp_path / "evid"
        evid.mkdir()
        journal_local = evid / "journal-local.jsonl"
        row = json.dumps(
            {"kind": "journal_discovered", "campaign": "fsd2-test", "stage": "unknown", "job_name": "fsd2-test-s1", "job_id": "123", "utc": "2026-09-14T00:00:00Z"},
            sort_keys=True,
            separators=(",", ":"),
        )
        journal_local.write_text(row + "\n", encoding="utf-8")
        env = _env(fake_dir, remote, script)
        argv = ["bash", str(COLLECT), str(evid), REMOTE_ROOT, "s1", "123"]

        # When: the collector runs twice.
        first = _run(argv, env)
        second = _run(argv, env)

        # Then: both succeed, the local annotation is byte-identical, and the
        # fetched journal equals the remote one.
        assert first.returncode == 0, first.stderr
        assert second.returncode == 0, second.stderr
        assert journal_local.read_bytes() == (row + "\n").encode()
        assert (evid / "submissions.jsonl").read_bytes() == _remote(remote, "submissions.jsonl").read_bytes()

    def test_watch_campaign_prints_state_changes_then_terminal(self, tmp_path: Path) -> None:
        # Given: sacct answers PENDING, then RUNNING, then all COMPLETED.
        remote = tmp_path / "remote"
        remote.mkdir()
        fake_dir = tmp_path / "fake-ssh"
        script = _fake_ssh(tmp_path, remote)
        _sacct_seq(fake_dir, "PENDING PENDING", "RUNNING PENDING", "COMPLETED COMPLETED")
        env = _env(fake_dir, remote, script)

        # When: the watcher polls to completion.
        result = _run(["bash", str(WATCH), "123"], env)

        # Then: two state lines (one per change) precede the terminal line.
        assert result.returncode == 0, result.stderr
        lines = result.stdout.splitlines()
        assert lines == [
            "FSD2_STATE job=123 pending=2 running=0 terminal=0",
            "FSD2_STATE job=123 pending=1 running=1 terminal=0",
            "FSD2_TERMINAL job=123",
        ]

    def test_watch_campaign_reports_unavailable_and_continues(self, tmp_path: Path) -> None:
        # Given: the first ssh poll fails at the transport level.
        remote = tmp_path / "remote"
        remote.mkdir()
        fake_dir = tmp_path / "fake-ssh"
        script = _fake_ssh(tmp_path, remote)
        (fake_dir / "ssh.fail").write_text("1", encoding="utf-8")
        _sacct_seq(fake_dir, "PENDING PENDING", "COMPLETED COMPLETED")
        env = _env(fake_dir, remote, script)

        # When: the watcher runs.
        result = _run(["bash", str(WATCH), "123"], env)

        # Then: the failure is reported and the loop still reaches terminal.
        assert result.returncode == 0, result.stderr
        lines = result.stdout.splitlines()
        assert lines[0] == "FSD2_WATCH_UNAVAILABLE job=123 rc=255"
        assert "FSD2_STATE job=123 pending=2 running=0 terminal=0" in lines
        assert lines[-1] == "FSD2_TERMINAL job=123"

    def test_watch_slots_reports_free_then_ready(self, tmp_path: Path) -> None:
        # Given: 20 queued jobs, then 14 (16 free slots against the cap of 30).
        remote = tmp_path / "remote"
        remote.mkdir()
        fake_dir = tmp_path / "fake-ssh"
        script = _fake_ssh(tmp_path, remote)
        _squeue_seq(fake_dir, 20, 14)
        env = _env(fake_dir, remote, script)

        # When: the slot watcher needs 14 free slots.
        result = _run(["bash", str(SLOTS), "14"], env)

        # Then: the first poll reports free=10, the second fires READY.
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [
            "FSD2_SLOTS free=10",
            "FSD2_SLOTS_READY need=14 free=16",
        ]
