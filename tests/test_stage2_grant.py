"""Stage-2 CPU-lane grant: template, refusals, renderer and submitter.

Every scheduler executable is a fixture; the submitter never reaches a real
``sbatch``. The renderer and the submit path share one argv construction, so
the rendered line is asserted byte-identical to the granted line the submit
path reproduces.
"""
from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from tests.stage2_grant_support import (
    ROOT,
    SUBMIT,
    TEMPLATE,
    VARIANTS,
    argv_log,
    make_env,
    make_grant,
    make_result,
    render_line,
)


def run_submit(env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SUBMIT), *args],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )


def test_bash_n() -> None:
    result = subprocess.run(
        ["bash", "-n", str(SUBMIT)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_template_parses() -> None:
    template = json.loads(TEMPLATE.read_text())
    assert template["schema"] == "offshore_dl.stage2_fixed_grant"
    assert template["schema_version"] == 1
    assert template["variants"] == VARIANTS
    assert template["max_concurrent_jobs"] == 4
    for key in ("campaign_ids", "results_root", "feature_cache_keys", "sbatch_lines"):
        assert set(template[key]) == set(VARIANTS)
    assert set(template["config_sha256"]["data"]) == set(VARIANTS)
    assert set(template["config_sha256"]["model"]) == set(VARIANTS)


def test_filled_grant_validates_offline(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    grant_path, _ = make_grant(tmp_path, env)
    result = run_submit(env, "--validate-grant", str(grant_path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "GRANT_GATE=passed"
    # Offline validation never queries or submits to a scheduler.
    assert not Path(env["FAKE_ARGV_LOG"]).exists()


def test_typed_loader_preserves_raw_extension_fields(tmp_path: Path) -> None:
    from scripts.lib.stage2_grant import load_grant, validate_grant

    env = make_env(tmp_path)
    grant_path, _ = make_grant(tmp_path, env)
    raw = json.loads(grant_path.read_text())
    raw["owner_extension"] = {"notes": ["retain", 42], "active": False}
    raw["source"]["extra_provenance"] = ["preserve", None]
    original_digest = raw["sbatch_lines_sha256"]
    grant_path.write_text(json.dumps(raw))

    loaded = load_grant(str(grant_path))

    assert loaded == raw
    assert validate_grant(raw) is raw
    assert loaded["sbatch_lines_sha256"] == original_digest
    assert not Path(env["FAKE_ARGV_LOG"]).exists()


@pytest.mark.parametrize(
    "case, code",
    [
        ("placeholder", "grant_placeholder"),
        ("expired", "grant_expired"),
        ("digest", "sbatch_lines_digest"),
        ("stage1_model", "grant_variant"),
        ("gpu_campaign", "grant_variant"),
        ("concurrency_zero", "grant_concurrency"),
        ("concurrency_nine", "grant_concurrency"),
        ("scalar_cache_key", "grant_cache_keys"),
        ("missing_cache_variant", "grant_cache_keys"),
        ("hours_per_variant", "grant_hours"),
        ("hours_total", "grant_hours"),
        ("bad_line", "grant_sbatch_line"),
        ("missing_variant_line", "grant_sbatch_line"),
    ],
)
def test_grant_refusal_matrix(tmp_path: Path, case: str, code: str) -> None:
    env = make_env(tmp_path)
    grant_path, _ = make_grant(tmp_path, env)
    grant = json.loads(grant_path.read_text())
    if case == "placeholder":
        grant["owner_statement_verbatim"] = "<OWNER_STATEMENT_VERBATIM>"
    elif case == "expired":
        now = datetime.now(UTC)
        grant["issued_utc"] = (now - timedelta(days=2)).isoformat()
        grant["expires_utc"] = (now - timedelta(days=1)).isoformat()
    elif case == "digest":
        grant["sbatch_lines_sha256"] = "0" * 64
    elif case == "stage1_model":
        grant["variants"] = ["deeponet"]
    elif case == "gpu_campaign":
        grant["variants"] = ["stage2_convtran"]
    elif case == "concurrency_zero":
        grant["max_concurrent_jobs"] = 0
    elif case == "concurrency_nine":
        grant["max_concurrent_jobs"] = 9
    elif case == "scalar_cache_key":
        grant["feature_cache_key"] = grant["feature_cache_keys"]["wavelet_rf"]
        del grant["feature_cache_keys"]
    elif case == "missing_cache_variant":
        del grant["feature_cache_keys"]["window1440_rf"]
    elif case == "hours_per_variant":
        grant["max_hours_per_variant"] = 11
    elif case == "hours_total":
        grant["max_hours_total"] = 40
    elif case == "bad_line":
        line = grant["sbatch_lines"]["wavelet_rf"][0]
        grant["sbatch_lines"]["wavelet_rf"] = [line.replace("--parsable", "--parsable --time=01:00:00")]
        grant["sbatch_lines_sha256"] = hashlib.sha256(
            json.dumps(grant["sbatch_lines"], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    elif case == "missing_variant_line":
        del grant["sbatch_lines"]["physics_rf"]
        grant["sbatch_lines_sha256"] = hashlib.sha256(
            json.dumps(grant["sbatch_lines"], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    grant_path.write_text(json.dumps(grant))
    result = run_submit(env, "--validate-grant", str(grant_path))
    assert result.returncode == 4, result.stdout + result.stderr
    assert result.stderr.startswith(f"REFUSED={code}"), result.stderr
    assert not Path(env["FAKE_ARGV_LOG"]).exists()


def test_render_matches_submit_path_byte_identical(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    grant_path, grant = make_grant(tmp_path, env)
    variant = "wavelet_rf"
    root = grant["results_root"][variant]
    result = run_submit(
        env,
        "--grant",
        str(grant_path),
        "--results-root",
        root,
        "--variant",
        variant,
        "--action",
        "start",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    calls = argv_log(env, "sbatch")
    assert len(calls) == 1
    granted = grant["sbatch_lines"][variant][0]
    # The renderer's output is the granted line verbatim.
    assert render_line(env, grant_path, variant) == granted
    nonce = next(
        arg.split("s2cpu-wavelet_rf-", 1)[1]
        for arg in calls[0]
        if arg.startswith("--job-name=")
    )
    # The submit path's constructed argv equals the granted line token-for-
    # token after {nonce} substitution - the same comparison it enforces.
    assert shlex.split(granted.replace("{nonce}", nonce)) == ["sbatch", *calls[0]]


def test_render_performs_no_scheduler_or_results_writes(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    grant_path, grant = make_grant(tmp_path, env)
    variant = "physics_rf"
    root = Path(grant["results_root"][variant])
    sentinel = root / "keep.txt"
    sentinel.write_text("untouched")
    before = {str(p): p.stat().st_mtime_ns for p in root.rglob("*")}
    before[str(root)] = root.stat().st_mtime_ns
    rendered = render_line(env, grant_path, variant)
    assert rendered.startswith("sbatch ")
    assert "{nonce}" in rendered
    after = {str(p): p.stat().st_mtime_ns for p in root.rglob("*")}
    after[str(root)] = root.stat().st_mtime_ns
    assert before == after
    assert not Path(env["FAKE_ARGV_LOG"]).exists()


def test_render_digest_matches_fixture(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    grant_path, grant = make_grant(tmp_path, env)
    lines = {variant: [render_line(env, grant_path, variant)] for variant in VARIANTS}
    digest = hashlib.sha256(
        json.dumps(lines, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert digest == grant["sbatch_lines_sha256"]


def test_submit_refusals_never_submit(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    grant_path, grant = make_grant(tmp_path, env)
    variant = "wavelet_rf"
    root = Path(grant["results_root"][variant])

    # A completed result root refuses before any scheduler query.
    make_result(tmp_path, grant, variant)
    result = run_submit(
        env, "--grant", str(grant_path), "--results-root", str(root),
        "--variant", variant, "--action", "start",
    )
    assert result.returncode == 4
    assert result.stderr.startswith("REFUSED=result_complete"), result.stderr
    assert not Path(env["FAKE_ARGV_LOG"]).exists()

    # A scheduler query failure is UNKNOWN and refuses.
    (root / "result.json").unlink()
    (root / "receipt.json").unlink()
    (root / "STATE.json").unlink()
    env_fail = {**env, "FAKE_QUERY_FAIL": "squeue"}
    result = run_submit(
        env_fail, "--grant", str(grant_path), "--results-root", str(root),
        "--variant", variant, "--action", "start",
    )
    assert result.returncode == 4
    assert "UNKNOWN_squeue" in result.stderr
    assert not argv_log(env_fail, "sbatch")

    # A one-character difference between constructed and granted argv refuses.
    env_moved = {**env, "PROJECT": env["PROJECT"] + "x"}
    result = run_submit(
        env_moved, "--grant", str(grant_path), "--results-root", str(root),
        "--variant", variant, "--action", "start",
    )
    assert result.returncode == 4
    assert "REFUSED=sbatch_line_mismatch" in result.stderr, result.stderr
    assert not argv_log(env_moved, "sbatch")

    # At the concurrency ceiling the lane refuses.
    env_full = {
        **env,
        "FAKE_QUEUE": "\n".join(
            f"{100 + i} RUNNING stage2cpu:other-{i}" for i in range(4)
        ),
    }
    result = run_submit(
        env_full, "--grant", str(grant_path), "--results-root", str(root),
        "--variant", variant, "--action", "start",
    )
    assert result.returncode == 4
    assert result.stderr.startswith("REFUSED=concurrent_job_limit"), result.stderr
    assert not argv_log(env_full, "sbatch")

    # The same campaign already queued refuses.
    env_same = {**env, "FAKE_QUEUE": f"7 PENDING stage2cpu:{grant['campaign_ids'][variant]}"}
    result = run_submit(
        env_same, "--grant", str(grant_path), "--results-root", str(root),
        "--variant", variant, "--action", "start",
    )
    assert result.returncode == 4
    assert result.stderr.startswith("REFUSED=job_already_queued"), result.stderr
    assert not argv_log(env_same, "sbatch")


def test_submit_records_journal_and_status(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    grant_path, grant = make_grant(tmp_path, env)
    variant = "window360_rf"
    root = Path(grant["results_root"][variant])
    result = run_submit(
        env, "--grant", str(grant_path), "--results-root", str(root),
        "--variant", variant, "--action", "start",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "JOB_SUBMITTED=local-stage2-window360_rf:4242"
    records = [
        json.loads(line)
        for line in (root / "submissions.jsonl").read_text().splitlines()
    ]
    assert [row["kind"] for row in records] == ["intent", "submitted"]
    assert records[1]["job_id"] == "4242"
    status = run_submit(
        env, "--grant", str(grant_path), "--results-root", str(root),
        "--variant", variant, "--action", "status",
    )
    assert status.returncode == 0, status.stdout + status.stderr
    assert argv_log(env, "sacct")[-1][3] == "4242"
    # One submission per grant: a second start refuses without a new grant.
    again = run_submit(
        env, "--grant", str(grant_path), "--results-root", str(root),
        "--variant", variant, "--action", "start",
    )
    assert again.returncode == 4
    assert "REFUSED=already_submitted" in again.stderr
    assert len(argv_log(env, "sbatch")) == 1


def test_expired_grant_still_allows_status(tmp_path: Path) -> None:
    env = make_env(tmp_path)
    grant_path, grant = make_grant(tmp_path, env)
    variant = "window1440_rf"
    root = Path(grant["results_root"][variant])
    now = datetime.now(UTC)
    grant["issued_utc"] = (now - timedelta(days=2)).isoformat()
    grant["expires_utc"] = (now - timedelta(days=1)).isoformat()
    grant_path.write_text(json.dumps(grant))
    refused = run_submit(
        env, "--grant", str(grant_path), "--results-root", str(root),
        "--variant", variant, "--action", "start",
    )
    assert refused.returncode == 4
    assert refused.stderr.startswith("REFUSED=grant_expired")
    status = run_submit(
        env, "--grant", str(grant_path), "--results-root", str(root),
        "--variant", variant, "--action", "status",
    )
    assert status.returncode == 0, status.stdout + status.stderr
