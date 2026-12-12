"""CPU batch gates through a local container adapter; never Slurm allocations."""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from offshore_dl.data import feature_cache
from scripts.lib import stage2_grant
from tests.stage2_grant_support import (
    PYTHON,
    ROOT,
    argv_log,
    make_env,
    make_grant,
    render_line,
)
from tests.test_stage2_grant import run_submit

BATCH = ROOT / "scripts/slurm_3w_stage2_cpu.sh"
DIRECTIVES = [
    "--account=hubdigital_coppe", "--partition=lncc-cpu_amd", "--nodes=1",
    "--ntasks=1", "--cpus-per-task=48", "--mem=120000M", "--time=12:00:00",
    "--no-requeue", "--open-mode=append",
]


def test_directives_bound_to_granted_argv(tmp_path: Path) -> None:
    text = BATCH.read_text()
    directives = [line.removeprefix("#SBATCH ") for line in text.splitlines()
                  if line.startswith("#SBATCH ")]
    assert directives == DIRECTIVES
    assert not any(word in text for word in ("exclusive", "gres", "gpus"))
    env = make_env(tmp_path)
    _, raw_grant = make_grant(tmp_path, env)
    grant = stage2_grant.validate_grant(raw_grant)
    argv = shlex.split(grant["sbatch_lines"]["wavelet_rf"][0])
    assert argv[2:2 + len(directives)] == directives
    for script in (BATCH, ROOT / "scripts/submit_3w_stage2.sh"):
        result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr


@pytest.fixture
def lane(tmp_path: Path, monkeypatch):
    env = make_env(tmp_path)
    project = Path(env["PROJECT"])
    for directory in ("scripts", "src", "configs"):
        shutil.copytree(ROOT / directory, project / directory,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (project / ".gitignore").write_text("data/\n__pycache__/\nresults/\n")
    # Synthetic independent groups, ten classes; no real-data evidence claimed.
    labels = np.tile(np.arange(10, dtype=np.int64), 12)
    features = np.random.default_rng(42).normal(size=(len(labels), 2, 3)).astype(np.float32)
    features[:, 0, 0] = labels
    metadata = tuple({"instance_id": f"group-{i}"} for i in range(len(labels)))
    arrays = feature_cache.FeatureCacheArrays("wavelet", None, features, labels, metadata)
    key_inputs = {"dataset_config_sha256": "1" * 64, "source_tree": "2" * 64,
                  "software_identity": "3" * 64, "feature_variant": "wavelet", "instance_limit": None}
    with monkeypatch.context() as patch:
        patch.setattr(feature_cache, "cache_key_inputs", lambda *a, **kw: key_inputs)
        patch.setattr(feature_cache, "compute_variant_arrays", lambda *a, **kw: arrays)
        built = feature_cache.build_cache("wavelet", env["FEATURE_CACHE"])
    np.save(project / "fixture-features.npy", features)
    np.save(project / "fixture-labels.npy", labels)
    (project / "fixture-metadata.json").write_text(json.dumps(metadata))
    runner = project / "scripts/run_production_3w_features.py"
    text = runner.read_text()
    # Fake the dataset only, not authorization, verification, splitting, RF,
    # metrics or publication. Cap local RF workers at two on this workstation.
    injection = '''
    import os
    from offshore_dl.data import feature_cache as _cache
    def _fixture_compute(feature):
        Path(os.environ["FAKE_SCIENCE_SENTINEL"] + ".recomputed").touch()
        return _cache.FeatureCacheArrays(feature, None, np.load("fixture-features.npy"),
            np.load("fixture-labels.npy"), tuple(json.loads(Path("fixture-metadata.json").read_text())))
    _cache.compute_variant_arrays = _fixture_compute
    _real_kwargs = _configured_random_forest
    def _bounded_kwargs(arch):
        assert arch["n_jobs"] == 48
        kwargs = _real_kwargs(arch)
        assert kwargs["n_jobs"] == 48
        kwargs["n_jobs"] = 2
        return kwargs
    _configured_random_forest = _bounded_kwargs
    Path(os.environ["FAKE_SCIENCE_SENTINEL"]).touch()
'''
    assert 'if __name__ == "__main__":' in text
    runner.write_text(text.replace('if __name__ == "__main__":', 'if __name__ == "__main__":' + injection))
    dataset = tmp_path / ("d" * 64)
    Path(env["DATASET"]).rename(dataset)
    env["DATASET"] = str(dataset)
    (dataset / "fixture.parquet").write_bytes(b"synthetic dataset identity only")
    (project / "data/processed").mkdir(parents=True)
    (project / "data/processed/3w").symlink_to(dataset, target_is_directory=True)
    for args in (["init", "-q"], ["add", "."],
                 ["-c", "user.name=Fixture", "-c", "user.email=fixture@local", "commit", "-qm", "synthetic source"]):
        subprocess.run(["git", "-C", str(project), *args], check=True, capture_output=True)
    grant_path, raw_grant = make_grant(tmp_path, env)
    grant = stage2_grant.validate_grant(raw_grant)
    variant = "wavelet_rf"
    grant["variants"] = [variant]
    for name in ("campaign_ids", "results_root", "feature_cache_keys", "sbatch_lines"):
        grant[name] = {variant: grant[name][variant]}
    grant["config_sha256"]["data"] = {variant: hashlib.sha256((project / "configs/data/3w_wavelet.yaml").read_bytes()).hexdigest()}
    grant["config_sha256"]["model"] = {variant: hashlib.sha256((project / "configs/models/random_forest.yaml").read_bytes()).hexdigest()}
    grant["config_sha256"]["base"] = hashlib.sha256((project / "configs/base.yaml").read_bytes()).hexdigest()
    grant["source"] = {key: subprocess.check_output(["git", "-C", str(project), "rev-parse", ref], text=True).strip()
                       for key, ref in (("commit", "HEAD"), ("tree", "HEAD^{tree}"))}
    grant["sif_sha256"] = hashlib.sha256(Path(env["SIF"]).read_bytes()).hexdigest()
    manifest = subprocess.check_output(["bash", "-c", "find . -type f | LC_ALL=C sort | xargs -d '\\n' sha256sum | sha256sum"], cwd=dataset, text=True)
    grant["dataset_manifest_sha256"] = manifest.split()[0]
    grant["feature_cache_keys"][variant] = built.key
    grant["storage_cap_bytes_per_root"] = 10_000_000
    grant_path.write_text(json.dumps(grant))
    grant["sbatch_lines"] = {variant: [render_line(env, grant_path, variant)]}
    grant["sbatch_lines_sha256"] = stage2_grant.sbatch_lines_digest(grant["sbatch_lines"])
    grant_path.write_text(json.dumps(grant))
    exports = next(a for a in shlex.split(grant["sbatch_lines"][variant][0]) if a.startswith("--export="))
    env.update(dict(p.split("=", 1) for p in exports.split(",")[1:]))
    env.update(SLURM_JOB_ID="4242", SLURM_CPUS_PER_TASK="48", SLURM_JOB_PARTITION="lncc-cpu_amd",
               FAKE_SCIENCE_SENTINEL=str(tmp_path / "science"))
    fake = tmp_path / "bin/singularity"
    fake.write_text("#!/usr/bin/env bash\nexec " + shlex.join([PYTHON, str(ROOT / "tests/stage2_cpu_container_fake.py")]) + ' "$@"\n')
    fake.chmod(0o700)
    for path in project.rglob("*"):
        if path.is_file() and not path.is_symlink():
            path.chmod(path.stat().st_mode & ~0o222)
    yield env, grant_path, grant, built, project


def test_spooled_batch_script_resolves_checkout_from_project(lane, tmp_path):
    """sbatch COPIES the batch script into the node spool dir.

    Slurm runs `/var/spool/slurmd/job<N>/slurm_script`, so BASH_SOURCE resolves
    there and the sibling `scripts/lib` and `../src` do not exist. Every test
    invoked the script from its real path, so this was invisible until four real
    allocations died at the `source` line. The script must fall back to the
    deployed checkout named by PROJECT.
    """
    env, _grant_path, _grant, _built, _project = lane
    spool = tmp_path / "spool" / "job424242"
    spool.mkdir(parents=True)
    shutil.copy(BATCH, spool / "slurm_script")
    result = subprocess.run(["bash", str(spool / "slurm_script")], env=env, cwd=ROOT,
                            text=True, capture_output=True, timeout=120, check=False)
    assert "stage1_segment_gates.sh: No such file or directory" not in result.stderr
    assert "unresolvable_checkout_dir" not in result.stderr


def test_spooled_batch_script_refuses_without_project(lane, tmp_path):
    """The fallback must fail closed, never guess a checkout."""
    env, _grant_path, _grant, _built, _project = lane
    stripped = {k: v for k, v in env.items() if k != "PROJECT"}
    spool = tmp_path / "spool2" / "job424243"
    spool.mkdir(parents=True)
    shutil.copy(BATCH, spool / "slurm_script")
    result = subprocess.run(["bash", str(spool / "slurm_script")], env=stripped, cwd=ROOT,
                            text=True, capture_output=True, timeout=120, check=False)
    assert result.returncode == 4
    assert "REFUSED=" in result.stderr


def batch(env):
    result = subprocess.run(["bash", str(BATCH)], env=env, cwd=ROOT, text=True,
                            capture_output=True, timeout=120, check=False)
    # JUnit captures raw batch gate/science output for independent review.
    print(result.stdout)
    print(result.stderr)
    return result


@pytest.mark.parametrize("case,code", [
    ("sif", "SIF_IDENTITY_GATE=failed"),
    ("dataset", "DATASET_IDENTITY_GATE=failed"),
    ("fingerprint", "DATASET_IDENTITY_GATE=failed"),
    ("repository", "REFUSED=repository_identity"),
    ("corrupted_index", "REFUSED=repository_identity"),
    ("allocation", "REFUSED=cpu_allocation"),
    ("writable_source", "SOURCE_READONLY_GATE=failed"),
    ("config", "REFUSED=config_identity"),
    ("python39", "REFUSED=python_version"),
    ("cache_key", "REFUSED=FeatureCacheAuthorizationError"),
    ("latest", "REFUSED=fixed_root_not_fresh"),
    ("storage", "REFUSED=storage_qualification"),
    ("grant_pin", "REFUSED=runtime_grant_mismatch"),
])
def test_tamper_refuses_before_science(lane, case, code):
    env, grant_path, grant, built, project = lane
    if case == "sif":
        Path(env["SIF"]).write_bytes(b"flipped")
    elif case == "dataset":
        (Path(env["DATASET"]) / "fixture.parquet").write_bytes(b"changed fingerprint content")
    elif case == "fingerprint":
        moved = Path(env["DATASET"]).with_name("e" * 64)
        Path(env["DATASET"]).rename(moved)
        env["DATASET"] = str(moved)
        grant["sbatch_lines"]["wavelet_rf"][0] = grant["sbatch_lines"]["wavelet_rf"][0].replace("d" * 64, "e" * 64, 1)
        grant["sbatch_lines_sha256"] = stage2_grant.sbatch_lines_digest(grant["sbatch_lines"])
        grant_path.write_text(json.dumps(grant))
    elif case == "repository":
        changed = project / "scripts/README.md"
        changed.chmod(0o644)
        changed.write_text(changed.read_text() + "\nchanged\n")
        changed.chmod(0o444)
    elif case == "corrupted_index":
        # Real Git failure, not a mocked clean/dirty response. HEAD and tree
        # still resolve, but status cannot authenticate the modified source.
        changed = project / "scripts/run_production_3w_features.py"
        changed.chmod(0o644)
        changed.write_text(changed.read_text() + "\n# uncommitted source modification\n")
        changed.chmod(0o444)
        index = project / ".git/index"
        index.chmod(0o644)
        index.write_bytes(b"corrupted index")
        index.chmod(0o444)
        probe = subprocess.run(
            ["git", "-C", str(project), "status", "--porcelain=v1", "--untracked-files=normal"],
            text=True, capture_output=True, timeout=10, check=False,
        )
        print(json.dumps({"git_status_exit_code": probe.returncode,
                          "stdout": probe.stdout, "stderr": probe.stderr}))
        assert probe.returncode != 0
        assert probe.stdout == ""
    elif case == "allocation":
        env["SLURM_CPUS_PER_TASK"] = "192"
    elif case == "writable_source":
        (project / "configs/base.yaml").chmod(0o644)
    elif case == "config":
        config = project / "configs/data/3w_wavelet.yaml"
        config.chmod(0o644)
        config.write_text(config.read_text() + "\n# changed\n")
        config.chmod(0o444)
    elif case == "python39":
        env["FAKE_PYTHON_39"] = "1"
    elif case == "cache_key":
        pointer = built.cache_dir.parent / "LATEST.json"
        payload = json.loads(pointer.read_text())
        payload["cache_key"] = "a" * 64
        pointer.write_text(json.dumps(payload))
    elif case == "latest":
        (Path(env["RESULTS_ROOT"]) / "LATEST").write_text("{}")
    elif case == "storage":
        grant["storage_cap_bytes_per_root"] = 1
        grant_path.write_text(json.dumps(grant))
        (Path(env["RESULTS_ROOT"]) / "retained").write_bytes(b"xx")
    elif case == "grant_pin":
        env["EXPECTED_HEAD"] = "0" * 40
    result = batch(env)
    print(json.dumps({"case": case, "batch_exit_code": result.returncode,
                      "science_sentinel_exists": Path(env["FAKE_SCIENCE_SENTINEL"]).exists()}))
    assert result.returncode != 0, result.stdout + result.stderr
    assert code in result.stdout + result.stderr, result.stdout + result.stderr
    assert not Path(env["FAKE_SCIENCE_SENTINEL"]).exists()


@pytest.mark.parametrize("corrupt", [False, True, 'manifest_utf8', 'missing_key_input'])
def test_cache_hit_or_integrity_miss_publishes_valid_result(lane, corrupt):
    env, grant_path, _grant, built, _ = lane
    if corrupt == 'manifest_utf8':
        built.manifest_path.write_bytes(b'\xff')
    elif corrupt == 'missing_key_input':
        manifest = json.loads(built.manifest_path.read_text())
        del manifest['key_inputs']['software_identity']
        built.manifest_path.write_text(json.dumps(manifest))
    elif corrupt:
        features = built.cache_dir / "features.npy"
        data = bytearray(features.read_bytes())
        data[-1] ^= 1
        features.write_bytes(data)
    result = batch(env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert Path(env["FAKE_SCIENCE_SENTINEL"]).exists()
    assert Path(env["FAKE_SCIENCE_SENTINEL"] + ".recomputed").exists() == bool(corrupt)
    root = Path(env["RESULTS_ROOT"])
    receipt = json.loads((root / "receipt.json").read_text())
    assert receipt["cache"] == ("MISS(integrity)" if corrupt else "HIT")
    if corrupt:
        component = 'features' if corrupt is True else 'manifest.json'
        assert any('component=' + component in event for event in receipt["feature_cache"]["events"])
    validation = subprocess.run([PYTHON, str(ROOT / "scripts/validate_3w_stage2_results.py"),
                                 "--grant", str(grant_path)], text=True, capture_output=True, check=False)
    assert validation.returncode == 0, validation.stdout + validation.stderr
    published = json.loads((root / "result.json").read_text())
    assert published["resource_identity"]["n_jobs"] == 48
    assert len(published["cv_fold_results"]) == 5
    assert json.loads((root / "STATE.json").read_text())["status"] == "COMPLETE"


def test_submit_exact_argv_and_refuse_mismatch(tmp_path):
    env = make_env(tmp_path)
    grant_path, raw_grant = make_grant(tmp_path, env)
    grant = stage2_grant.validate_grant(raw_grant)
    variant = "wavelet_rf"
    args = ("--grant", str(grant_path), "--variant", variant, "--results-root",
            grant["results_root"][variant], "--action", "start")
    bad = run_submit({**env, "PROJECT": env["PROJECT"] + "x"}, *args)
    assert bad.returncode == 4 and "sbatch_line_mismatch" in bad.stderr
    assert not argv_log(env, "sbatch")
    good = run_submit(env, *args)
    assert good.returncode == 0, good.stdout + good.stderr
    actual = argv_log(env, "sbatch")[0]
    nonce = next(a.removeprefix("--job-name=s2cpu-wavelet_rf-") for a in actual if a.startswith("--job-name="))
    assert ["sbatch", *actual] == shlex.split(grant["sbatch_lines"][variant][0].replace("{nonce}", nonce))


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested-bash"])
def test_fake_container_pins_interpreter_and_import_roots(tmp_path: Path, nested: bool) -> None:
    env = make_env(tmp_path)
    env["FAKE_SCIENCE_SENTINEL"] = str(tmp_path / "science")
    probe = (
        "import json,os,sys,offshore_dl,scripts.lib.stage2_cpu as cpu; "
        "print(json.dumps(dict(executable=sys.executable,package=offshore_dl.__file__,"
        "cpu=cpu.__file__,environment={k:os.environ[k] for k in "
        "['CUDA_VISIBLE_DEVICES','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','PYTHONDONTWRITEBYTECODE']})))"
    )
    command = ["bash", "-c", shlex.join(["python", "-B", "-c", probe])] if nested else ["python", "-B", "-c", probe]
    result = subprocess.run(
        [PYTHON, str(ROOT / "tests/stage2_cpu_container_fake.py"), "exec",
         "--no-home", "--cleanenv", "--bind", str(ROOT) + ":/workspace/offshore-dl:ro",
         "--pwd", "/workspace/offshore-dl", env["SIF"], "env",
         "PYTHONPATH=/workspace/offshore-dl/src:/workspace/offshore-dl", *command],
        env=env, text=True, capture_output=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    observed = json.loads(result.stdout)
    print(json.dumps({"parent_executable": PYTHON, "nested": nested, "child": observed}))
    assert observed == {
        "executable": PYTHON,
        "package": str(ROOT / "src/offshore_dl/__init__.py"),
        "cpu": str(ROOT / "scripts/lib/stage2_cpu.py"),
        "environment": {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
                        "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"},
    }


@pytest.mark.parametrize("valid", [True, False], ids=["epochs-forwarded", "lookup-refused"])
def test_shared_gate7_resolves_host_epochs_into_clean_environment(lane, tmp_path: Path, valid: bool) -> None:
    env, _grant_path, grant, _built, project = lane
    env["PATH"] = str(Path(PYTHON).parent) + os.pathsep + env["PATH"]
    env["SEGMENT_WALLTIME_SECONDS"] = "1800"
    env.pop("SLURM_JOB_START_TIME", None)
    env.pop("SLURM_JOB_END_TIME", None)
    scheduler = tmp_path / "bin/scontrol"
    payload = "StartTime=1970-01-01T00:03:20+00:00 EndTime=1970-01-01T00:33:20+00:00" if valid else "StartTime=Unknown EndTime=Unknown"
    scheduler.write_text("#!/usr/bin/env bash\nset -euo pipefail\n"
                         '[[ "$*" == "show job 4242" ]]\n'
                         "printf '%s\\n' " + shlex.quote(payload) + "\n")
    scheduler.chmod(0o700)
    code = "import json,os; print(json.dumps([os.environ['SLURM_JOB_START_TIME'],os.environ['SLURM_JOB_END_TIME']]))"
    shell = (
        'source "$1"\nexec_array=()\nenv_array=(env)\n'
        'stage1_gate_7 exec_array env_array "$2" "$3" "$4"\n'
        'env -i "${env_array[@]:1}" "$5" -c "$6"\n'
    )
    result = subprocess.run(
        ["bash", "-c", shell, "gate7-probe", str(ROOT / "scripts/lib/stage1_segment_gates.sh"),
         grant["source"]["commit"], grant["source"]["tree"], str(project), PYTHON, code],
        env=env, text=True, capture_output=True, timeout=60, check=False,
    )
    print(result.stdout)
    print(result.stderr)
    if valid:
        assert result.returncode == 0, result.stdout + result.stderr
        assert json.loads(result.stdout.splitlines()[-1]) == ["200", "2000"]
    else:
        assert result.returncode == 4
        assert "ALLOCATION_TIMESTAMPS=refused:" in result.stderr


def test_shared_gate9_runs_actual_numeric_predicates_on_cpu() -> None:
    env = {**os.environ, "PATH": str(Path(PYTHON).parent) + os.pathsep + os.environ["PATH"]}
    shell = 'source "$1"\nexec_array=()\nenv_array=(env)\nstage1_gate_9 exec_array env_array cpu\n'
    result = subprocess.run(
        ["bash", "-c", shell, "gate9-probe", str(ROOT / "scripts/lib/stage1_segment_gates.sh")],
        env=env, text=True, capture_output=True, timeout=60, check=False,
    )
    print(result.stdout)
    print(result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "NUMERIC_PREFLIGHT_FINITE_ACCEPTED=True" in result.stdout
    assert "NUMERIC_PREFLIGHT_NAN_RAISED=" in result.stdout
    assert "NUMERIC_PREFLIGHT_INF_RAISED=" in result.stdout
    assert "NUMERIC_FAIL_CLOSED_PREFLIGHT_GATE=passed" in result.stdout
