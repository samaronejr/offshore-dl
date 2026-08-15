"""Structural guards for the canonical GPU train image.

The train image previously built "successfully" while silently containing no
Mamba stack at all, because the install step failed in a layer whose error was
only visible at build time. These checks assert the reproducibility properties
of docker/Dockerfile without requiring a Docker daemon, so CI can enforce them.

The runtime import assertion is exercised inside the image itself; here we prove
the Dockerfile still contains it, so it cannot be quietly dropped.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Final

import pytest

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
DOCKERFILE: Final = REPO_ROOT / "docker" / "Dockerfile"

# The train image copies only configs/scripts/tests/src, so these host-side
# structural checks cannot run from inside it. CI checks out the repository and
# does enforce them.
pytestmark = pytest.mark.skipif(
    not DOCKERFILE.is_file(),
    reason="build context not present (running inside the built image)",
)

RUNTIME_BASE_DIGEST: Final = (
    "sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6"
)
BUILDER_BASE_DIGEST: Final = (
    "sha256:622e78a1d02c0f90ed900e3985d6c975d8e2dc9ee5e61643aed587dcf9129f42"
)
MAMBA_STACK: Final = (
    "causal_conv1d",
    "mamba_ssm",
    "selective_scan_cuda",
    "selective_scan_fn",
)


@pytest.fixture(scope="module")
def dockerfile() -> str:
    return DOCKERFILE.read_text(encoding="utf-8")


def test_dockerfile_exists() -> None:
    assert DOCKERFILE.is_file(), f"missing {DOCKERFILE}"


def _from_references(dockerfile: str) -> list[tuple[str, str]]:
    """Return (image_reference, full_line) for every FROM instruction."""

    refs: list[tuple[str, str]] = []
    continuation = False
    for raw in dockerfile.splitlines():
        line = raw.strip()
        is_continued = line.endswith("\\")
        if continuation:
            continuation = is_continued
            continue
        continuation = is_continued
        if not line.upper().startswith("FROM "):
            continue
        tokens = line.split()
        if len(tokens) >= 2:
            refs.append((tokens[1], line))
    return refs


def _stage_names(dockerfile: str) -> set[str]:
    names: set[str] = set()
    for _, line in _from_references(dockerfile):
        tokens = line.split()
        if len(tokens) >= 4 and tokens[2].upper() == "AS":
            names.add(tokens[3])
    return names


def test_every_external_from_is_digest_pinned(dockerfile: str) -> None:
    """Any base not produced by an earlier stage must carry an @sha256 digest.

    Registry-agnostic on purpose: a future non-NVIDIA base must fail too.
    """

    internal = _stage_names(dockerfile)
    external = [
        (image, line) for image, line in _from_references(dockerfile) if image not in internal
    ]
    assert external, "expected at least one external base image"
    for image, line in external:
        assert "@sha256:" in image, f"external base is not digest-pinned: {line}"


def test_a_hypothetical_unpinned_external_base_would_be_rejected() -> None:
    sample = "FROM python:3.11-slim AS runtime\nRUN echo hi\n"
    internal = _stage_names(sample)
    external = [(i, l) for i, l in _from_references(sample) if i not in internal]
    assert external and all("@sha256:" not in i for i, _ in external), (
        "the detector must flag an unpinned non-NVIDIA base"
    )


def test_runtime_and_builder_bases_are_the_reviewed_digests(dockerfile: str) -> None:
    assert RUNTIME_BASE_DIGEST in dockerfile
    assert BUILDER_BASE_DIGEST in dockerfile


def test_wheelbuilder_stage_exists_and_is_not_the_runtime(dockerfile: str) -> None:
    assert "AS wheelbuilder" in dockerfile
    assert "AS train" in dockerfile
    train_index = dockerfile.index("AS train")
    builder_index = dockerfile.index("AS wheelbuilder")
    assert builder_index < train_index, "builder stage must precede the train stage"
    assert "cudnn-devel" in dockerfile, "builder needs the nvcc toolchain image"
    train_stage = dockerfile[train_index:]
    assert "cudnn-devel" not in train_stage, "runtime must not be a devel image"


@pytest.mark.parametrize(
    ("package", "version"),
    [("causal_conv1d", "1.6.2.post1"), ("mamba_ssm", "2.3.1")],
)
def test_mamba_packages_are_exactly_pinned(package: str, version: str) -> None:
    build_lock = (REPO_ROOT / "requirements" / "mamba-build.lock.txt").read_text(encoding="utf-8")
    full_lock = (REPO_ROOT / "requirements" / "gpu.lock.txt").read_text(encoding="utf-8")
    assert f"{package}=={version}" in build_lock, f"{package} must be pinned to {version}"
    assert f"{package}=={version}" in full_lock


def test_no_broad_mamba_ranges_remain(dockerfile: str) -> None:
    for pattern in (r"causal[-_]conv1d>=", r"mamba[-_]ssm>="):
        assert not re.search(pattern, dockerfile), f"broad range {pattern} must not be used"


def test_no_unpinned_pip_upgrade(dockerfile: str) -> None:
    assert "pip install --upgrade pip" not in dockerfile
    assert '"pip==' in dockerfile, "pip must be installed at an exact version"


@pytest.mark.parametrize("package", ["setuptools", "wheel", "packaging", "ninja", "numpy"])
def test_build_prerequisites_are_explicit_and_pinned(dockerfile: str, package: str) -> None:
    assert re.search(rf'"{package}==[^"]+"', dockerfile), (
        f"{package} must be an explicit pinned build prerequisite"
    )


def test_wheel_is_present_because_it_was_the_original_failure(dockerfile: str) -> None:
    # causal-conv1d imports wheel.bdist_wheel during metadata generation and
    # --no-build-isolation provisions no build dependencies.
    assert '"wheel==' in dockerfile


def test_interpreter_stage_supplies_development_headers(dockerfile: str) -> None:
    """Python.h comes from the compiled interpreter, not a distribution -dev package."""

    stage = dockerfile[dockerfile.index("AS pythonbuild") : dockerfile.index("AS wheelbuilder")]
    assert "--with-ensurepip=install" in stage
    assert "make install" in stage
    assert "COPY --from=pythonbuild /opt/python /opt/python" in dockerfile


def test_extensions_are_force_built_not_silently_downloaded(dockerfile: str) -> None:
    assert "CAUSAL_CONV1D_FORCE_BUILD=TRUE" in dockerfile
    assert "MAMBA_FORCE_BUILD=TRUE" in dockerfile


def test_train_stage_installs_only_the_built_wheels(dockerfile: str) -> None:
    train_stage = dockerfile[dockerfile.index("AS train") :]
    assert "COPY --from=wheelbuilder /wheels /wheels" in train_stage
    assert "--no-index" in train_stage, "runtime must not re-resolve from the network"
    assert "--no-deps" in train_stage


def test_wheel_hashes_are_recorded_in_the_builder(dockerfile: str) -> None:
    assert "sha256sum *.whl" in dockerfile, "generated wheel identities must be recorded"


def test_train_stage_fails_closed_when_the_mamba_stack_is_missing(dockerfile: str) -> None:
    train_stage = dockerfile[dockerfile.index("AS train") :]
    for symbol in MAMBA_STACK:
        assert symbol in train_stage, (
            f"the train stage must import {symbol} so a missing stack fails the build"
        )


def test_canonical_train_target_is_single(dockerfile: str) -> None:
    assert dockerfile.count("AS train") == 1


def test_no_fallback_silently_omits_mamba(dockerfile: str) -> None:
    lowered = dockerfile.lower()
    for forbidden in ("|| true", "skip_cuda_build", "|| echo"):
        assert forbidden not in lowered, f"no silent fallback permitted: {forbidden}"


# ── Full-environment reproducibility regressions ──────────────────────────────


def test_runtime_does_not_resolve_through_the_project(dockerfile: str) -> None:
    train = dockerfile[dockerfile.index("AS train") :]
    assert 'pip install -e ".[fm,dev]"' not in train
    assert "pip install aeon peft lightgbm" not in train
    assert "pip install -e . --no-deps" in train, (
        "the project must be installed without dependency resolution"
    )


def test_no_editable_install_without_no_deps(dockerfile: str) -> None:
    for line in dockerfile.splitlines():
        stripped = line.strip()
        if "pip install -e" in stripped:
            assert "--no-deps" in stripped, f"editable install must use --no-deps: {stripped}"


def test_runtime_lock_is_copied_and_installed(dockerfile: str) -> None:
    train = dockerfile[dockerfile.index("AS train") :]
    assert "COPY requirements/gpu-runtime.lock.txt" in train
    assert "-r requirements/gpu-runtime.lock.txt" in train


def test_no_unpinned_tirex_git_url_in_the_image(dockerfile: str) -> None:
    assert "git+https://github.com/NX-AI/tirex\n" not in dockerfile
    assert "tirex" not in dockerfile.lower(), (
        "TiRex must come from the commit-pinned lock, never from the Dockerfile"
    )


def test_environment_verifier_runs_at_build_time(dockerfile: str) -> None:
    train = dockerfile[dockerfile.index("AS train") :]
    assert "verify_gpu_runtime_environment.py" in train
    assert "--expected-python 3.11.14" in train


def test_python_is_pinned_by_checksum_not_apt(dockerfile: str) -> None:
    assert "PYTHON_VERSION=3.11.14" in dockerfile
    assert "PYTHON_TARBALL_SHA256=" in dockerfile
    assert "sha256sum -c -" in dockerfile, "the interpreter tarball must be checksum-verified"


def test_builder_and_runtime_share_one_interpreter(dockerfile: str) -> None:
    assert dockerfile.count("COPY --from=pythonbuild /opt/python /opt/python") == 2


def test_mamba_sources_are_hash_pinned(dockerfile: str) -> None:
    assert "--require-hashes" in dockerfile
    assert "requirements/mamba-build.lock.txt" in dockerfile
    assert "SOURCE_SHA256SUMS" in dockerfile


def test_mamba_build_lock_declares_both_hashes() -> None:
    text = (REPO_ROOT / "requirements" / "mamba-build.lock.txt").read_text(encoding="utf-8")
    assert text.count("--hash=sha256:") == 2
    assert "causal_conv1d==1.6.2.post1" in text
    assert "mamba_ssm==2.3.1" in text


def test_derived_runtime_lock_is_in_sync() -> None:
    import subprocess

    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "ci" / "derive_gpu_runtime_lock.py"), "--check"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_runtime_lock_excludes_only_the_compiled_extensions() -> None:
    full = (REPO_ROOT / "requirements" / "gpu.lock.txt").read_text(encoding="utf-8")
    derived = (REPO_ROOT / "requirements" / "gpu-runtime.lock.txt").read_text(encoding="utf-8")
    assert "causal_conv1d==1.6.2.post1" in full
    assert "mamba_ssm==2.3.1" in full
    assert "causal_conv1d==" not in derived
    assert "mamba_ssm==" not in derived
    assert "torch==2.5.1+cu124" in derived
    assert "transformers==5.15.0" in derived
    assert "2226da4c9fa298ff34ad5af05369851674d622e5" in derived


def test_environment_doc_has_no_detached_table_rows() -> None:
    """A table row must never follow a blank line or prose without a header."""

    lines = (REPO_ROOT / "docs" / "environment.md").read_text(encoding="utf-8").splitlines()
    in_table = False
    for number, raw in enumerate(lines, start=1):
        line = raw.strip()
        if line.startswith("|"):
            if not in_table:
                separator = lines[number].strip() if number < len(lines) else ""
                assert set(separator.replace("|", "").replace(" ", "")) <= {"-", ":"}, (
                    f"docs/environment.md:{number}: table row is detached from its header"
                )
                in_table = True
        elif line == "":
            in_table = False
        else:
            in_table = False
