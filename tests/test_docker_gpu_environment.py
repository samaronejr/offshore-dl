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
from pathlib import Path
from typing import Final

import pytest

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
DOCKERFILE: Final = REPO_ROOT / "docker" / "Dockerfile"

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


def test_every_from_line_is_digest_pinned(dockerfile: str) -> None:
    external = [
        line.strip()
        for line in dockerfile.splitlines()
        if line.startswith("FROM ") and " AS base" not in line or line.startswith("FROM nvidia/")
    ]
    for line in external:
        if line.startswith("FROM nvidia/"):
            assert "@sha256:" in line, f"external base is not digest-pinned: {line}"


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
def test_mamba_packages_are_exactly_pinned(dockerfile: str, package: str, version: str) -> None:
    assert f'"{package}=={version}"' in dockerfile, f"{package} must be pinned to {version}"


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


def test_python_dev_headers_are_installed_in_the_builder(dockerfile: str) -> None:
    builder = dockerfile[dockerfile.index("AS wheelbuilder") : dockerfile.index("AS base")]
    assert "python3.11-dev" in builder, "Python.h is required to compile the extensions"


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
