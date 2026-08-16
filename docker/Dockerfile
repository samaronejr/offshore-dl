# ─── Stage 0: CPython (checksum-pinned, shared by builder and runtime) ───
# The distribution python3.11 package is 3.11.0rc1 and an apt-get update can
# return a different build later, so the interpreter is compiled from a
# checksum-pinned python.org tarball and copied into both stages. This is what
# makes builder and runtime provably the same interpreter.
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04@sha256:622e78a1d02c0f90ed900e3985d6c975d8e2dc9ee5e61643aed587dcf9129f42 AS pythonbuild

ENV DEBIAN_FRONTEND=noninteractive
ARG PYTHON_VERSION=3.11.14
ARG PYTHON_TARBALL_SHA256=563d2a1b2a5ba5d5409b5ecd05a0e1bf9b028cf3e6a6f0c87a5dc8dc3f2d9182

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl ca-certificates zlib1g-dev libssl-dev libffi-dev \
    libbz2-dev liblzma-dev libsqlite3-dev libreadline-dev uuid-dev && \
    rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tgz \
        "https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz" && \
    echo "${PYTHON_TARBALL_SHA256}  /tmp/python.tgz" | sha256sum -c - && \
    mkdir -p /tmp/pysrc && tar -xzf /tmp/python.tgz -C /tmp/pysrc --strip-components=1 && \
    cd /tmp/pysrc && ./configure --prefix=/opt/python --with-ensurepip=install >/dev/null && \
    make -j"$(nproc)" >/dev/null && make install >/dev/null && \
    rm -rf /tmp/pysrc /tmp/python.tgz && \
    /opt/python/bin/python3 --version

# ─── Stage 1: Wheel builder (nvcc toolchain, never shipped) ───
# The pinned Mamba versions publish no wheel built against torch 2.5, so the
# extensions must be compiled here. Multi-arch INDEX digest, resolved 2026-08-15
# via `docker buildx imagetools inspect nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04`.
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04@sha256:622e78a1d02c0f90ed900e3985d6c975d8e2dc9ee5e61643aed587dcf9129f42 AS wheelbuilder

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates zlib1g libssl3 libffi7 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=pythonbuild /opt/python /opt/python
RUN /opt/python/bin/python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Exact build prerequisites. `wheel` is the direct cause of the original
# failure: causal-conv1d imports wheel.bdist_wheel during metadata generation
# and --no-build-isolation provisions no build dependencies.
RUN pip install --no-cache-dir \
        "pip==26.2.1" \
        "setuptools==80.9.0" \
        "wheel==0.45.1" \
        "packaging==26.3" \
        "ninja==1.13.0" \
        "numpy==2.3.5"

# The extensions must be compiled against the exact runtime torch.
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cu124 \
        "torch==2.5.1+cu124"

# FORCE_BUILD stops each setup.py from downloading a prebuilt wheel: none exists
# for torch 2.5, and a silent fallback would install a differently-linked binary.
ENV CAUSAL_CONV1D_FORCE_BUILD=TRUE
ENV MAMBA_FORCE_BUILD=TRUE
# 8.0 covers A100, 8.6 covers the RTX 3090 used for validation. Bounded on
# purpose: every extra architecture multiplies compile time.
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6"
ENV MAX_JOBS=4

# Hash-pinned sources: the compiled wheels trace to exact source bytes.
COPY requirements/mamba-build.lock.txt /tmp/mamba-build.lock.txt
RUN mkdir -p /wheels && \
    pip download --no-build-isolation --no-deps --no-binary :all: \
        --require-hashes -r /tmp/mamba-build.lock.txt -d /src-sdist && \
    sha256sum /src-sdist/*.tar.gz > /wheels/SOURCE_SHA256SUMS && \
    pip wheel --no-build-isolation --no-deps --wheel-dir /wheels \
        /src-sdist/causal_conv1d-1.6.2.post1.tar.gz && \
    pip wheel --no-build-isolation --no-deps --wheel-dir /wheels \
        /src-sdist/mamba_ssm-2.3.1.tar.gz

# Record the exact artifacts so the runtime image can be audited.
RUN cd /wheels && sha256sum *.whl > /wheels/SHA256SUMS && \
    cat /wheels/SOURCE_SHA256SUMS /wheels/SHA256SUMS

# ─── Stage 2: Base (Python + locked runtime environment) ───
# Multi-arch INDEX digest, resolved 2026-08-14 via `docker buildx imagetools
# inspect nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` (Docker daemon 29.7.1).
# A bare tag is mutable upstream, so it cannot identify a claim-grade image.
# See docs/environment.md for the per-platform digests.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04@sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates zlib1g libssl3 libffi7 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=pythonbuild /opt/python /opt/python
RUN /opt/python/bin/python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install "pip==26.2.1" "setuptools==80.9.0" "wheel==0.45.1"

# ─── Stage 3: Train (locked runtime + compiled Mamba wheels) ───
FROM base AS train

# Every external runtime dependency comes from the committed lock. The project
# resolver is never consulted, so a broad pyproject range cannot select a
# version that was not measured.
COPY requirements/gpu.lock.txt requirements/gpu.lock.txt
COPY requirements/gpu-runtime.lock.txt requirements/gpu-runtime.lock.txt
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cu124 \
        -r requirements/gpu-runtime.lock.txt

# The project itself carries no dependency resolution.
COPY pyproject.toml .
COPY src/ src/
RUN pip install -e . --no-deps

# State-space models (Mamba) — required by fkmad and mambasl. Installed from the
# wheels compiled in the builder stage against this exact torch build. The
# runtime image keeps no compiler or CUDA development toolchain.
COPY --from=wheelbuilder /wheels /wheels
RUN pip install --no-index --no-deps \
        /wheels/causal_conv1d-*.whl \
        /wheels/mamba_ssm-*.whl && \
    python -c "import causal_conv1d, mamba_ssm, selective_scan_cuda; \
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn; \
print('mamba stack import OK')"

# Fail the build if the realized environment drifts from the committed lock or
# if the interpreter is not the exact expected release.
COPY scripts/ci/verify_gpu_runtime_environment.py /tmp/verify_gpu_runtime_environment.py
RUN python /tmp/verify_gpu_runtime_environment.py \
        --lock requirements/gpu.lock.txt \
        --expected-python 3.11.14 \
        --expected-local-project-root /app

# Copy configs, scripts, tests
COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/
COPY dvc.yaml .

# HuggingFace cache directory (mount or pre-populate at runtime)
ENV HF_HOME=/app/.cache/huggingface

# Default: run data availability check
CMD ["python", "-m", "offshore_dl.data.check"]
