# ─── Stage 0: Wheel builder (nvcc toolchain, never shipped) ───
# The pinned Mamba versions publish no wheel built against torch 2.5, so the
# extensions must be compiled here. Multi-arch INDEX digest, resolved 2026-08-15
# via `docker buildx imagetools inspect nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04`.
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04@sha256:622e78a1d02c0f90ed900e3985d6c975d8e2dc9ee5e61643aed587dcf9129f42 AS wheelbuilder

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# python3.11-dev supplies Python.h, which the CUDA extension sources include.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3.11-dev python3-pip git build-essential && \
    rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Exact build prerequisites. `wheel` is the direct cause of the previous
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

RUN mkdir -p /wheels && \
    pip wheel --no-build-isolation --no-deps --wheel-dir /wheels \
        "causal_conv1d==1.6.2.post1" && \
    pip wheel --no-build-isolation --no-deps --wheel-dir /wheels \
        "mamba_ssm==2.3.1"

# Record the exact artifacts so the runtime image can be audited.
RUN cd /wheels && sha256sum *.whl > /wheels/SHA256SUMS && cat /wheels/SHA256SUMS

# ─── Stage 1: Base (Python + PyTorch + scientific stack) ───
# Multi-arch INDEX digest, resolved 2026-08-14 via `docker buildx imagetools
# inspect nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` (Docker daemon 29.7.1).
# A bare tag is mutable upstream, so it cannot identify a claim-grade image.
# See docs/environment.md for the per-platform digests.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04@sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# System deps + Python 3.11
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip git curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Create venv (avoids --break-system-packages issues on Ubuntu 22.04 pip)
RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install core Python deps
COPY pyproject.toml .
COPY src/ src/
RUN pip install "pip==26.2.1" "setuptools==80.9.0" "wheel==0.45.1" && \
    pip install -e .

# ─── Stage 2: Train (adds FM deps + configs + tests) ───
FROM base AS train

# Install foundation model + dev dependencies (pytest, etc.)
RUN pip install -e ".[fm,dev]"
RUN pip install aeon peft lightgbm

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

# Copy configs, scripts, tests
COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/
COPY dvc.yaml .

# HuggingFace cache directory (mount or pre-populate at runtime)
ENV HF_HOME=/app/.cache/huggingface

# Default: run data availability check
CMD ["python", "-m", "offshore_dl.data.check"]
