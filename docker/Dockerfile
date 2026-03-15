# ─── Stage 1: Base (Python + PyTorch + scientific stack) ───
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip git curl && \
    ln -sf /usr/bin/python3.11 /usr/bin/python && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install core Python deps
COPY pyproject.toml .
COPY src/ src/
RUN pip install --upgrade pip && \
    pip install -e .

# ─── Stage 2: Train (adds FM deps + configs) ───
FROM base AS train

# Install foundation model dependencies
RUN pip install -e ".[fm]"

# Copy configs and scripts
COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/

# HuggingFace cache directory (mount or pre-populate)
ENV HF_HOME=/app/.cache/huggingface
ARG HF_TOKEN=""
ENV HF_TOKEN=${HF_TOKEN}

# Default entrypoint
CMD ["python", "-m", "offshore_dl.data.check"]
