# Forge Training Service Dockerfile
# Target: RTX 5090 (Blackwell, sm_120)
# Purpose: QLoRA training using Unsloth, downloads JSONL from S3, uploads adapters
FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y software-properties-common && \
    add-apt-repository ppa:deadsnakes/ppa && \
    apt-get update && apt-get install -y \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    git \
    wget \
    curl \
    build-essential \
    libssl-dev \
    ca-certificates

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1
RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12

WORKDIR /workspace

# Install Unsloth with CUDA 12.8 support for Blackwell
# Unsloth provides optimized QLoRA training with 2x speedup and 60% less memory
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# Install PyTorch with cu128 for Blackwell sm_120 support
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install --pre torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/nightly/cu128

# Install AWS SDK for S3 downloads
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install boto3

# Install training dependencies
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install \
    transformers>=4.45.0 \
    datasets>=2.20.0 \
    accelerate>=0.33.0 \
    peft>=0.12.0 \
    trl>=0.9.0 \
    bitsandbytes>=0.43.0

# Copy and install training requirements
COPY requirements.txt /workspace/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install -r requirements.txt

# Copy application code
COPY src/ /workspace/src/
COPY entrypoint.sh run_training.sh /workspace/
COPY certs/ /workspace/certs/

# Create necessary directories
RUN mkdir -p /workspace/training_data \
    /workspace/output_adapters \
    /workspace/logs/training_jobs \
    /workspace/.cache

# Fix permissions
RUN chmod +x /workspace/run_training.sh /workspace/entrypoint.sh && \
    sed -i 's/\r$//' /workspace/run_training.sh /workspace/entrypoint.sh

# Set environment variables
ENV PYTHONPATH=/workspace
ENV TRANSFORMERS_CACHE=/workspace/.cache
ENV HF_HOME=/workspace/.cache

ENTRYPOINT ["/workspace/entrypoint.sh"]
