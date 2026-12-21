FROM python:3.11-slim

WORKDIR /workspace

# Install zero-dependency TSim HTTP v2 Python SDK + `tsim` CLI (no CUDA or PyTorch required)
RUN pip install --no-cache-dir \
    https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl

COPY starter/kernel.cu /workspace/kernel.cu
COPY starter/kernel.cu /opt/baseline/kernel.cu

ENV TSIM_API_URL=https://api.sim.theoric.com \
    TSIM_TARGET=nvidia/b200_sxm
