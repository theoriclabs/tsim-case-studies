FROM python:3.11-slim

WORKDIR /workspace

RUN pip install --no-cache-dir \
    https://sim.theoric.com/sdk/tsim_client-0.1.0-py3-none-any.whl

COPY starter/kernel.py /workspace/kernel.py
COPY starter/kernel.py /opt/baseline/kernel.py

ENV TSIM_API_URL=https://api.sim.theoric.com \
    TSIM_TARGET=nvidia/b200_sxm
