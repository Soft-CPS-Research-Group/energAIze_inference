# syntax=docker/dockerfile:1
ARG ALGORITHMS_RUNTIME_IMAGE=scratch
FROM ${ALGORITHMS_RUNTIME_IMAGE} AS algorithms_release
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04@sha256:2fcc4280646484290cc50dce5e65f388dd04352b07cbe89a635703bd1f9aedb6

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1
RUN apt-get update && \
    apt-get install -y --no-install-recommends python3 python3-pip python3-venv && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*
RUN ln -sf python3 /usr/bin/python && ln -sf pip3 /usr/bin/pip

WORKDIR /app
COPY requirements.txt requirements-common.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

ARG ALGORITHMS_RUNTIME_IMAGE
LABEL org.energaize.algorithms.runtime-image=${ALGORITHMS_RUNTIME_IMAGE}
RUN --mount=type=bind,from=algorithms_release,target=/runtime \
    sh /runtime/install-runtime.sh cu124
ENV ALGORITHMS_RUNTIME_PYTHON=/opt/algorithms/bin/python ALGORITHMS_TORCH_BACKEND=cu124
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
