FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONHASHSEED=0

COPY requirements-hf-build.lock /tmp/requirements-hf-build.lock
RUN python -m venv /opt/hf-build-venv \
    && /opt/hf-build-venv/bin/pip install --no-cache-dir --require-hashes \
       -r /tmp/requirements-hf-build.lock \
    && rm -f /tmp/requirements-hf-build.lock
