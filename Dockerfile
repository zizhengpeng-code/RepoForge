# Universal zero-pollution base runner image for RepoToTask.
# Contains ONLY pipeline essentials: Python 3.11 venv at /opt/eval, git, uv, pytest, pytest-socket, coverage.
# Zero globally forced pytest11 plugins (avoids pytest-asyncio / pytest-lazy-fixtures / pytest-emoji conflicts).
#
# Build:
#   docker build -t repototask-base:v1 .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends git patch ca-certificates gcc \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/eval \
    && /opt/eval/bin/pip install --no-cache-dir --default-timeout=120 --retries 5 --upgrade pip wheel setuptools \
    && /opt/eval/bin/pip install --no-cache-dir --default-timeout=120 --retries 5 uv pytest pytest-socket pytest-timeout coverage \
    && ln -sf /opt/eval/bin/uv /usr/local/bin/uv

RUN useradd -m -s /bin/bash runner \
    && mkdir -p /workspace/repo /logs/verifier \
    && chown -R runner:runner /workspace /logs \
    && chmod 1777 /logs /logs/verifier

ENV PATH="/opt/eval/bin:${PATH}"
USER runner
WORKDIR /workspace
