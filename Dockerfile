# syntax=docker/dockerfile:1
#
# llm-guardrail gateway, with the Tier-2 model baked in so the first request does
# not pay a ~740MB download. CPU only; no torch (see tests/test_no_torch.py).
#
#   docker compose up --build          # gateway, playground and dashboard on :8080
#   docker run -p 8080:8080 -e GUARDRAIL_DEMO_MODE=1 llm-guardrail   # public-demo mode

FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.29 /uv /uvx /bin/

# Run as an unprivileged user (uid 1000, which several container hosts expect).
RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /home/app/llm-guardrail

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface \
    PATH="/home/app/llm-guardrail/.venv/bin:$PATH"

# Dependencies first, from the lockfile, so code edits do not reinstall them.
COPY --chown=app pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project

COPY --chown=app src ./src
COPY --chown=app policies ./policies
RUN uv sync --frozen --no-dev

# Download and load the classifier once at build time. Loading (not just
# downloading) proves the image can actually run inference.
RUN python -c "import asyncio; from guardrail.detect.tier2_onnx import ClassifierDetector as C; asyncio.run(C().ensure_loaded())"

ENV GUARDRAIL_POLICY_PATH=/home/app/llm-guardrail/policies/default.yaml \
    GUARDRAIL_PRELOAD_CLASSIFIER=true \
    GUARDRAIL_WATCH_POLICY=false \
    HF_HUB_OFFLINE=1 \
    PORT=8080

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"

CMD ["sh", "-c", "exec uvicorn guardrail.proxy.app:app --host 0.0.0.0 --port ${PORT}"]
