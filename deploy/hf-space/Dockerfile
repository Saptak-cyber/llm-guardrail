# syntax=docker/dockerfile:1
#
# Hugging Face Space build: the gateway in demo mode, installed from a tagged
# release of the GitHub repo so the Space runs exactly what was published.

FROM python:3.13-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.29 /uv /uvx /bin/

RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /home/app/llm-guardrail

ARG REF=v0.2.0
RUN git clone --depth 1 --branch "${REF}" https://github.com/Saptak-cyber/llm-guardrail.git .

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/app/.cache/huggingface \
    PATH="/home/app/llm-guardrail/.venv/bin:$PATH"

RUN uv sync --frozen --no-dev
RUN python -c "import asyncio; from guardrail.detect.tier2_onnx import ClassifierDetector as C; asyncio.run(C().ensure_loaded())"

ENV GUARDRAIL_POLICY_PATH=/home/app/llm-guardrail/policies/default.yaml \
    GUARDRAIL_PRELOAD_CLASSIFIER=true \
    GUARDRAIL_WATCH_POLICY=false \
    GUARDRAIL_DEMO_MODE=true \
    HF_HUB_OFFLINE=1 \
    PORT=7860

EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn guardrail.proxy.app:app --host 0.0.0.0 --port ${PORT}"]
