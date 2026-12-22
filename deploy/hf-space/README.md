---
title: llm-guardrail
emoji: 🛡️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Prompt-injection detection and PII redaction demo
---

# llm-guardrail — live demo

A playground for [llm-guardrail](https://github.com/Saptak-cyber/llm-guardrail):
security middleware that detects prompt injection, redacts PII reversibly and
filters LLM output, running a cheapest-first cascade of regex rules, a local ONNX
classifier and an optional LLM judge.

This Space runs in **demo mode**: the proxy routes are disabled (it never forwards
traffic anywhere), `/v1/scan` is rate-limited per visitor, and inputs are capped at
4,000 characters.

The judge tier is off unless the Space owner sets a provider key as a secret, plus
`GUARDRAIL_JUDGE_MODEL` (for example `openai/gpt-5-mini` with `OPENAI_API_KEY`).

- Playground: `/`
- Live decision feed: `/dashboard`
- API: `POST /v1/scan` with `{"text": "...", "direction": "input" | "output"}`
