"""Runtime settings, from environment variables.

Distinct from ``Policy``: policy is *detection* configuration that an operator
tunes and hot-reloads, while these are *deployment* settings fixed at process
start. Mixing them would mean a policy edit could repoint the upstream URL.
"""

from __future__ import annotations

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ["Settings"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GUARDRAIL_", env_file=".env", extra="ignore")

    policy_path: str | None = None
    """Path to a policy YAML. Unset uses schema defaults."""

    watch_policy: bool = True

    anthropic_base_url: str = "https://api.anthropic.com"
    openai_base_url: str = "https://api.openai.com"

    upstream_timeout_s: float = Field(default=600.0, gt=0)
    """Generous by default: long generations legitimately take minutes, and a
    proxy that times out before the provider does turns a slow response into a
    failed one."""

    upstream_connect_timeout_s: float = Field(default=10.0, gt=0)

    max_body_bytes: int = Field(default=32 * 1024 * 1024, gt=0)
    """Reject oversized bodies before parsing. The detection pipeline is linear in
    input size, so an unbounded body is a cheap way to burn CPU."""

    event_feed_size: int = Field(default=500, ge=0)

    enable_dashboard: bool = True
    enable_metrics: bool = True

    preload_classifier: bool = False
    """Load the Tier 2 model at startup instead of on first use.

    Off by default so tests and CLI runs stay fast. Turn it on in a server
    deployment: the alternative is the first real request paying a multi-second
    model load.
    """

    canary_secret: SecretStr | None = None
    """Key for deriving system-prompt canary tokens (``GUARDRAIL_CANARY_SECRET``).

    Set it in any multi-worker deployment. Unset, each process generates its own,
    so the same system prompt gets a different canary per worker and the
    provider's prompt cache sees several prefixes instead of one. A SecretStr so
    it never appears in a settings repr or a traceback."""

    judge_model: str | None = None
    """Override the policy's ``judge.model`` (``GUARDRAIL_JUDGE_MODEL``), e.g.
    ``openai/gpt-5-mini``. Lets a container pick its judge provider from the
    environment alongside the provider's API key, without editing the policy."""

    demo_mode: bool = False
    """Public-demo hardening (``GUARDRAIL_DEMO_MODE``). Disables the proxy routes, so
    a public URL is never an open relay; serves the playground at ``/``;
    rate-limits and size-caps ``/v1/scan``; and turns the judge off at startup
    when no key for its provider is configured, instead of failing open on every
    escalation."""

    demo_rate_per_minute: int = Field(default=20, ge=1)
    """``/v1/scan`` requests per minute per client IP, in demo mode."""

    demo_max_chars: int = Field(default=4000, ge=1)
    """Largest ``text`` accepted by ``/v1/scan`` in demo mode. Bounds the Tier-2
    work (about one model window) a single anonymous request can cause."""

    log_level: str = "INFO"
