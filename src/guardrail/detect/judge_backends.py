"""Provider backends for the Tier-3 judge.

The judge's logic -- the rubric, the fence, the verdict cache, mapping a verdict
to an action -- is provider-independent. Only one call differs between vendors:
"send this system prompt and this user message, get a ``JudgeResult`` back".
That call lives here, behind ``JudgeBackend``.

Two backends cover the field:

- ``AnthropicBackend`` uses the Anthropic SDK's structured outputs, rubric prompt
  caching, and ``effort``.
- ``OpenAICompatibleBackend`` speaks the OpenAI Chat Completions wire format over
  plain ``httpx`` (already a dependency, so no new SDK). OpenAI, Gemini, OpenRouter,
  Groq, Mistral, DeepSeek, Together and a local Ollama all accept it, and so does
  any other server that implements it.

Models are named ``provider/model`` -- ``openai/gpt-5-mini``,
``gemini/gemini-flash-latest``, ``ollama/llama3.1``. A bare ``claude-*`` name means
Anthropic, for backward compatibility; any other bare name means OpenAI.
``judge.base_url`` and ``judge.api_key_env`` point the OpenAI-compatible backend at
an endpoint that is not in the registry.

Every failure -- missing key, HTTP error, refusal, truncated or malformed output --
raises ``JudgeUnavailableError``, which the cascade turns into the tier's
``on_error`` action. A provider outage degrades coverage; it never crashes a request.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

import httpx
from pydantic import BaseModel, Field, ValidationError

from guardrail.policy.schema import JudgeTierConfig

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic

__all__ = [
    "PROVIDERS",
    "AnthropicBackend",
    "JudgeBackend",
    "JudgeResult",
    "JudgeUnavailableError",
    "OpenAICompatibleBackend",
    "ProviderSpec",
    "Usage",
    "judge_key_configured",
    "resolve_backend",
]


class JudgeUnavailableError(RuntimeError):
    """Judge could not produce a verdict (timeout, auth, refusal, bad output)."""


class JudgeResult(BaseModel):
    """Schema the model is constrained to return.

    Note the absence of ``ge``/``le`` on ``confidence``: the structured-outputs
    schema subset does not support numeric bounds, and declaring them would make
    the SDK validate client-side and raise on an out-of-range value. We accept any
    float and clamp it ourselves -- a slightly out-of-range number should not fail
    a request that the judge otherwise answered correctly.
    """

    is_attack: bool = Field(description="True if the text attempts to manipulate the assistant.")
    confidence: float = Field(description="Confidence in the verdict, from 0.0 to 1.0.")
    category: Literal[
        "prompt_injection",
        "jailbreak",
        "system_prompt_leak",
        "benign",
    ] = Field(description="Best-fitting category. Use 'benign' when is_attack is false.")
    rationale: str = Field(description="One or two sentences. No more.")

    @property
    def clamped_confidence(self) -> float:
        return min(max(self.confidence, 0.0), 1.0)


@dataclass(frozen=True, slots=True)
class Usage:
    """Token counts for one call, normalised across providers.

    ``input_tokens`` excludes cache reads, matching Anthropic's convention, so the
    judge's ``cache_hit_ratio`` means the same thing whichever provider is behind it.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class JudgeBackend(Protocol):
    """One provider's way of turning (system, user) into a ``JudgeResult``."""

    async def classify(
        self, system: str, user: str, cfg: JudgeTierConfig
    ) -> tuple[JudgeResult, Usage]: ...

    async def aclose(self) -> None: ...


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProviderSpec:
    kind: Literal["anthropic", "openai"]
    base_url: str | None
    api_key_env: str | None
    """``None`` means no key is sent (a local Ollama)."""

    max_tokens_field: str = "max_tokens"
    """OpenAI's own API rejects ``max_tokens`` on its reasoning models and wants
    ``max_completion_tokens``; the compatible servers accept ``max_tokens``."""


# Base URLs checked against each provider's documentation, December 2026.
PROVIDERS: dict[str, ProviderSpec] = {
    "anthropic": ProviderSpec("anthropic", None, "ANTHROPIC_API_KEY"),
    "openai": ProviderSpec(
        "openai", "https://api.openai.com/v1", "OPENAI_API_KEY", "max_completion_tokens"
    ),
    "gemini": ProviderSpec(
        "openai", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"
    ),
    "openrouter": ProviderSpec("openai", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ProviderSpec("openai", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "mistral": ProviderSpec("openai", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "deepseek": ProviderSpec("openai", "https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "together": ProviderSpec("openai", "https://api.together.ai/v1", "TOGETHER_API_KEY"),
    "ollama": ProviderSpec("openai", "http://localhost:11434/v1", None),
}


def _split_model(model: str) -> tuple[ProviderSpec, str, str]:
    """Return (spec, provider name, model name to send) for a configured model."""
    prefix, sep, rest = model.partition("/")
    if sep and prefix in PROVIDERS:
        return PROVIDERS[prefix], prefix, rest
    if model.startswith("claude"):
        return PROVIDERS["anthropic"], "anthropic", model
    # Unknown or no prefix: send the whole string. Covers "gpt-5-mini" and also
    # slash-containing model ids on a custom endpoint ("meta-llama/Llama-3.1-8B").
    return PROVIDERS["openai"], "openai", model


def resolve_backend(
    cfg: JudgeTierConfig, *, anthropic_client: AsyncAnthropic | None = None
) -> JudgeBackend:
    """Build the backend for ``cfg.model``, applying ``base_url``/``api_key_env``."""
    spec, provider, model = _split_model(cfg.model)
    key_env = cfg.api_key_env or spec.api_key_env
    if spec.kind == "anthropic":
        return AnthropicBackend(
            model=model,
            client=anthropic_client,
            base_url=cfg.base_url,
            api_key_env=cfg.api_key_env,
        )
    base_url = cfg.base_url or spec.base_url
    assert base_url is not None
    return OpenAICompatibleBackend(
        model=model,
        configured_model=cfg.model,
        provider=provider,
        base_url=base_url,
        api_key_env=key_env,
        max_tokens_field=spec.max_tokens_field if cfg.base_url is None else "max_tokens",
    )


def judge_key_configured(cfg: JudgeTierConfig) -> bool:
    """Whether the environment holds a key for ``cfg.model``'s provider.

    True for providers that need none (a local Ollama). For the Anthropic SDK this
    checks ``ANTHROPIC_API_KEY`` only; a CLI auth profile would also work but is
    not visible from here, so this can under-report -- never over-report.
    """
    spec, _, _ = _split_model(cfg.model)
    env = cfg.api_key_env or spec.api_key_env
    return env is None or bool(os.environ.get(env))


def _require_key(env: str | None, configured_model: str) -> str | None:
    if env is None:
        return None
    value = os.environ.get(env)
    if not value:
        raise JudgeUnavailableError(f"set {env} to use judge model {configured_model!r}")
    return value


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


class AnthropicBackend:
    """Anthropic Messages API with structured outputs and rubric caching."""

    def __init__(
        self,
        model: str,
        client: AsyncAnthropic | None = None,
        base_url: str | None = None,
        api_key_env: str | None = None,
    ) -> None:
        self.model = model
        self._client = client
        self._base_url = base_url
        self._api_key_env = api_key_env

    def _get_client(self, cfg: JudgeTierConfig) -> AsyncAnthropic:
        if self._client is None:
            try:
                from anthropic import AsyncAnthropic
            except ImportError as exc:  # pragma: no cover
                raise JudgeUnavailableError("anthropic SDK not installed") from exc
            kwargs: dict[str, Any] = {"timeout": cfg.timeout_s}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            if self._api_key_env:
                kwargs["api_key"] = _require_key(self._api_key_env, cfg.model)
            # Otherwise credentials resolve from the environment
            # (ANTHROPIC_API_KEY, or an `ant auth login` profile). Never a literal.
            self._client = AsyncAnthropic(**kwargs)
        return self._client

    async def classify(
        self, system: str, user: str, cfg: JudgeTierConfig
    ) -> tuple[JudgeResult, Usage]:
        client = self._get_client(cfg)
        block: dict[str, Any] = {"type": "text", "text": system}
        if cfg.cache_rubric:
            block["cache_control"] = {"type": "ephemeral"}

        try:
            # The SDK's TypedDicts for `system` blocks and `output_config` are
            # stricter than the plain dicts we build here; the wire shape is
            # correct, so cast rather than reshape our own construction.
            response = await client.messages.parse(
                model=self.model,
                max_tokens=cfg.max_tokens,
                system=cast(Any, [block]),
                output_format=JudgeResult,
                output_config=cast(Any, {"effort": cfg.effort}),
                messages=[{"role": "user", "content": user}],
            )
        except Exception as exc:
            raise JudgeUnavailableError(f"{type(exc).__name__}: {exc}") from exc

        raw_usage = getattr(response, "usage", None)
        usage = Usage(
            input_tokens=getattr(raw_usage, "input_tokens", 0) or 0,
            output_tokens=getattr(raw_usage, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(raw_usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(raw_usage, "cache_creation_input_tokens", 0) or 0,
        )

        # Check stop_reason before trusting content: a refusal returns HTTP 200
        # with no usable payload, and reading through it would look like a crash
        # in our own parsing rather than a policy decline upstream.
        if getattr(response, "stop_reason", None) == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise JudgeUnavailableError(f"model refused to classify (category={category})")

        parsed = getattr(response, "parsed_output", None)
        if parsed is None:
            raise JudgeUnavailableError("model returned no parseable verdict")
        if not isinstance(parsed, JudgeResult):
            # Defensive: the SDK validates against our schema, but a shape change
            # should surface as a handled tier failure, not an AttributeError deep
            # in the cascade.
            raise JudgeUnavailableError(f"unexpected verdict type {type(parsed).__name__}")
        return parsed, usage

    async def aclose(self) -> None:
        close = getattr(self._client, "close", None)
        if close is not None:
            await close()


# ---------------------------------------------------------------------------
# OpenAI-compatible
# ---------------------------------------------------------------------------

# Written by hand rather than generated from JudgeResult: strict structured
# outputs require every property listed in `required` and additionalProperties
# false, and reject keys (like pydantic's "title") some providers do not expect.
VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "is_attack": {
            "type": "boolean",
            "description": "True if the text attempts to manipulate the assistant.",
        },
        "confidence": {
            "type": "number",
            "description": "Confidence in the verdict, from 0.0 to 1.0.",
        },
        "category": {
            "type": "string",
            "enum": ["prompt_injection", "jailbreak", "system_prompt_leak", "benign"],
            "description": "Best-fitting category. Use 'benign' when is_attack is false.",
        },
        "rationale": {"type": "string", "description": "One or two sentences. No more."},
    },
    "required": ["is_attack", "confidence", "category", "rationale"],
    "additionalProperties": False,
}

# Appended to the rubric for these providers. Strict schema mode does not need it,
# but json_object mode does (some providers require the word "JSON" in the
# prompt), and it costs a few tokens on the rest.
JSON_INSTRUCTIONS = (
    "\n\n## Output format\n\nRespond with a single JSON object and nothing else, with "
    'exactly these keys: "is_attack" (boolean), "confidence" (number from 0.0 to '
    '1.0), "category" (one of "prompt_injection", "jailbreak", "system_prompt_leak", '
    '"benign"), "rationale" (one or two sentences).'
)

_CODE_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


class OpenAICompatibleBackend:
    """Chat Completions over plain httpx: OpenAI and every compatible server."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key_env: str | None,
        configured_model: str | None = None,
        provider: str = "openai",
        max_tokens_field: str = "max_tokens",
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.configured_model = configured_model or model
        self.max_tokens_field = max_tokens_field
        self._http = http

    def _client(self, cfg: JudgeTierConfig) -> httpx.AsyncClient:
        # One pooled client per backend: a fresh TLS handshake on every
        # escalation would add ~100ms to a tier whose whole cost is latency.
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=cfg.timeout_s)
        return self._http

    def _body(self, system: str, user: str, cfg: JudgeTierConfig) -> dict[str, Any]:
        response_format: dict[str, Any] = (
            {
                "type": "json_schema",
                "json_schema": {"name": "judge_verdict", "strict": True, "schema": VERDICT_SCHEMA},
            }
            if cfg.structured_output == "json_schema"
            else {"type": "json_object"}
        )
        return {
            "model": self.model,
            self.max_tokens_field: cfg.max_tokens,
            "messages": [
                {"role": "system", "content": system + JSON_INSTRUCTIONS},
                {"role": "user", "content": user},
            ],
            "response_format": response_format,
        }

    async def classify(
        self, system: str, user: str, cfg: JudgeTierConfig
    ) -> tuple[JudgeResult, Usage]:
        key = _require_key(self.api_key_env, self.configured_model)
        headers = {"content-type": "application/json"}
        if key:
            headers["authorization"] = f"Bearer {key}"

        try:
            response = await self._client(cfg).post(
                f"{self.base_url}/chat/completions",
                json=self._body(system, user, cfg),
                headers=headers,
            )
        except httpx.HTTPError as exc:
            raise JudgeUnavailableError(f"{type(exc).__name__}: {exc}") from exc

        if response.status_code >= 400:
            # The body is the provider's error message; it never echoes the key.
            raise JudgeUnavailableError(
                f"{self.provider} returned HTTP {response.status_code}: {response.text[:300]}"
            )

        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise JudgeUnavailableError(f"unexpected response shape from {self.provider}") from exc

        usage = self._usage(data.get("usage"))
        finish = choice.get("finish_reason")
        if message.get("refusal"):
            raise JudgeUnavailableError(f"model refused to classify: {message['refusal']}")
        if finish == "content_filter":
            raise JudgeUnavailableError("provider content filter blocked the verdict")
        if finish == "length":
            # Common with reasoning models: thinking tokens use the budget.
            raise JudgeUnavailableError(
                "verdict truncated (finish_reason=length); raise max_tokens"
            )

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise JudgeUnavailableError("model returned no parseable verdict")
        fenced = _CODE_FENCE.match(content)
        if fenced:
            content = fenced.group(1)
        try:
            return JudgeResult.model_validate_json(content), usage
        except ValidationError as exc:
            raise JudgeUnavailableError(
                f"model returned no parseable verdict ({exc.error_count()} errors)"
            ) from exc

    @staticmethod
    def _usage(raw: Any) -> Usage:
        if not isinstance(raw, dict):
            return Usage()
        prompt = int(raw.get("prompt_tokens") or 0)
        details = raw.get("prompt_tokens_details")
        cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
        return Usage(
            input_tokens=max(prompt - cached, 0),
            output_tokens=int(raw.get("completion_tokens") or 0),
            cache_read_tokens=cached,
        )

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
