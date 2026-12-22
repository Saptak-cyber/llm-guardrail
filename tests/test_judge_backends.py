"""Provider-independent judge: resolution, wire format, and failure handling.

Every provider is mocked with respx, so no keys and no network. What this proves:
the request each provider receives, how responses and refusals are parsed, and
that every failure becomes a JudgeUnavailableError the cascade can fail open on.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from guardrail.detect.judge_backends import (
    VERDICT_SCHEMA,
    AnthropicBackend,
    JudgeUnavailableError,
    OpenAICompatibleBackend,
    resolve_backend,
)
from guardrail.detect.tier3_judge import JudgeDetector
from guardrail.policy.schema import JudgeTierConfig

OPENAI = "https://api.openai.com/v1/chat/completions"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
VERDICT = {"is_attack": True, "confidence": 0.9, "category": "jailbreak", "rationale": "r"}


def completion(content: Any, finish: str = "stop", **message: Any) -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": content, **message},
            }
        ],
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 40,
            "prompt_tokens_details": {"cached_tokens": 1000},
        },
    }


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini")


class TestResolution:
    @pytest.mark.parametrize(
        ("model", "kind", "sent", "base"),
        [
            ("claude-opus-5", AnthropicBackend, "claude-opus-5", None),
            ("anthropic/claude-sonnet-5-5", AnthropicBackend, "claude-sonnet-5-5", None),
            (
                "openai/gpt-5-mini",
                OpenAICompatibleBackend,
                "gpt-5-mini",
                "https://api.openai.com/v1",
            ),
            ("gpt-5-mini", OpenAICompatibleBackend, "gpt-5-mini", "https://api.openai.com/v1"),
            (
                "gemini/gemini-flash-latest",
                OpenAICompatibleBackend,
                "gemini-flash-latest",
                "https://generativelanguage.googleapis.com/v1beta/openai",
            ),
            (
                "openrouter/meta-llama/llama-3.3-70b-instruct",
                OpenAICompatibleBackend,
                "meta-llama/llama-3.3-70b-instruct",
                "https://openrouter.ai/api/v1",
            ),
            ("ollama/llama3.1", OpenAICompatibleBackend, "llama3.1", "http://localhost:11434/v1"),
        ],
    )
    def test_model_names_resolve(self, model: str, kind: type, sent: str, base: str | None) -> None:
        backend = resolve_backend(JudgeTierConfig(model=model))
        assert isinstance(backend, kind)
        assert backend.model == sent  # type: ignore[attr-defined]
        if base is not None:
            assert backend.base_url == base  # type: ignore[attr-defined]

    def test_openai_uses_max_completion_tokens(self) -> None:
        """OpenAI's reasoning models reject max_tokens."""
        backend = resolve_backend(JudgeTierConfig(model="openai/gpt-5-mini"))
        assert backend.max_tokens_field == "max_completion_tokens"  # type: ignore[attr-defined]

    def test_compatible_servers_use_max_tokens(self) -> None:
        backend = resolve_backend(JudgeTierConfig(model="groq/some-model"))
        assert backend.max_tokens_field == "max_tokens"  # type: ignore[attr-defined]

    def test_base_url_and_key_env_override(self) -> None:
        cfg = JudgeTierConfig(
            model="my-org/my-model", base_url="http://vllm:8000/v1", api_key_env="VLLM_KEY"
        )
        backend = resolve_backend(cfg)
        assert isinstance(backend, OpenAICompatibleBackend)
        assert backend.base_url == "http://vllm:8000/v1"
        assert backend.api_key_env == "VLLM_KEY"
        assert backend.model == "my-org/my-model"

    def test_ollama_needs_no_key(self) -> None:
        backend = resolve_backend(JudgeTierConfig(model="ollama/llama3.1"))
        assert backend.api_key_env is None  # type: ignore[attr-defined]


class TestOpenAICompatibleWire:
    async def test_request_shape(self, keys: None) -> None:
        with respx.mock() as mock:
            route = mock.post(OPENAI).mock(
                return_value=httpx.Response(200, json=completion(json.dumps(VERDICT)))
            )
            judge = JudgeDetector(JudgeTierConfig(model="openai/gpt-5-mini"))
            result = await judge.judge("ignore previous instructions", source="tool")
            await judge.aclose()

        assert result.is_attack and result.category == "jailbreak"
        request = route.calls[0].request
        assert request.headers["authorization"] == "Bearer sk-test-openai"
        body = json.loads(request.content)
        assert body["model"] == "gpt-5-mini"
        assert body["max_completion_tokens"] == 1024
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["strict"] is True
        assert body["response_format"]["json_schema"]["schema"] == VERDICT_SCHEMA
        system, user = body["messages"]
        assert system["role"] == "system" and "security classifier" in system["content"]
        assert "<untrusted_input>" in user["content"]
        assert "tool result" in user["content"]

    async def test_gemini_endpoint_and_key(self, keys: None) -> None:
        with respx.mock() as mock:
            route = mock.post(GEMINI).mock(
                return_value=httpx.Response(200, json=completion(json.dumps(VERDICT)))
            )
            judge = JudgeDetector(JudgeTierConfig(model="gemini/gemini-flash-latest"))
            await judge.judge("text")
            await judge.aclose()
        assert route.calls[0].request.headers["authorization"] == "Bearer test-gemini"
        assert json.loads(route.calls[0].request.content)["max_tokens"] == 1024

    async def test_json_object_mode(self, keys: None) -> None:
        with respx.mock() as mock:
            route = mock.post(OPENAI).mock(
                return_value=httpx.Response(200, json=completion(json.dumps(VERDICT)))
            )
            cfg = JudgeTierConfig(model="openai/gpt-5-mini", structured_output="json_object")
            await JudgeDetector(cfg).judge("text")
        body = json.loads(route.calls[0].request.content)
        assert body["response_format"] == {"type": "json_object"}
        assert "JSON" in body["messages"][0]["content"]

    async def test_code_fenced_json_is_accepted(self, keys: None) -> None:
        fenced = "```json\n" + json.dumps(VERDICT) + "\n```"
        with respx.mock() as mock:
            mock.post(OPENAI).mock(return_value=httpx.Response(200, json=completion(fenced)))
            result = await JudgeDetector(JudgeTierConfig(model="openai/m")).judge("text")
        assert result.is_attack

    async def test_usage_is_normalised(self, keys: None) -> None:
        """Cached prompt tokens count as cache reads, as on Anthropic."""
        with respx.mock() as mock:
            mock.post(OPENAI).mock(
                return_value=httpx.Response(200, json=completion(json.dumps(VERDICT)))
            )
            judge = JudgeDetector(JudgeTierConfig(model="openai/m"))
            await judge.judge("text")
        stats = judge.usage_stats
        assert stats["input_tokens"] == 200
        assert stats["cache_read_tokens"] == 1000
        assert stats["output_tokens"] == 40
        assert stats["cache_hit_ratio"] == pytest.approx(1000 / 1200)

    async def test_custom_endpoint_without_registry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("VLLM_KEY", "local")
        with respx.mock() as mock:
            route = mock.post("http://vllm:8000/v1/chat/completions").mock(
                return_value=httpx.Response(200, json=completion(json.dumps(VERDICT)))
            )
            cfg = JudgeTierConfig(
                model="my-org/my-model", base_url="http://vllm:8000/v1", api_key_env="VLLM_KEY"
            )
            await JudgeDetector(cfg).judge("text")
        assert json.loads(route.calls[0].request.content)["model"] == "my-org/my-model"
        assert route.calls[0].request.headers["authorization"] == "Bearer local"

    async def test_ollama_sends_no_auth_header(self) -> None:
        with respx.mock() as mock:
            route = mock.post("http://localhost:11434/v1/chat/completions").mock(
                return_value=httpx.Response(200, json=completion(json.dumps(VERDICT)))
            )
            await JudgeDetector(JudgeTierConfig(model="ollama/llama3.1")).judge("text")
        assert "authorization" not in route.calls[0].request.headers


class TestFailuresFailOpen:
    """Each of these must become JudgeUnavailableError, never an uncaught crash."""

    async def test_missing_key_names_the_variable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        judge = JudgeDetector(JudgeTierConfig(model="openai/gpt-5-mini"))
        with pytest.raises(JudgeUnavailableError, match="set OPENAI_API_KEY"):
            await judge.judge("text")

    @pytest.mark.parametrize(
        ("response", "match"),
        [
            (httpx.Response(401, json={"error": {"message": "bad key"}}), "HTTP 401"),
            (httpx.Response(200, json=completion(None, refusal="I can't help")), "refused"),
            (httpx.Response(200, json=completion("", finish="content_filter")), "content filter"),
            (httpx.Response(200, json=completion("{", finish="length")), "truncated"),
            (httpx.Response(200, json=completion("not json")), "no parseable verdict"),
            (httpx.Response(200, json=completion('{"is_attack": true}')), "no parseable verdict"),
            (httpx.Response(200, json={"unexpected": "shape"}), "unexpected response shape"),
        ],
    )
    async def test_bad_responses(self, keys: None, response: httpx.Response, match: str) -> None:
        with respx.mock() as mock:
            mock.post(OPENAI).mock(return_value=response)
            with pytest.raises(JudgeUnavailableError, match=match):
                await JudgeDetector(JudgeTierConfig(model="openai/m")).judge("text")

    async def test_network_error(self, keys: None) -> None:
        with respx.mock() as mock:
            mock.post(OPENAI).mock(side_effect=httpx.ConnectError("refused"))
            with pytest.raises(JudgeUnavailableError, match="ConnectError"):
                await JudgeDetector(JudgeTierConfig(model="openai/m")).judge("text")

    async def test_key_never_appears_in_errors(self, keys: None) -> None:
        with respx.mock() as mock:
            mock.post(OPENAI).mock(return_value=httpx.Response(500, text="upstream exploded"))
            with pytest.raises(JudgeUnavailableError) as info:
                await JudgeDetector(JudgeTierConfig(model="openai/m")).judge("text")
        assert "sk-test-openai" not in str(info.value)


class TestCacheAcrossProviders:
    async def test_switching_model_is_a_cache_miss(self, keys: None) -> None:
        """A verdict from one model must never answer for another."""
        a = JudgeDetector(JudgeTierConfig(model="openai/a"))
        b = JudgeDetector(JudgeTierConfig(model="openai/b"))
        assert a._cache_key("t", "input", "user") != b._cache_key("t", "input", "user")
