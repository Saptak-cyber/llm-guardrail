"""The proxy gateway.

A caller points their SDK's ``base_url`` here and changes nothing else. Requests
are scanned, PII-redacted, forwarded upstream, and the response is scanned and
re-hydrated on the way back.

**Credentials are never held by the proxy.** The caller's own ``x-api-key`` /
``Authorization`` header is forwarded verbatim. That keeps this from becoming a
credential store -- a compromised gateway leaks traffic, not everyone's keys --
and it means multi-tenant use needs no key management here at all.

Also exposed:

- ``POST /v1/scan`` -- detection only, no upstream call and no credentials
  required. This is the endpoint to hit from tests, benchmarks, or a demo.
- ``GET /metrics``, ``GET /healthz``, ``GET /readyz``
- ``GET /dashboard`` plus a live SSE feed
"""

from __future__ import annotations

import json
import logging
import secrets
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from guardrail.config import Settings
from guardrail.detect.base import Action, DetectionContext, Direction, Verdict
from guardrail.detect.cascade import Cascade, ScanItem
from guardrail.detect.judge_backends import judge_key_configured
from guardrail.detect.leak import canary_for, canary_instruction
from guardrail.obs.events import DecisionEvent, EventFeed
from guardrail.obs.metrics import Metrics
from guardrail.policy.loader import PolicyStore
from guardrail.policy.schema import Policy
from guardrail.proxy.adapters import (
    APIFormat,
    TextNode,
    extract_response_texts,
    extract_stream_text,
    get_at,
    is_history,
    iter_text_nodes,
    last_assistant_index,
    rewrite_stream_text,
    set_at,
)
from guardrail.proxy.streaming import StreamScanner
from guardrail.redact.vault import Vault

logger = logging.getLogger(__name__)

__all__ = ["create_app"]

# Hop-by-hop and length-dependent headers must not be forwarded: we may change the
# body (redaction shortens or lengthens it), so a stale Content-Length would
# corrupt the request, and Host must reflect the upstream.
_STRIP_REQUEST_HEADERS = frozenset(
    {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "accept-encoding"}
)
_STRIP_RESPONSE_HEADERS = frozenset(
    {"content-length", "content-encoding", "connection", "keep-alive", "transfer-encoding"}
)


def _blocked_response(verdict: Verdict, fmt: APIFormat, request_id: str) -> JSONResponse:
    """Return a provider-shaped error so existing client error handling works.

    A caller's SDK already knows how to parse this envelope; inventing our own
    shape would surface as an unhelpful parse error inside their client rather
    than a readable message.
    """
    reasons = [
        {
            "rule": f.rule_id,
            "category": f.category.value,
            "severity": f.severity.value,
            "message": f.message,
        }
        for f in verdict.findings
    ]
    detail = {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": (
                "Request blocked by guardrail policy: "
                + "; ".join(r["message"] for r in reasons[:3])
            ),
            "guardrail": {
                "request_id": request_id,
                "action": verdict.action.name.lower(),
                "decided_by": verdict.tier.value,
                "score": round(verdict.score, 4),
                "findings": reasons,
            },
        },
    }
    if fmt is APIFormat.OPENAI:
        detail = {
            "error": {
                "message": detail["error"]["message"],  # type: ignore[index]
                "type": "invalid_request_error",
                "code": "guardrail_blocked",
                "guardrail": detail["error"]["guardrail"],  # type: ignore[index]
            }
        }
    return JSONResponse(status_code=403, content=detail)


_SYSTEM_ROLES = frozenset({"system", "developer"})
_TOOL_ROLES = frozenset({"tool", "function"})


class RateLimiter:
    """Per-key token bucket for the public demo. In-process and approximate.

    Good enough to stop one visitor from monopolising a small shared instance;
    not a substitute for a real limiter in front of a production deployment.
    """

    _MAX_KEYS = 10_000

    def __init__(self, per_minute: int) -> None:
        self.capacity = float(per_minute)
        self.refill_per_s = per_minute / 60.0
        self._buckets: dict[str, tuple[float, float]] = {}

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        tokens, last = self._buckets.get(key, (self.capacity, now))
        tokens = min(self.capacity, tokens + (now - last) * self.refill_per_s)
        if len(self._buckets) >= self._MAX_KEYS and key not in self._buckets:
            # Bound memory under a flood of distinct addresses: start over rather
            # than grow without limit. Briefly permissive, never unbounded.
            self._buckets.clear()
        if tokens < 1.0:
            self._buckets[key] = (tokens, now)
            return False
        self._buckets[key] = (tokens - 1.0, now)
        return True


def _client_key(request: Request) -> str:
    # Behind a hosting proxy (as on Hugging Face Spaces) the peer is the proxy, so
    # use the first X-Forwarded-For hop. It is spoofable, which is acceptable for a
    # courtesy rate limit and nothing else.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@dataclass
class RequestScan:
    """What scanning a request body produced."""

    verdict: Verdict
    rewrites: list[tuple[Any, str]] = field(default_factory=list)
    """(path, redacted text) pairs, applied only if the request is forwarded."""

    system_nodes: list[TextNode] = field(default_factory=list)
    """Application-authored system prompt nodes, with their original text."""


class Gateway:
    """Holds the long-lived objects a request handler needs."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.store = (
            PolicyStore.from_path(self.settings.policy_path, self._apply_settings)
            if self.settings.policy_path
            else PolicyStore(Policy(), transform=self._apply_settings)
        )
        self.cascade = Cascade(self.store)
        self.metrics = Metrics()
        self.feed = EventFeed(maxlen=self.settings.event_feed_size)
        self.client: httpx.AsyncClient | None = None
        self.limiter = RateLimiter(self.settings.demo_rate_per_minute)

        configured = self.settings.canary_secret
        if configured is not None:
            self.canary_secret = configured.get_secret_value().encode("utf-8")
        else:
            # Works, but each process mints its own secret, so N workers produce N
            # different canaries for one system prompt -- N prompt-cache prefixes
            # at the provider instead of one.
            self.canary_secret = secrets.token_bytes(32)
            logger.warning(
                "GUARDRAIL_CANARY_SECRET is not set; using a per-process canary secret. "
                "Set it so every worker plants the same canary and provider prompt "
                "caching sees one system prompt, not one per worker."
            )

    def _apply_settings(self, policy: Policy) -> Policy:
        """Deployment settings that win over the policy file, on every (re)load."""
        judge = policy.judge
        if self.settings.judge_model:
            judge = judge.model_copy(update={"model": self.settings.judge_model})
        if self.settings.demo_mode and judge.enabled and not judge_key_configured(judge):
            # A public demo with no key would fail open on every escalation and
            # mark every such result "degraded". Say so once, up front.
            logger.warning("demo mode: no API key for judge model %r; judge disabled", judge.model)
            judge = judge.model_copy(update={"enabled": False})
        return policy if judge is policy.judge else policy.model_copy(update={"judge": judge})

    def upstream_base(self, fmt: APIFormat) -> str:
        return (
            self.settings.anthropic_base_url
            if fmt is APIFormat.ANTHROPIC
            else self.settings.openai_base_url
        ).rstrip("/")

    async def scan_request(
        self, payload: dict[str, Any], fmt: APIFormat, ctx: DetectionContext
    ) -> RequestScan:
        """Run detection over every text node; return the merged verdict + rewrites.

        Rewrites are collected rather than applied immediately so that a block
        decision leaves the payload untouched -- there is no half-redacted body to
        reason about if we never forward it.

        User and tool text gets the injection path; application-authored text (the
        system prompt) gets PII redaction only, so the developer's own instructions
        are never accused of injection. Nodes are scanned concurrently by
        ``Cascade.check_many``; messages before the latest assistant turn are
        marked as history for ``history_scan: light``.
        """
        nodes = [n for n in iter_text_nodes(payload, fmt) if n.text.strip()]
        last_assistant = last_assistant_index(payload)
        items = [
            ScanItem(
                text=n.text,
                untrusted=n.untrusted,
                source="tool" if n.role in _TOOL_ROLES else "user",
                history=is_history(n, last_assistant),
            )
            for n in nodes
        ]
        verdicts = await self.cascade.check_many(items, ctx)

        scan = RequestScan(
            verdict=Verdict(action=Action.ALLOW, tiers_run=()),
            system_nodes=[n for n in nodes if n.role in _SYSTEM_ROLES],
        )
        for node, verdict in zip(nodes, verdicts, strict=True):
            scan.verdict = scan.verdict.merge(verdict)
            if verdict.text is not None and verdict.text != node.text:
                scan.rewrites.append((node.path, verdict.text))
        return scan

    def plant_canary(
        self,
        payload: dict[str, Any],
        system_nodes: list[TextNode],
        ctx: DetectionContext,
        policy: Policy,
    ) -> None:
        """Record the system prompt for leak detection and append the canary.

        Runs after PII rewrites are applied, so ``system_prompt`` is the text the
        model actually sees. The canary is derived from the *original* prompt, so
        it does not change when placeholder numbering does.
        """
        if not system_nodes:
            return
        ctx.metadata["system_prompt"] = "\n".join(
            str(get_at(payload, n.path)) for n in system_nodes
        )
        if not policy.leak.canary:
            return
        canary = canary_for("\n".join(n.text for n in system_nodes), self.canary_secret)
        last = system_nodes[-1]
        set_at(payload, last.path, str(get_at(payload, last.path)) + canary_instruction(canary))
        ctx.metadata["canary"] = canary


def create_app(settings: Settings | None = None) -> FastAPI:
    gw = Gateway(settings)
    s = gw.settings

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=getattr(logging, s.log_level.upper(), logging.INFO))
        gw.client = httpx.AsyncClient(
            timeout=httpx.Timeout(s.upstream_timeout_s, connect=s.upstream_connect_timeout_s),
            follow_redirects=False,
        )
        if s.watch_policy:
            gw.store.start_watching()
        gw.metrics.policy_generation.set(gw.store.generation)

        if s.preload_classifier and gw.store.current.classifier.enabled:
            try:
                await gw.cascade.classifier.ensure_loaded()
                gw.metrics.classifier_loaded.set(1)
            except Exception:
                # Startup must not fail because a model is unavailable; the
                # classifier tier fails open per policy at request time.
                logger.exception("classifier preload failed; continuing")
                gw.metrics.classifier_loaded.set(0)
        try:
            yield
        finally:
            await gw.store.stop_watching()
            # getattr: tests swap in stub judges that hold no connections.
            close_judge = getattr(gw.cascade.judge, "aclose", None)
            if close_judge is not None:
                await close_judge()
            if gw.client is not None:
                await gw.client.aclose()

    app = FastAPI(
        title="llm-guardrail",
        description="Prompt-injection detection, PII redaction, and I/O filtering for LLM APIs.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.gateway = gw

    # -- health & metrics ---------------------------------------------------

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        """Liveness: the process is up. Deliberately does not touch the model."""
        return {"status": "ok", "policy_generation": gw.store.generation}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        """Readiness: reflects whether detection is fully available.

        Reports degraded (503) when the classifier is configured but unloadable,
        so a rollout does not shift traffic onto an instance running with reduced
        coverage.
        """
        policy = gw.store.current
        classifier_ok = (not policy.classifier.enabled) or gw.cascade.classifier.loaded
        body = {
            "status": "ready" if classifier_ok else "degraded",
            "classifier_enabled": policy.classifier.enabled,
            "classifier_loaded": gw.cascade.classifier.loaded,
            "policy": policy.name,
            "policy_generation": gw.store.generation,
            "policy_reload_failures": gw.store.reload_failures,
        }
        return JSONResponse(status_code=200 if classifier_ok else 503, content=body)

    if s.enable_metrics:

        @app.get("/metrics")
        async def metrics() -> Response:
            gw.metrics.sync_cascade(gw.cascade.stats)
            gw.metrics.record_judge_usage(gw.cascade.judge.usage_stats)
            gw.metrics.classifier_loaded.set(1 if gw.cascade.classifier.loaded else 0)
            gw.metrics.policy_generation.set(gw.store.generation)
            return Response(generate_latest(gw.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    # -- detection-only endpoint -------------------------------------------

    @app.post("/v1/scan")
    async def scan(request: Request) -> JSONResponse:
        """Run detection on raw text. No upstream call, no credentials needed.

        Body: ``{"text": "...", "direction": "input"|"output",
        "source": "user"|"tool", "system_prompt": "..."}``. ``source`` tells the
        judge where input text came from; ``system_prompt`` enables overlap leak
        detection on output text.
        """
        if s.demo_mode and not gw.limiter.allow(_client_key(request)):
            return JSONResponse(
                status_code=429,
                content={"error": "rate limit: try again in a few seconds"},
                headers={"retry-after": "5"},
            )
        body = await request.json()
        text = body.get("text")
        if not isinstance(text, str):
            return JSONResponse(status_code=400, content={"error": "field 'text' must be a string"})
        if s.demo_mode and len(text) > s.demo_max_chars:
            return JSONResponse(
                status_code=413,
                content={"error": f"demo accepts up to {s.demo_max_chars} characters"},
            )

        direction = Direction.OUTPUT if body.get("direction") == "output" else Direction.INPUT
        request_id = str(uuid.uuid4())
        vault = Vault()
        metadata: dict[str, Any] = {"source": "tool" if body.get("source") == "tool" else "user"}
        system_prompt = body.get("system_prompt")
        if isinstance(system_prompt, str) and system_prompt:
            metadata["system_prompt"] = system_prompt
        ctx = DetectionContext(
            direction, request_id, gw.store.current, vault=vault, metadata=metadata
        )

        verdict = await gw.cascade.check(text, ctx)
        event = DecisionEvent.from_verdict(verdict, text, request_id, direction.value)
        gw.feed.publish(event)
        gw.metrics.record_verdict(verdict, direction.value)

        return JSONResponse(
            content={
                "request_id": request_id,
                "action": verdict.action.name.lower(),
                "score": round(verdict.score, 4),
                "decided_by": verdict.tier.value,
                "tiers_run": [t.value for t in verdict.tiers_run],
                "latency_ms": round(verdict.latency_ms, 3),
                "degraded": verdict.degraded,
                "redacted_text": verdict.text,
                # Built explicitly rather than via __dict__: Finding uses
                # slots=True and has no instance dict. Excerpts go through
                # redacted_excerpt so a PII value never reaches the caller.
                "findings": [
                    {
                        "rule_id": f.rule_id,
                        "category": f.category.value,
                        "severity": f.severity.value,
                        "message": f.message,
                        "confidence": round(f.confidence, 4),
                        "span": list(f.span) if f.span else None,
                        "tier": f.tier.value,
                        "excerpt": f.redacted_excerpt(text),
                    }
                    for f in verdict.findings
                ],
            }
        )

    # -- proxy routes -------------------------------------------------------

    async def handle(request: Request, fmt: APIFormat, upstream_path: str) -> Response:
        if s.demo_mode:
            # A public demo must not forward traffic anywhere: it would be an open
            # relay for anyone's API key, on someone else's server.
            return JSONResponse(
                status_code=403,
                content={"error": "proxy routes are disabled in demo mode; use /v1/scan"},
            )
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())

        raw = await request.body()
        if len(raw) > s.max_body_bytes:
            return JSONResponse(status_code=413, content={"error": "request body too large"})
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return JSONResponse(status_code=400, content={"error": "body is not valid JSON"})
        if not isinstance(payload, dict):
            return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})

        policy = gw.store.current
        vault = Vault()
        ctx = DetectionContext(Direction.INPUT, request_id, policy, vault=vault)

        scanned = await gw.scan_request(payload, fmt, ctx)
        verdict = scanned.verdict
        gw.metrics.record_verdict(verdict, Direction.INPUT.value)
        gw.feed.publish(
            DecisionEvent.from_verdict(verdict, raw.decode("utf-8", "replace"), request_id, "input")
        )

        if verdict.action.blocks:
            return _blocked_response(verdict, fmt, request_id)

        for path, new_text in scanned.rewrites:
            set_at(payload, path, new_text)
        gw.plant_canary(payload, scanned.system_nodes, ctx, policy)

        headers = {
            k: v for k, v in request.headers.items() if k.lower() not in _STRIP_REQUEST_HEADERS
        }
        url = f"{gw.upstream_base(fmt)}{upstream_path}"
        streaming = bool(payload.get("stream"))
        assert gw.client is not None

        if streaming:
            return StreamingResponse(
                _proxy_stream(gw, url, headers, payload, fmt, ctx, vault, request_id),
                media_type="text/event-stream",
                headers={"cache-control": "no-cache", "x-guardrail-request-id": request_id},
            )

        try:
            upstream = await gw.client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException:
            gw.metrics.upstream_errors.labels(kind="timeout").inc()
            return JSONResponse(status_code=504, content={"error": "upstream timeout"})
        except httpx.HTTPError as exc:
            gw.metrics.upstream_errors.labels(kind=type(exc).__name__).inc()
            return JSONResponse(status_code=502, content={"error": f"upstream error: {exc}"})

        return await _handle_response(gw, upstream, fmt, ctx, vault, request_id)

    @app.post("/v1/messages")
    async def anthropic_messages(request: Request) -> Response:
        return await handle(request, APIFormat.ANTHROPIC, "/v1/messages")

    @app.post("/v1/chat/completions")
    async def openai_chat(request: Request) -> Response:
        return await handle(request, APIFormat.OPENAI, "/v1/chat/completions")

    # -- dashboard ----------------------------------------------------------

    if s.enable_dashboard:

        @app.get("/api/events")
        async def api_events(limit: int = 100) -> dict[str, Any]:
            stats = gw.cascade.stats
            return {
                "events": [e.to_dict() for e in gw.feed.recent(limit)],
                "stats": {
                    "total": stats.total,
                    "blocked": stats.blocked,
                    "redacted": stats.redacted,
                    "degraded": stats.degraded,
                    "escalation_rate": round(stats.escalation_rate, 4),
                    "short_circuit_rate": round(stats.short_circuit_rate, 4),
                    "decided_by": stats.decided_by,
                },
            }

        @app.get("/api/events/stream")
        async def api_events_stream() -> StreamingResponse:
            async def gen() -> AsyncIterator[str]:
                queue = gw.feed.subscribe()
                try:
                    while True:
                        event = await queue.get()
                        yield f"data: {json.dumps(event.to_dict())}\n\n"
                finally:
                    gw.feed.unsubscribe(queue)

            return StreamingResponse(gen(), media_type="text/event-stream")

        @app.get("/dashboard", response_class=HTMLResponse)
        async def dashboard() -> HTMLResponse:
            from guardrail.obs.dashboard import DASHBOARD_HTML

            return HTMLResponse(DASHBOARD_HTML)

    # -- playground ---------------------------------------------------------

    @app.get("/playground", response_class=HTMLResponse)
    async def playground() -> HTMLResponse:
        from guardrail.obs.playground import PLAYGROUND_HTML

        return HTMLResponse(PLAYGROUND_HTML)

    @app.get("/", response_model=None)
    async def root() -> HTMLResponse | PlainTextResponse:
        if s.demo_mode:
            return await playground()
        return PlainTextResponse(
            "llm-guardrail\n\n"
            "POST /v1/messages          Anthropic-compatible proxy\n"
            "POST /v1/chat/completions  OpenAI-compatible proxy\n"
            "POST /v1/scan              detection only (no upstream, no key)\n"
            "GET  /playground           try detection in the browser\n"
            "GET  /dashboard            live decision feed\n"
            "GET  /metrics              Prometheus\n"
            "GET  /healthz /readyz      health\n"
        )

    return app


# -- response handling -------------------------------------------------------


async def _handle_response(
    gw: Gateway,
    upstream: httpx.Response,
    fmt: APIFormat,
    ctx: DetectionContext,
    vault: Vault,
    request_id: str,
) -> Response:
    """Scan and re-hydrate a non-streaming upstream response."""
    headers = {
        k: v for k, v in upstream.headers.items() if k.lower() not in _STRIP_RESPONSE_HEADERS
    }
    headers["x-guardrail-request-id"] = request_id

    if upstream.status_code >= 400:
        # Pass provider errors through untouched; rewriting them would hide the
        # real cause from the caller's error handling.
        return Response(
            content=upstream.content,
            status_code=upstream.status_code,
            headers=headers,
            media_type=upstream.headers.get("content-type"),
        )

    try:
        payload = upstream.json()
    except ValueError:
        return Response(content=upstream.content, status_code=upstream.status_code, headers=headers)

    policy = gw.store.current
    # Carries the system prompt and canary recorded on the way in.
    out_ctx = DetectionContext(
        Direction.OUTPUT, request_id, policy, vault=vault, metadata=dict(ctx.metadata)
    )
    merged = Verdict(action=Action.ALLOW, tiers_run=())

    for path, text in extract_response_texts(payload, fmt):
        if policy.scan_output:
            verdict = await gw.cascade.check(text, out_ctx)
            merged = merged.merge(verdict)
            if verdict.action.blocks:
                gw.metrics.record_verdict(verdict, Direction.OUTPUT.value)
                gw.feed.publish(DecisionEvent.from_verdict(verdict, text, request_id, "output"))
                return _blocked_response(verdict, fmt, request_id)

        if policy.pii.reversible and vault:
            set_at(payload, path, vault.rehydrate(text))

    if merged.tiers_run:
        gw.metrics.record_verdict(merged, Direction.OUTPUT.value)
    if vault.rehydrated_count:
        gw.metrics.rehydrations.inc(vault.rehydrated_count)

    return JSONResponse(content=payload, status_code=upstream.status_code, headers=headers)


async def _proxy_stream(
    gw: Gateway,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    fmt: APIFormat,
    ctx: DetectionContext,
    vault: Vault,
    request_id: str,
) -> AsyncIterator[bytes]:
    """Stream upstream SSE through the look-behind scanner.

    Text deltas are rewritten to carry only released text; non-text events pass
    through unchanged so the client's stream state machine stays valid. On a
    violation we emit an error event and stop, leaving the offending text unsent.
    """
    policy = gw.store.current
    out_ctx = DetectionContext(
        Direction.OUTPUT, request_id, policy, vault=vault, metadata=dict(ctx.metadata)
    )

    async def full_scan(text: str) -> Verdict:
        # Partial scans of one response are not separate requests: keep them out
        # of the cascade's request statistics.
        return await gw.cascade.check(text, out_ctx, record=False)

    scanner = StreamScanner(
        ctx=out_ctx,
        policy=policy,
        rules=gw.cascade.rules,
        vault=vault if policy.pii.reversible else None,
        leak=gw.cascade.leak,
        full_scan=full_scan,
    )
    assert gw.client is not None

    def sse(event_name: str | None, data: dict[str, Any]) -> bytes:
        prefix = f"event: {event_name}\n" if event_name else ""
        return f"{prefix}data: {json.dumps(data)}\n\n".encode()

    try:
        async with gw.client.stream("POST", url, json=payload, headers=headers) as upstream:
            if upstream.status_code >= 400:
                body = await upstream.aread()
                yield body
                return

            event_name: str | None = None

            async for line in upstream.aiter_lines():
                if line.startswith("event:"):
                    event_name = line.removeprefix("event:").strip()
                    continue
                if not line.startswith("data:"):
                    # Blank separator lines and comments: forward verbatim so we
                    # do not alter framing.
                    if line:
                        yield f"{line}\n".encode()
                    continue

                raw = line.removeprefix("data:").strip()
                if raw == "[DONE]":
                    result = await scanner.flush()
                    if result.verdict is not None and result.verdict.action.blocks:
                        gw.metrics.stream_terminations.inc()
                        yield sse("error", _stream_violation(result.verdict, request_id))
                        return
                    if result.release:
                        yield sse(event_name, _delta_event(fmt, result.release))
                    yield b"data: [DONE]\n\n"
                    return

                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    yield f"{line}\n\n".encode()
                    continue

                text = extract_stream_text(event, fmt)
                if text is None:
                    yield sse(event_name, event)
                    continue

                result = await scanner.feed(text)
                if result.verdict is not None and result.verdict.action.blocks:
                    gw.metrics.stream_terminations.inc()
                    gw.feed.publish(
                        DecisionEvent.from_verdict(result.verdict, text, request_id, "output")
                    )
                    yield sse("error", _stream_violation(result.verdict, request_id))
                    return

                if result.release:
                    yield sse(event_name, rewrite_stream_text(event, fmt, result.release))
                # An empty release means the window is still filling; emitting an
                # empty delta would be valid but noisy, so we simply hold.

            # Upstream ended without [DONE].
            result = await scanner.flush()
            if result.verdict is not None and result.verdict.action.blocks:
                gw.metrics.stream_terminations.inc()
                yield sse("error", _stream_violation(result.verdict, request_id))
                return
            if result.release:
                yield sse(None, _delta_event(fmt, result.release))

    except httpx.TimeoutException:
        gw.metrics.upstream_errors.labels(kind="timeout").inc()
        yield sse(
            "error",
            {"type": "error", "error": {"type": "timeout_error", "message": "upstream timeout"}},
        )
    except httpx.HTTPError as exc:
        gw.metrics.upstream_errors.labels(kind=type(exc).__name__).inc()
        yield sse("error", {"type": "error", "error": {"type": "api_error", "message": str(exc)}})
    finally:
        if vault.rehydrated_count:
            gw.metrics.rehydrations.inc(vault.rehydrated_count)


def _delta_event(fmt: APIFormat, text: str) -> dict[str, Any]:
    if fmt is APIFormat.ANTHROPIC:
        return {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text},
        }
    return {"choices": [{"index": 0, "delta": {"content": text}}]}


def _stream_violation(verdict: Verdict, request_id: str) -> dict[str, Any]:
    return {
        "type": "error",
        "error": {
            "type": "guardrail_blocked",
            "message": "Response terminated by guardrail policy.",
            "guardrail": {
                "request_id": request_id,
                "decided_by": verdict.tier.value,
                "findings": [
                    {"rule": f.rule_id, "category": f.category.value, "message": f.message}
                    for f in verdict.findings
                ],
            },
        },
    }


app = create_app()
"""Module-level app for ``uvicorn guardrail.proxy.app:app``."""
