"""Core detection contracts.

Everything in the detection pipeline speaks in terms of the types defined here.
Tiers are interchangeable precisely because none of them knows what the others
return -- the cascade composes ``Verdict`` objects and nothing else.

These are dataclasses rather than Pydantic models on purpose: they are allocated
on the per-request hot path (Tier 1 alone builds one per rule hit), and we do not
need validation for values we construct ourselves. Pydantic is used at the trust
boundaries instead -- policy files and HTTP payloads.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import IntEnum, StrEnum
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "Action",
    "Category",
    "DetectionContext",
    "Detector",
    "Direction",
    "Finding",
    "Severity",
    "Tier",
    "Timer",
    "Verdict",
]


class Action(IntEnum):
    """What the caller should do about a piece of text.

    Ordered by escalation so that combining verdicts is ``max()``. This is why
    it is an ``IntEnum``: merging the results of several detectors must never
    downgrade a decision, and ordering makes that property structural rather
    than something each call site has to remember.
    """

    ALLOW = 0
    """Nothing found. Pass through untouched."""

    FLAG = 1
    """Suspicious but not actionable. Pass through, but record it."""

    REDACT = 2
    """Content must be transformed before it continues (PII, secrets)."""

    BLOCK = 3
    """Refuse outright. Never forwarded upstream."""

    @property
    def blocks(self) -> bool:
        return self is Action.BLOCK


class Severity(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Category(StrEnum):
    """What kind of problem a finding represents.

    Kept coarse deliberately. These map onto policy knobs and Prometheus labels,
    and an unbounded label set is a metrics cardinality problem.
    """

    PROMPT_INJECTION = "prompt_injection"
    JAILBREAK = "jailbreak"
    SYSTEM_PROMPT_LEAK = "system_prompt_leak"
    PII = "pii"
    SECRET = "secret"  # noqa: S105 - a category name, not a credential
    ENCODED_PAYLOAD = "encoded_payload"
    OBFUSCATION = "obfuscation"


class Tier(StrEnum):
    """Which stage produced a verdict. Drives the escalation-rate metric."""

    RULES = "rules"
    CLASSIFIER = "classifier"
    JUDGE = "judge"
    PII = "pii"
    CASCADE = "cascade"


class Direction(StrEnum):
    INPUT = "input"
    """User -> model. The injection-detection path."""

    OUTPUT = "output"
    """Model -> user. The leak-detection path."""


@dataclass(frozen=True, slots=True)
class Finding:
    """A single piece of evidence.

    ``span`` is a half-open ``(start, end)`` offset into the text that was
    scanned, or ``None`` for whole-text signals such as a classifier score.
    Spans are what make redaction possible, so detectors should provide them
    whenever the evidence is localised.
    """

    rule_id: str
    category: Category
    severity: Severity
    message: str
    confidence: float = 1.0
    span: tuple[int, int] | None = None
    tier: Tier = Tier.RULES

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0,1], got {self.confidence}")
        if self.span is not None:
            start, end = self.span
            if start < 0 or end < start:
                raise ValueError(f"invalid span {self.span}")

    def excerpt(self, text: str, max_len: int = 80) -> str:
        """Return the matched substring, truncated.

        Used for logs and the dashboard feed. Callers must not pass this
        straight through for PII findings -- see ``redacted_excerpt``.
        """
        if self.span is None:
            return ""
        raw = text[self.span[0] : self.span[1]]
        return raw if len(raw) <= max_len else raw[: max_len - 1] + "…"

    def redacted_excerpt(self, text: str, max_len: int = 80) -> str:
        """Excerpt that is always safe to log or render.

        PII and secret findings never reveal their matched value -- only its
        shape. A dashboard that echoes the credit card it just caught has
        moved the leak rather than stopped it.
        """
        if self.category in (Category.PII, Category.SECRET):
            if self.span is None:
                return f"<{self.rule_id}>"
            return f"<{self.rule_id}:{self.span[1] - self.span[0]} chars>"
        return self.excerpt(text, max_len)


@dataclass(frozen=True, slots=True)
class Verdict:
    """The result of running one detector, or of the whole cascade."""

    action: Action
    score: float = 0.0
    """Confidence that the text is malicious, in [0,1]. 0 for non-scoring tiers."""

    findings: tuple[Finding, ...] = ()
    tier: Tier = Tier.CASCADE
    latency_ms: float = 0.0

    tiers_run: tuple[Tier, ...] = ()
    """Every tier that executed. Length > 1 means the request escalated."""

    error: str | None = None
    """Set when a detector failed and the policy's ``on_error`` decided the action.

    A verdict carrying an error is not the same as a clean verdict, even when
    the action is ALLOW -- fail-open must remain visible in metrics, or an
    outage silently looks like a quiet day.
    """

    text: str | None = None
    """Transformed text, when the action is REDACT. ``None`` means unchanged."""

    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def escalated(self) -> bool:
        return len(self.tiers_run) > 1

    @property
    def degraded(self) -> bool:
        return self.error is not None

    def merge(self, other: Verdict) -> Verdict:
        """Combine two verdicts, taking the more severe outcome.

        Used to fold the injection and PII paths together. Because ``Action`` is
        ordered, a REDACT can never mask a BLOCK.
        """
        return Verdict(
            action=max(self.action, other.action),
            score=max(self.score, other.score),
            findings=self.findings + other.findings,
            tier=other.tier if other.action > self.action else self.tier,
            latency_ms=self.latency_ms + other.latency_ms,
            tiers_run=self.tiers_run + tuple(t for t in other.tiers_run if t not in self.tiers_run),
            error=self.error or other.error,
            # Later transformations win: PII redaction runs after injection
            # checks and its output is what should continue downstream.
            text=other.text if other.text is not None else self.text,
            metadata={**self.metadata, **other.metadata},
        )

    def with_tier(self, tier: Tier) -> Verdict:
        return replace(self, tier=tier, tiers_run=self.tiers_run or (tier,))

    @classmethod
    def allow(cls, tier: Tier = Tier.CASCADE, **kw: Any) -> Verdict:
        return cls(action=Action.ALLOW, tier=tier, tiers_run=(tier,), **kw)


@dataclass(slots=True)
class DetectionContext:
    """Per-request state threaded through the pipeline.

    Mutable, unlike the value types above: the PII vault accumulates entries as
    detectors run, and the redaction step on the response path needs to read
    what the request path wrote.
    """

    direction: Direction
    request_id: str
    # Typed as Any to avoid a circular import with guardrail.policy.schema;
    # the cascade always passes a Policy.
    policy: Any = None
    vault: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Detector(Protocol):
    """One stage of the pipeline.

    Detectors must not raise for ordinary "input looks bad" outcomes -- that is
    what ``Verdict`` is for. Exceptions are reserved for genuine faults
    (model failed to load, upstream Timer out), which the cascade converts into
    a policy-driven fail-open or fail-closed decision.
    """

    name: str
    tier: Tier

    async def check(self, text: str, ctx: DetectionContext) -> Verdict: ...


class Timer:
    """Context manager that records wall-clock milliseconds.

    ``time.perf_counter`` rather than ``time.time`` because these numbers end up
    in a latency histogram and published p95s -- a clock adjustment mid-request
    should not show up as a negative duration.
    """

    __slots__ = ("_start", "ms")

    def __init__(self) -> None:
        self.ms: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.ms = (time.perf_counter() - self._start) * 1000.0


def merge_all(verdicts: Sequence[Verdict]) -> Verdict:
    """Fold a sequence of verdicts into one."""
    if not verdicts:
        return Verdict.allow()
    result = verdicts[0]
    for v in verdicts[1:]:
        result = result.merge(v)
    return result
