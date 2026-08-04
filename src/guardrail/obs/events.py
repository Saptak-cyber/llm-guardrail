"""Bounded in-memory feed of recent decisions.

Powers the dashboard and gives a live view without a log pipeline. Two properties
are non-negotiable:

**Bounded.** A ``deque`` with ``maxlen`` -- a busy gateway must not accumulate
decision records until it dies.

**Redacted.** Records are built with ``Finding.redacted_excerpt``, never the raw
matched value. A dashboard that displays the credit card it just caught has
relocated the leak into a browser tab and a screenshot. For non-PII findings the
excerpt is shown, because seeing the actual injection attempt is the point.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

from guardrail.detect.base import Verdict

__all__ = ["DecisionEvent", "EventFeed"]


@dataclass(frozen=True, slots=True)
class FindingSummary:
    rule_id: str
    category: str
    severity: str
    confidence: float
    excerpt: str
    """Already redacted for PII and secret categories."""


@dataclass(frozen=True, slots=True)
class DecisionEvent:
    ts: float
    request_id: str
    direction: str
    action: str
    decided_by: str
    score: float
    latency_ms: float
    tiers_run: list[str]
    findings: list[FindingSummary]
    degraded: bool
    error: str | None = None

    @classmethod
    def from_verdict(
        cls, verdict: Verdict, text: str, request_id: str, direction: str
    ) -> DecisionEvent:
        return cls(
            ts=time.time(),
            request_id=request_id,
            direction=direction,
            action=verdict.action.name.lower(),
            decided_by=verdict.tier.value,
            score=round(verdict.score, 4),
            latency_ms=round(verdict.latency_ms, 3),
            tiers_run=[t.value for t in verdict.tiers_run],
            findings=[
                FindingSummary(
                    rule_id=f.rule_id,
                    category=f.category.value,
                    severity=f.severity.value,
                    confidence=round(f.confidence, 3),
                    excerpt=f.redacted_excerpt(text),
                )
                for f in verdict.findings
            ],
            degraded=verdict.degraded,
            error=verdict.error,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EventFeed:
    """Ring buffer plus fan-out to connected dashboard clients."""

    maxlen: int = 500
    _events: deque[DecisionEvent] = field(init=False)
    _subscribers: set[asyncio.Queue[DecisionEvent]] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        self._events = deque(maxlen=self.maxlen)

    def publish(self, event: DecisionEvent) -> None:
        self._events.append(event)
        for queue in list(self._subscribers):
            # A slow dashboard client must never apply backpressure to request
            # handling. Drop the event for that subscriber instead.
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(event)

    def recent(self, limit: int = 100) -> list[DecisionEvent]:
        items = list(self._events)[-limit:]
        items.reverse()
        return items

    def subscribe(self) -> asyncio.Queue[DecisionEvent]:
        queue: asyncio.Queue[DecisionEvent] = asyncio.Queue(maxsize=64)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[DecisionEvent]) -> None:
        self._subscribers.discard(queue)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)
