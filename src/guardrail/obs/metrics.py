"""Prometheus metrics.

Label sets are kept deliberately small. Every distinct label combination is a
separate time series, so putting a rule ID, request ID, or entity value in a label
turns a metrics endpoint into an unbounded memory leak. Rule-level detail belongs
in the event feed, which is bounded by construction.

The metric that matters most here is ``guardrail_escalations_total`` against
``guardrail_requests_total``: their ratio is the escalation rate, which is the
entire cost argument for the cascade.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from guardrail.detect.base import Verdict
from guardrail.detect.cascade import CascadeStats

__all__ = ["Metrics"]


class Metrics:
    """Metric holder.

    Takes its own registry rather than using the global default so tests can
    instantiate freely without duplicate-timeseries errors.
    """

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        self.requests = Counter(
            "guardrail_requests_total",
            "Detection decisions.",
            ["direction", "action", "decided_by"],
            registry=self.registry,
        )
        self.degraded = Counter(
            "guardrail_degraded_total",
            "Decisions where a tier faulted and on_error applied. "
            "Non-zero means detection coverage is reduced right now.",
            ["tier"],
            registry=self.registry,
        )
        self.escalations = Counter(
            "guardrail_escalations_total",
            "Requests that reached the metered judge tier.",
            registry=self.registry,
        )
        self.short_circuits = Counter(
            "guardrail_short_circuits_total",
            "Requests decided by Tier 1 without running later tiers.",
            registry=self.registry,
        )
        self.tier_latency = Histogram(
            "guardrail_tier_latency_ms",
            "Per-tier detection latency in milliseconds.",
            ["tier"],
            # Buckets span the three tiers' characteristic scales: sub-ms rules,
            # tens-of-ms classifier, high-hundreds judge. Defaults (seconds) would
            # put every observation in the first bucket.
            buckets=(0.1, 0.5, 1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000),
            registry=self.registry,
        )
        self.pii_redactions = Counter(
            "guardrail_pii_redactions_total",
            "PII values replaced with placeholders, by entity type.",
            ["entity"],
            registry=self.registry,
        )
        self.rehydrations = Counter(
            "guardrail_rehydrations_total",
            "Placeholders restored on the response path.",
            registry=self.registry,
        )
        self.stream_terminations = Counter(
            "guardrail_stream_terminations_total",
            "Streamed responses cut off mid-flight by a policy violation.",
            registry=self.registry,
        )
        self.judge_tokens = Counter(
            "guardrail_judge_tokens_total",
            "Judge token usage. cache_read vs input shows whether rubric caching works.",
            ["kind"],
            registry=self.registry,
        )
        self.judge_verdict_cache = Counter(
            "guardrail_judge_verdict_cache_total",
            "Judge verdict lookups by result. Hits are escalations answered without "
            "a model call -- mostly chat history resent on later turns.",
            ["result"],
            registry=self.registry,
        )
        self.upstream_errors = Counter(
            "guardrail_upstream_errors_total",
            "Failures talking to the upstream provider.",
            ["kind"],
            registry=self.registry,
        )
        self.policy_generation = Gauge(
            "guardrail_policy_generation",
            "Increments on each successful policy reload; lets a deploy assert "
            "the new policy actually landed.",
            registry=self.registry,
        )
        self.classifier_loaded = Gauge(
            "guardrail_classifier_loaded",
            "1 when the Tier 2 model is resident and ready.",
            registry=self.registry,
        )

    def record_verdict(self, verdict: Verdict, direction: str) -> None:
        self.requests.labels(
            direction=direction,
            action=verdict.action.name.lower(),
            decided_by=verdict.tier.value,
        ).inc()

        for tier in verdict.tiers_run:
            # Total latency is attributed to the deciding tier rather than split,
            # because Verdict.merge sums durations and per-tier values are not
            # recoverable after merging. Approximate but consistent.
            if tier is verdict.tier:
                self.tier_latency.labels(tier=tier.value).observe(verdict.latency_ms)

        if verdict.degraded:
            self.degraded.labels(tier=verdict.tier.value).inc()
        if verdict.escalated and any(t.value == "judge" for t in verdict.tiers_run):
            self.escalations.inc()

        for finding in verdict.findings:
            if finding.rule_id.startswith("pii."):
                self.pii_redactions.labels(entity=finding.rule_id.removeprefix("pii.")).inc()

    def sync_cascade(self, stats: CascadeStats) -> None:
        """Mirror cascade counters that are tracked as absolute values."""
        self.short_circuits._value.set(stats.short_circuited)  # noqa: SLF001

    def record_judge_usage(self, usage: dict[str, int | float]) -> None:
        for kind in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens"):
            value = usage.get(kind)
            if isinstance(value, int | float) and value:
                self.judge_tokens.labels(kind=kind)._value.set(float(value))  # noqa: SLF001
        for result, key in (("hit", "verdict_cache_hits"), ("miss", "verdict_cache_misses")):
            value = usage.get(key)
            if isinstance(value, int | float):
                self.judge_verdict_cache.labels(result=result)._value.set(float(value))  # noqa: SLF001
