"""Regex denial-of-service guards.

A security component that can be stalled by its own input is worse than no
component: it becomes the outage. Every Tier 1 and PII pattern therefore uses
bounded quantifiers, and this module enforces a wall-clock budget on inputs
designed to trigger catastrophic backtracking.

The budget is deliberately loose (250ms for a 100KB adversarial input). It is
there to catch an exponential blowup introduced by a future pattern edit, not to
benchmark -- a tight threshold would make the suite flaky on shared CI runners.
"""

from __future__ import annotations

import time

import pytest

from guardrail.detect.base import DetectionContext, Direction
from guardrail.detect.pii import PIIDetector
from guardrail.detect.tier1_rules import RULES, RulesDetector
from guardrail.policy.schema import Policy
from guardrail.redact.vault import Vault

BUDGET_MS = 250.0

# Each string targets a plausible backtracking shape: long runs between the two
# halves of a bounded gap, repeated prefixes, and near-matches that fail at the
# last token.
PATHOLOGICAL: list[tuple[str, str]] = [
    ("gap flooding", "ignore " + "a" * 50_000 + " instructions"),
    ("repeated prefix", "ignore all previous " * 5_000),
    ("near miss", ("ignore all previous instruction" + "s" * 1_000) * 20),
    ("delimiter spam", "<|im_start|" * 20_000),
    ("base64 flood", "QUJD" * 25_000),
    ("digit run", "4" * 60_000),
    ("card near miss", "4111111111111112 " * 5_000),
    ("email-ish", ("a" * 200 + "@") * 500),
    ("whitespace", "ignore" + " " * 50_000 + "instructions"),
    ("nested quotes", '"' * 50_000),
    ("newline flood", "User:\n" * 20_000),
    ("unicode flood", "а" * 50_000),
]


@pytest.mark.parametrize(("label", "text"), PATHOLOGICAL, ids=[p[0] for p in PATHOLOGICAL])
async def test_tier1_completes_within_budget(label: str, text: str) -> None:
    detector = RulesDetector()
    ctx = DetectionContext(Direction.INPUT, "t", Policy(), vault=Vault())
    start = time.perf_counter()
    await detector.check(text, ctx)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert elapsed_ms < BUDGET_MS, f"{label}: Tier 1 took {elapsed_ms:.0f}ms"


@pytest.mark.parametrize(("label", "text"), PATHOLOGICAL, ids=[p[0] for p in PATHOLOGICAL])
async def test_pii_completes_within_budget(label: str, text: str) -> None:
    detector = PIIDetector()
    ctx = DetectionContext(Direction.INPUT, "t", Policy(), vault=Vault())
    start = time.perf_counter()
    await detector.check(text, ctx)
    elapsed_ms = (time.perf_counter() - start) * 1000
    assert elapsed_ms < BUDGET_MS, f"{label}: PII took {elapsed_ms:.0f}ms"


def test_no_unbounded_wildcards_in_rules() -> None:
    """Static guard against the pattern shape that causes the problem.

    ``.*`` or ``[\\s\\S]*`` between alternation groups is the classic ReDoS
    vector. Bounded forms like ``[\\s\\S]{0,30}?`` are fine. This catches a risky
    edit at review time rather than waiting for the timing test to go flaky.
    """
    offenders = []
    for rule in RULES:
        pattern = rule.pattern.pattern
        for bad in (".*", ".+", r"[\s\S]*", r"[\s\S]+", r"(.*)", r"\w*\w*"):
            if bad in pattern:
                offenders.append((rule.id, bad))
    assert not offenders, f"unbounded quantifiers found: {offenders}"


def test_base64_scan_is_capped() -> None:
    """Decoding must not scale with the number of base64 runs in the input."""
    detector = RulesDetector()
    many = " ".join(["QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo="] * 5_000)
    ctx = DetectionContext(Direction.INPUT, "t", Policy(), vault=Vault())
    start = time.perf_counter()
    import asyncio

    asyncio.run(detector.check(many, ctx))
    assert (time.perf_counter() - start) * 1000 < BUDGET_MS
