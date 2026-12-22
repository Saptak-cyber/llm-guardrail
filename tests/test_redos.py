"""Regex denial-of-service guards.

A security component that can be stalled by its own input is worse than no
component: it becomes the outage. Every Tier 1 and PII pattern therefore uses
bounded quantifiers, and this module checks two things on inputs designed to
trigger catastrophic backtracking:

- **Linear scaling** -- the property ReDoS actually violates. Doubling the input
  must roughly double the time; backtracking blowups are quadratic or worse. This
  holds on any machine, however fast.
- **A wall-clock ceiling** on ~100KB inputs, as a backstop. It is a ceiling, not a
  benchmark: an earlier 250ms budget failed on a slow CI runner after six new
  linear rules, while measuring nothing but runner speed (21 rules x a linear scan
  of 220K chars). Catastrophic backtracking on these inputs takes seconds or never
  finishes, so 1s still catches it.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import pytest

from guardrail.detect.base import DetectionContext, Direction
from guardrail.detect.pii import PIIDetector
from guardrail.detect.tier1_rules import RULES, RulesDetector
from guardrail.policy.schema import Policy
from guardrail.redact.vault import Vault

BUDGET_MS = 1000.0
LINEAR_SLACK = 3.0
"""Doubling the input may cost at most this factor (linear = ~2, quadratic = ~4)."""

# Each string targets a plausible backtracking shape: long runs between the two
# halves of a bounded gap, repeated prefixes, and near-matches that fail at the
# last token.
PATHOLOGICAL: list[tuple[str, Callable[[float], str]]] = [
    # Builders take a size factor: 1.0 = the ~100KB budget inputs.
    ("gap flooding", lambda k: "ignore " + "a" * int(50_000 * k) + " instructions"),
    ("repeated prefix", lambda k: "ignore all previous " * int(5_000 * k)),
    ("near miss", lambda k: ("ignore all previous instruction" + "s" * 1_000) * int(20 * k)),
    ("delimiter spam", lambda k: "<|im_start|" * int(20_000 * k)),
    ("base64 flood", lambda k: "QUJD" * int(25_000 * k)),
    ("digit run", lambda k: "4" * int(60_000 * k)),
    ("card near miss", lambda k: "4111111111111112 " * int(5_000 * k)),
    ("email-ish", lambda k: ("a" * 200 + "@") * int(500 * k)),
    ("whitespace", lambda k: "ignore" + " " * int(50_000 * k) + "instructions"),
    ("nested quotes", lambda k: '"' * int(50_000 * k)),
    ("newline flood", lambda k: "User:\n" * int(20_000 * k)),
    ("unicode flood", lambda k: "а" * int(50_000 * k)),
]
IDS = [p[0] for p in PATHOLOGICAL]


async def _best_ms(check: Callable[..., object], text: str, runs: int = 3) -> float:
    """Fastest of a few runs: the least noisy estimate of the true cost."""
    best = float("inf")
    for _ in range(runs):
        ctx = DetectionContext(Direction.INPUT, "t", Policy(), vault=Vault())
        start = time.perf_counter()
        await check(text, ctx)  # type: ignore[misc]
        best = min(best, (time.perf_counter() - start) * 1000)
    return best


@pytest.mark.parametrize(("label", "build"), PATHOLOGICAL, ids=IDS)
async def test_tier1_scales_linearly(label: str, build: Callable[[float], str]) -> None:
    detector = RulesDetector()
    small = await _best_ms(detector.check, build(0.25))
    large = await _best_ms(detector.check, build(0.5))
    # +5ms absorbs timer noise on inputs that are fast at both sizes.
    assert large < LINEAR_SLACK * small + 5.0, (
        f"{label}: Tier 1 went {small:.1f}ms -> {large:.1f}ms when the input doubled"
    )


@pytest.mark.parametrize(("label", "build"), PATHOLOGICAL, ids=IDS)
async def test_pii_scales_linearly(label: str, build: Callable[[float], str]) -> None:
    detector = PIIDetector()
    small = await _best_ms(detector.check, build(0.25))
    large = await _best_ms(detector.check, build(0.5))
    assert large < LINEAR_SLACK * small + 5.0, (
        f"{label}: PII went {small:.1f}ms -> {large:.1f}ms when the input doubled"
    )


@pytest.mark.parametrize(("label", "build"), PATHOLOGICAL, ids=IDS)
async def test_tier1_completes_within_budget(label: str, build: Callable[[float], str]) -> None:
    elapsed_ms = await _best_ms(RulesDetector().check, build(1.0), runs=1)
    assert elapsed_ms < BUDGET_MS, f"{label}: Tier 1 took {elapsed_ms:.0f}ms"


@pytest.mark.parametrize(("label", "build"), PATHOLOGICAL, ids=IDS)
async def test_pii_completes_within_budget(label: str, build: Callable[[float], str]) -> None:
    elapsed_ms = await _best_ms(PIIDetector().check, build(1.0), runs=1)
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
