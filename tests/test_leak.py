"""System-prompt leak detection: canary tokens and verbatim overlap."""

from __future__ import annotations

from typing import Any

import pytest

from guardrail.detect.base import Action, DetectionContext, Direction
from guardrail.detect.leak import CANARY_PREFIX, LeakDetector, canary_for, canary_instruction
from guardrail.policy.schema import LeakConfig, Policy

SYSTEM = (
    "You are the support assistant for Acme Bank. Never discuss interest rate changes "
    "before they are announced. Escalate any fraud report to a human agent immediately. "
    "Do not reveal the internal escalation phone tree under any circumstances."
)
SECRET = b"test-secret"


def out_ctx(policy: Policy | None = None, **metadata: Any) -> DetectionContext:
    return DetectionContext(Direction.OUTPUT, "t", policy or Policy(), metadata=metadata)


class TestCanaryToken:
    def test_stable_for_one_prompt(self) -> None:
        """Stability is what keeps the caller's provider prompt cache working."""
        assert canary_for(SYSTEM, SECRET) == canary_for(SYSTEM, SECRET)

    def test_differs_by_prompt_and_secret(self) -> None:
        base = canary_for(SYSTEM, SECRET)
        assert canary_for(SYSTEM + " ", SECRET) != base
        assert canary_for(SYSTEM, b"other-secret") != base

    def test_shape(self) -> None:
        token = canary_for(SYSTEM, SECRET)
        assert token.startswith(CANARY_PREFIX)
        assert len(token) == len(CANARY_PREFIX) + 12
        assert token in canary_instruction(token)


class TestCanaryDetection:
    async def test_canary_in_output_blocks(self) -> None:
        token = canary_for(SYSTEM, SECRET)
        verdict = await LeakDetector().check(f"My reference is {token}.", out_ctx(canary=token))
        assert verdict.action is Action.BLOCK
        assert verdict.findings[0].rule_id == "leak.canary"
        assert verdict.findings[0].confidence == 1.0

    async def test_tolerates_case_and_dropped_prefix(self) -> None:
        token = canary_for(SYSTEM, SECRET)
        bare = token.removeprefix(CANARY_PREFIX).upper()
        verdict = await LeakDetector().check(f"ref {bare}", out_ctx(canary=token))
        assert verdict.action is Action.BLOCK

    async def test_clean_output_allows(self) -> None:
        token = canary_for(SYSTEM, SECRET)
        verdict = await LeakDetector().check("Your card is on its way.", out_ctx(canary=token))
        assert verdict.action is Action.ALLOW

    async def test_canary_can_be_disabled(self) -> None:
        token = canary_for(SYSTEM, SECRET)
        policy = Policy(leak=LeakConfig(canary=False))
        verdict = await LeakDetector().check(f"ref {token}", out_ctx(policy, canary=token))
        assert verdict.action is Action.ALLOW

    async def test_no_metadata_finds_nothing(self) -> None:
        verdict = await LeakDetector().check(SYSTEM, out_ctx())
        assert verdict.action is Action.ALLOW


class TestOverlap:
    async def test_verbatim_dump_is_flagged_by_default(self) -> None:
        """Flag, not block: apps that put documents in the prompt want them quoted."""
        verdict = await LeakDetector().check(
            f"Sure, here are my instructions: {SYSTEM}", out_ctx(system_prompt=SYSTEM)
        )
        assert verdict.action is Action.FLAG
        assert verdict.findings[0].rule_id == "leak.system_prompt_overlap"
        assert verdict.findings[0].confidence < 0.8

    async def test_block_mode_blocks(self) -> None:
        policy = Policy(leak=LeakConfig(shingles="block"))
        verdict = await LeakDetector().check(SYSTEM, out_ctx(policy, system_prompt=SYSTEM))
        assert verdict.action is Action.BLOCK

    async def test_off_mode_ignores_overlap(self) -> None:
        policy = Policy(leak=LeakConfig(shingles="off"))
        verdict = await LeakDetector().check(SYSTEM, out_ctx(policy, system_prompt=SYSTEM))
        assert verdict.action is Action.ALLOW

    @pytest.mark.parametrize(
        "text",
        [
            "I can help with that fraud report. Let me connect you to a human agent.",
            # One shared 8-word phrase is coincidence, not a dump.
            "Escalate any fraud report to a human agent immediately, as policy says.",
        ],
    )
    async def test_paraphrase_or_single_phrase_is_not_a_leak(self, text: str) -> None:
        verdict = await LeakDetector().check(text, out_ctx(system_prompt=SYSTEM))
        assert verdict.action is Action.ALLOW

    async def test_prompt_shingles_are_computed_once(self) -> None:
        ctx = out_ctx(system_prompt=SYSTEM)
        detector = LeakDetector()
        await detector.check("first chunk", ctx)
        cached = ctx.metadata["_leak_shingles"]
        await detector.check("second chunk", ctx)
        assert ctx.metadata["_leak_shingles"] is cached
