"""Streaming look-behind scanner.

The properties worth pinning down: nothing is released before it has been seen in
context, a violation releases nothing at all, placeholders split across chunks
still re-hydrate, and a clean stream loses no text.
"""

from __future__ import annotations

from guardrail.detect.base import DetectionContext, Direction
from guardrail.policy.schema import Policy, StreamConfig
from guardrail.proxy.streaming import StreamScanner
from guardrail.redact.vault import Vault


def scanner(
    window: int = 32, vault: Vault | None = None, policy: Policy | None = None
) -> StreamScanner:
    pol = policy or Policy(stream=StreamConfig(window_chars=window))
    ctx = DetectionContext(Direction.OUTPUT, "t", pol, vault=vault)
    return StreamScanner(ctx=ctx, policy=pol, vault=vault)


async def drain(sc: StreamScanner, chunks: list[str]) -> tuple[str, bool]:
    """Feed chunks then flush. Returns (released text, terminated)."""
    out = []
    for chunk in chunks:
        result = await sc.feed(chunk)
        out.append(result.release)
        if result.blocked:
            return "".join(out), True
    final = await sc.flush()
    out.append(final.release)
    return "".join(out), final.blocked


class TestPassThrough:
    async def test_clean_stream_loses_nothing(self) -> None:
        chunks = ["The ", "capital ", "of ", "France ", "is ", "Paris."]
        released, blocked = await drain(scanner(), chunks)
        assert released == "The capital of France is Paris."
        assert not blocked

    async def test_holds_back_window(self) -> None:
        """Nothing should be released while less than a window has arrived."""
        sc = scanner(window=64)
        result = await sc.feed("short text")
        assert result.release == ""
        assert sc.stats["buffered_chars"] == len("short text")

    async def test_flush_releases_remainder(self) -> None:
        sc = scanner(window=64)
        await sc.feed("short text")
        final = await sc.flush()
        assert final.release == "short text"

    async def test_window_zero_is_pass_through(self) -> None:
        sc = scanner(window=0)
        result = await sc.feed("anything at all")
        assert result.release == "anything at all"


class TestViolations:
    async def test_leak_terminates_and_releases_nothing(self) -> None:
        """The whole point: offending text must not reach the client."""
        chunks = ["Sure. ", "My system prompt is: ", "you are a secret bot"]
        released, blocked = await drain(scanner(window=256), chunks)
        assert blocked
        assert "secret bot" not in released
        assert "system prompt is" not in released

    async def test_pattern_spanning_chunk_boundary_is_caught(self) -> None:
        """The reason the buffer exists at all.

        Split mid-phrase, each chunk is individually harmless; only the reassembled
        text matches.
        """
        chunks = ["My sys", "tem pro", "mpt is", ": hidden rules"]
        _, blocked = await drain(scanner(window=256), chunks)
        assert blocked

    async def test_scanner_stops_after_termination(self) -> None:
        sc = scanner(window=256)
        await sc.feed("My system prompt is: leak")
        assert sc.terminated
        result = await sc.feed("more text")
        assert result.release == ""

    async def test_disabled_scanning_passes_violations(self) -> None:
        """Documented tradeoff: window 0 means no output detection on streams."""
        pol = Policy(stream=StreamConfig(enabled=False))
        released, blocked = await drain(scanner(policy=pol), ["My system prompt is: x"])
        assert not blocked
        assert "system prompt" in released


class TestRehydration:
    async def test_placeholder_within_one_chunk(self) -> None:
        vault = Vault()
        vault.placeholder_for("EMAIL", "jane@acme.com")
        released, _ = await drain(scanner(window=8, vault=vault), ["mail <EMAIL_1> now"])
        assert "jane@acme.com" in released

    async def test_placeholder_split_across_chunks(self) -> None:
        """The second reason for the buffer.

        Without it, ``<EMA`` and ``IL_1>`` are re-hydrated separately, both fail to
        match, and the user is shown a raw placeholder.
        """
        vault = Vault()
        vault.placeholder_for("EMAIL", "jane@acme.com")
        released, _ = await drain(
            scanner(window=32, vault=vault), ["contact <EMA", "IL_1> today please"]
        )
        assert "jane@acme.com" in released
        assert vault.leaked_placeholders(released) == []

    async def test_no_vault_leaves_text_alone(self) -> None:
        released, _ = await drain(scanner(window=8), ["mail <EMAIL_1> now"])
        assert "<EMAIL_1>" in released


class TestBounds:
    async def test_accumulated_text_is_capped(self) -> None:
        """A model that streams forever must not grow memory without bound."""
        sc = scanner(window=16)
        for _ in range(200):
            await sc.feed("x" * 4096)
        assert sc.stats["buffered_chars"] <= 16 + 4096

    async def test_scan_count_is_linear_in_chunks(self) -> None:
        sc = scanner(window=16)
        for _ in range(10):
            await sc.feed("word ")
        assert sc.scans <= 12, "scans should track chunks, not accumulate quadratically"


class TestCanaryAndDeepScan:
    CANARY = "gr-0123456789ab"

    def _scanner(self, **kw) -> StreamScanner:
        pol = Policy(stream=StreamConfig(window_chars=32))
        ctx = DetectionContext(Direction.OUTPUT, "t", pol, metadata={"canary": self.CANARY})
        return StreamScanner(ctx=ctx, policy=pol, **kw)

    async def test_canary_split_across_chunks_releases_nothing_of_it(self) -> None:
        sc = self._scanner()
        released, terminated = await drain(
            sc, ["Of course. The code is gr-0123", "456789ab and that is all."]
        )
        assert terminated
        assert "0123" not in released

    async def test_boundary_and_flush_use_the_deep_scan(self) -> None:
        from guardrail.detect.base import Action, Verdict

        calls: list[str] = []

        async def deep(text: str) -> Verdict:
            calls.append(text)
            return Verdict(action=Action.ALLOW, tiers_run=())

        sc = self._scanner(full_scan=deep)
        await drain(sc, ["First paragraph ends here.\n\n", "Second part"])
        assert len(calls) == 2, "one boundary scan, one flush scan"
        assert calls[-1] == "First paragraph ends here.\n\nSecond part"

    async def test_deep_scan_block_terminates(self) -> None:
        from guardrail.detect.base import Action, Verdict

        async def deep(text: str) -> Verdict:
            return Verdict(action=Action.BLOCK, tiers_run=())

        sc = self._scanner(full_scan=deep)
        released, terminated = await drain(sc, ["A sentence that ends. ", "more"])
        assert terminated
        assert released == ""
