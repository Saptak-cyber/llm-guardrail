"""Look-behind scanner for streamed model output.

The core difficulty: you cannot scan text you have not received, but buffering
the whole response destroys the reason to stream at all.

The compromise is a bounded look-behind window. Text is held back until
``window_chars`` more characters have arrived behind it, so a pattern straddling a
chunk boundary is still seen intact before anything is released. The buffer is
also what makes placeholder re-hydration safe on a stream -- ``<EMAIL_1>`` can
easily arrive split across two chunks, and re-hydrating per chunk would silently
miss it.

**The limitation, stated plainly:** evidence longer than the scan window can pass
through. Widening the window improves detection and worsens time-to-first-token.
That dial is in policy, and the number is published rather than hidden.

Cost control: rescanning the full accumulated response on every chunk would be
O(n^2) in response length. Instead each chunk triggers a cheap scan of a rolling
tail (twice the window): Tier 1 rules plus the canary check, which is sufficient
to catch any pattern shorter than the window. At paragraph boundaries and at the
end, ``full_scan`` (the cascade's output path: rules, leak detection, secrets)
runs over everything so far, where the extra latency is already masked.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from guardrail.detect.base import (
    Action,
    DetectionContext,
    Tier,
    Verdict,
)
from guardrail.detect.leak import LeakDetector
from guardrail.detect.tier1_rules import RulesDetector
from guardrail.policy.schema import Policy
from guardrail.redact.vault import Vault

__all__ = ["StreamResult", "StreamScanner"]

_MAX_ACCUMULATED = 512 * 1024
"""Cap on retained response text. A model that streams forever must not be able
to grow our memory without bound."""


@dataclass(slots=True)
class StreamResult:
    """Outcome of feeding one chunk."""

    release: str = ""
    """Text cleared for the client. May be empty while the buffer fills."""

    verdict: Verdict | None = None
    """Set when a violation was found. The stream must then be terminated."""

    @property
    def blocked(self) -> bool:
        return self.verdict is not None and self.verdict.action.blocks


@dataclass
class StreamScanner:
    """Incremental scanner over streamed text."""

    ctx: DetectionContext
    policy: Policy
    rules: RulesDetector = field(default_factory=RulesDetector)
    vault: Vault | None = None
    leak: LeakDetector | None = field(default_factory=LeakDetector)
    """Checked on every chunk alongside the rules, so a canary is caught while it
    is still inside the withheld window."""

    full_scan: Callable[[str], Awaitable[Verdict]] | None = None
    """Deep scan for boundaries and the final flush. The gateway passes the
    cascade's output path; without one, the cheap scan is used there too."""

    _pending: str = field(default="", init=False)
    """Received but not yet released."""

    _tail: str = field(default="", init=False)
    """Rolling window of recent text, used for boundary-spanning matches."""

    _accumulated: str = field(default="", init=False)
    """Everything seen, capped. Used for the final full scan."""

    _released_chars: int = field(default=0, init=False)
    _terminated: bool = field(default=False, init=False)
    scans: int = field(default=0, init=False)

    @property
    def window(self) -> int:
        return self.policy.stream.window_chars

    @property
    def terminated(self) -> bool:
        return self._terminated

    async def feed(self, chunk: str) -> StreamResult:
        """Absorb a chunk and return whatever is now safe to emit."""
        if self._terminated:
            return StreamResult()
        if not chunk:
            return StreamResult()

        self._pending += chunk
        self._tail = (self._tail + chunk)[-max(self.window * 2, 64) :]
        if len(self._accumulated) < _MAX_ACCUMULATED:
            self._accumulated += chunk

        if not self.policy.stream.enabled:
            # Buffering disabled: pure pass-through. Detection on the output path
            # is then effectively off for streams, which is a policy choice the
            # operator has made explicitly.
            return StreamResult(release=self._take_all())

        verdict = await self._scan(self._tail)
        if verdict is not None and verdict.action.blocks:
            self._terminated = True
            # Deliberately release nothing: the offending text is still inside the
            # buffer, and emitting it before reporting the violation would defeat
            # the entire mechanism.
            self._pending = ""
            return StreamResult(verdict=verdict)

        # Optional deeper scan where a pause is least noticeable.
        if self.policy.stream.scan_on_boundary and chunk.endswith(("\n\n", ". ", ".\n")):
            boundary = await self._deep_scan(self._accumulated)
            if boundary is not None and boundary.action.blocks:
                self._terminated = True
                self._pending = ""
                return StreamResult(verdict=boundary)

        return StreamResult(release=self._take_releasable())

    async def flush(self) -> StreamResult:
        """Release the remainder after a final full scan."""
        if self._terminated:
            return StreamResult()

        if not self.policy.stream.enabled:
            # Buffering is off, so everything has already been released. Blocking
            # now would be theatre: the client already has the text, and reporting
            # a violation after delivery is worse than not reporting one.
            return StreamResult(release=self._take_all())

        verdict = await self._deep_scan(self._accumulated)
        if verdict is not None and verdict.action.blocks:
            self._terminated = True
            self._pending = ""
            return StreamResult(verdict=verdict)

        return StreamResult(release=self._take_all(), verdict=verdict)

    # -- internals ----------------------------------------------------------

    async def _scan(self, text: str) -> Verdict | None:
        """Cheap per-chunk scan of the tail: Tier 1 rules plus the canary check."""
        if not text or not self.policy.scan_output:
            return None
        self.scans += 1
        verdict = await self.rules.check(text, self.ctx)
        if self.leak is not None:
            verdict = verdict.merge(await self.leak.check(text, self.ctx))
        return verdict if verdict.action is not Action.ALLOW else None

    async def _deep_scan(self, text: str) -> Verdict | None:
        """Full output-path scan of everything so far, at boundaries and flush."""
        if self.full_scan is None:
            return await self._scan(text)
        if not text or not self.policy.scan_output:
            return None
        self.scans += 1
        verdict = await self.full_scan(text)
        return verdict if verdict.action is not Action.ALLOW else None

    def _take_releasable(self) -> str:
        """Release everything except the trailing window."""
        keep = self.window
        if len(self._pending) <= keep:
            return ""
        cut = self._safe_cut(len(self._pending) - keep)
        if cut <= 0:
            return ""
        out, self._pending = self._pending[:cut], self._pending[cut:]
        return self._emit(out)

    def _safe_cut(self, cut: int) -> int:
        """Move ``cut`` back so it never lands inside a partial placeholder.

        Found by a test: with a small window, "mail <EMAIL_1> now" was cut at
        "mail <EMAI", so re-hydration ran on a fragment, matched nothing, and the
        user was shown a raw placeholder. The look-behind window alone does not
        prevent this -- the placeholder can straddle the *release* boundary even
        when it arrived in a single chunk.

        So: if an unterminated '<' precedes the cut, retreat to it and let the
        remainder accumulate until the closing '>' arrives.
        """
        opener = self._pending.rfind("<", 0, cut)
        if opener == -1:
            return cut
        if ">" in self._pending[opener:cut]:
            # Complete token before the cut; nothing straddles the boundary.
            return cut
        return opener

    def _take_all(self) -> str:
        out, self._pending = self._pending, ""
        return self._emit(out)

    def _emit(self, text: str) -> str:
        if not text:
            return text
        self._released_chars += len(text)
        if self.vault is not None:
            # Safe here precisely because of the window: a placeholder split
            # across chunks has been reassembled in _pending before release.
            return self.vault.rehydrate(text)
        return text

    @property
    def stats(self) -> dict[str, int | bool]:
        return {
            "released_chars": self._released_chars,
            "buffered_chars": len(self._pending),
            "scans": self.scans,
            "terminated": self._terminated,
        }


def make_violation_verdict(scanner_verdict: Verdict) -> Verdict:
    """Normalize a stream violation into an output-tier verdict."""
    return Verdict(
        action=Action.BLOCK,
        score=scanner_verdict.score,
        findings=scanner_verdict.findings,
        tier=Tier.RULES,
        tiers_run=(Tier.RULES,),
        metadata={"stream_terminated": True},
    )
