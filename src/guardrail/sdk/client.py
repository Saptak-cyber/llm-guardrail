"""In-process API.

For callers who would rather not run a proxy. Same ``Cascade`` underneath, so the
detection behaviour and the policy file are identical -- the proxy is only a
transport wrapper around this.

    guard = Guard()
    result = await guard.check_input(user_text)
    if result.blocked:
        raise ValueError(result.reason)
    reply = await call_model(result.text)       # PII already redacted
    print(await guard.check_output(reply, result))   # re-hydrated
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from typing import Any, ParamSpec, TypeVar

from guardrail.detect.base import Action, DetectionContext, Direction, Verdict
from guardrail.detect.cascade import Cascade
from guardrail.policy.loader import PolicyStore
from guardrail.policy.schema import Policy
from guardrail.redact.vault import Vault

__all__ = ["Guard", "GuardResult", "GuardrailBlockedError", "guarded"]

P = ParamSpec("P")
R = TypeVar("R")


class GuardrailBlockedError(Exception):
    """Raised by ``@guarded`` when input is blocked."""

    def __init__(self, verdict: Verdict) -> None:
        self.verdict = verdict
        reasons = "; ".join(f.message for f in verdict.findings[:3]) or "policy violation"
        super().__init__(f"blocked by guardrail ({verdict.tier.value}): {reasons}")


@dataclass(slots=True)
class GuardResult:
    """Outcome of a check, plus the state needed to re-hydrate later."""

    verdict: Verdict
    text: str
    """The text to actually use: redacted if redaction applied, else unchanged."""

    vault: Vault = field(default_factory=Vault)
    request_id: str = ""

    @property
    def blocked(self) -> bool:
        return self.verdict.action.blocks

    @property
    def redacted(self) -> bool:
        return self.verdict.action is Action.REDACT

    @property
    def degraded(self) -> bool:
        """True when a tier faulted and its ``on_error`` decided the outcome.

        Worth surfacing: an ALLOW from a degraded check is weaker evidence than an
        ALLOW from a healthy one.
        """
        return self.verdict.degraded

    @property
    def reason(self) -> str:
        return "; ".join(f.message for f in self.verdict.findings) or "no findings"

    @property
    def findings(self) -> tuple[Any, ...]:
        return self.verdict.findings


class Guard:
    """Convenience wrapper around ``Cascade``."""

    def __init__(
        self,
        policy: Policy | None = None,
        policy_path: str | Path | None = None,
        *,
        cascade: Cascade | None = None,
    ) -> None:
        if cascade is not None:
            self._cascade = cascade
        else:
            if policy_path is not None:
                store = PolicyStore.from_path(policy_path)
            elif policy is not None:
                store = PolicyStore(policy)
            else:
                store = PolicyStore.defaults()
            self._cascade = Cascade(store)

    @property
    def cascade(self) -> Cascade:
        return self._cascade

    @property
    def policy(self) -> Policy:
        return self._cascade.policy

    @property
    def stats(self) -> Any:
        return self._cascade.stats

    async def check_input(self, text: str, request_id: str | None = None) -> GuardResult:
        """Scan user-supplied text, redacting PII into a fresh vault."""
        rid = request_id or str(uuid.uuid4())
        vault = Vault()
        ctx = DetectionContext(Direction.INPUT, rid, self.policy, vault=vault)
        verdict = await self._cascade.check(text, ctx)
        return GuardResult(
            verdict=verdict,
            text=verdict.text if verdict.text is not None else text,
            vault=vault,
            request_id=rid,
        )

    async def check_output(self, text: str, input_result: GuardResult | None = None) -> GuardResult:
        """Scan a model response and re-hydrate placeholders.

        Pass the ``GuardResult`` from ``check_input`` to restore the original
        values; without it the response keeps its placeholders, which is the right
        default for a caller that never redacted anything.
        """
        vault = input_result.vault if input_result is not None else Vault()
        rid = input_result.request_id if input_result is not None else str(uuid.uuid4())
        ctx = DetectionContext(Direction.OUTPUT, rid, self.policy, vault=None)
        verdict = await self._cascade.check(text, ctx)

        out = text
        if not verdict.action.blocks and self.policy.pii.reversible and vault:
            out = vault.rehydrate(text)

        return GuardResult(verdict=verdict, text=out, vault=vault, request_id=rid)

    async def __call__(self, text: str) -> GuardResult:
        return await self.check_input(text)


def guarded(
    guard: Guard | None = None,
    *,
    argument: str | int = 0,
    raise_on_block: bool = True,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Scan one argument of an async function before it runs.

    ``argument`` selects which parameter to scan -- by name, or by positional
    index. Redaction is applied by substituting the argument, so the wrapped
    function receives already-redacted text and needs no awareness of the vault.

    Note the deliberate limitation: the decorator cannot re-hydrate the return
    value, because it does not know whether the return is text, a dict, or a
    stream. Use ``Guard`` directly when you need the round trip.
    """
    active = guard or Guard()

    def decorate(fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
        @wraps(fn)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            if isinstance(argument, int):
                if argument >= len(args):
                    return await fn(*args, **kwargs)
                text = args[argument]
            else:
                if argument not in kwargs:
                    return await fn(*args, **kwargs)
                text = kwargs[argument]

            if not isinstance(text, str):
                return await fn(*args, **kwargs)

            result = await active.check_input(text)
            if result.blocked and raise_on_block:
                raise GuardrailBlockedError(result.verdict)

            if result.redacted:
                if isinstance(argument, int):
                    mutable = list(args)
                    mutable[argument] = result.text
                    args = tuple(mutable)  # type: ignore[assignment]
                else:
                    kwargs[argument] = result.text

            return await fn(*args, **kwargs)

        return wrapper

    return decorate
