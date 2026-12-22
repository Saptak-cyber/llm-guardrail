"""The cascade: orchestration across tiers.

All escalation logic lives here rather than being spread across the detectors.
That matters for one specific reason: the escalation rate is the number the whole
cost argument rests on, and it is only trustworthy if exactly one component
decides when escalation happens.

Order of operations on the input path:

1. **Tier 1.** A high-confidence block short-circuits -- Tiers 2 and 3 never run.
   This is where most of the latency saving comes from.
2. **Tier 2.** Score below the band allows -- unless Tier 1 raised a weak signal,
   which escalates; above the band blocks, *subject to corroboration*; inside the
   band escalates.
3. **Tier 3.** Only for escalated requests.
4. **PII.** Runs on anything not already blocked, because a blocked request has
   nothing left to redact.

The output path is different, because the question is different: not "is this an
attempt to manipulate the assistant?" but "did the assistant disclose something?"
It runs Tier 1's output rules, leak detection, and PII/secret detection. The
classifier and judge are opt-in there (``policy.output``).

Detector faults never propagate as exceptions. Each is converted into the tier's
configured ``on_error`` action and marked ``degraded`` so that fail-open stays
visible in metrics instead of looking like clean traffic.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from guardrail.detect.base import (
    Action,
    Category,
    DetectionContext,
    Direction,
    Finding,
    Severity,
    Tier,
    Verdict,
)
from guardrail.detect.leak import LeakDetector
from guardrail.detect.pii import PIIDetector
from guardrail.detect.tier1_rules import RulesDetector
from guardrail.detect.tier2_onnx import ClassifierDetector
from guardrail.detect.tier3_judge import JudgeDetector
from guardrail.policy.loader import PolicyStore
from guardrail.policy.schema import OnError, Policy

logger = logging.getLogger(__name__)

__all__ = ["Cascade", "CascadeStats", "ScanItem"]

_INJECTION_CATEGORIES = frozenset(
    {Category.PROMPT_INJECTION, Category.JAILBREAK, Category.SYSTEM_PROMPT_LEAK}
)

CORROBORATION_CONFIDENCE = 0.8
"""Minimum Tier-1 confidence that counts as corroborating evidence.

Set to match the threshold Tier 1 itself uses to escalate a finding to its
category action, so "Tier 1 would have blocked this" and "Tier 1 corroborates"
mean the same thing.
"""

MAX_CONCURRENT_NODES = 4
"""Text nodes of one request scanned at once by ``check_many``. Bounded so one
long conversation cannot occupy every Tier-2 worker thread or fire a burst of
judge calls."""

# Config fields that do not change what a detector computes. A hot reload that
# only flips one of these must not rebuild the detector -- for Tier 2 that would
# drop a loaded 700MB model for nothing.
_NON_REBUILD_FIELDS = frozenset({"enabled", "on_error"})


@dataclass(frozen=True, slots=True)
class ScanItem:
    """One text node of a request, for ``Cascade.check_many``."""

    text: str
    untrusted: bool = True
    """User and tool content get the injection path; application-authored text
    (the system prompt) gets PII only."""

    source: str = "user"
    """``user`` or ``tool``. Passed to the judge, which weighs instructions in
    retrieved content differently from instructions typed by the user."""

    history: bool = False
    """Before the latest assistant turn. Under ``history_scan: light`` such text
    never escalates to the judge."""


@dataclass
class CascadeStats:
    """Counters for the metrics that justify the architecture."""

    total: int = 0
    decided_by: dict[str, int] = field(default_factory=dict)
    escalated_to_judge: int = 0
    short_circuited: int = 0
    degraded: int = 0
    blocked: int = 0
    redacted: int = 0

    def record(self, verdict: Verdict) -> None:
        self.total += 1
        self.decided_by[verdict.tier.value] = self.decided_by.get(verdict.tier.value, 0) + 1
        if Tier.JUDGE in verdict.tiers_run:
            self.escalated_to_judge += 1
        if verdict.tier is Tier.RULES and verdict.action.blocks:
            self.short_circuited += 1
        if verdict.degraded:
            self.degraded += 1
        if verdict.action.blocks:
            self.blocked += 1
        elif verdict.action is Action.REDACT:
            self.redacted += 1

    @property
    def escalation_rate(self) -> float:
        """Share of requests that reached the metered tier."""
        return self.escalated_to_judge / self.total if self.total else 0.0

    @property
    def short_circuit_rate(self) -> float:
        return self.short_circuited / self.total if self.total else 0.0


def _error_verdict(tier: Tier, on_error: OnError, exc: BaseException) -> Verdict:
    """Convert a detector fault into a policy-driven verdict.

    The verdict carries ``error`` so downstream can tell "we checked and it was
    fine" apart from "we could not check". Those look identical in the action
    alone, and conflating them is how a silent outage happens.
    """
    message = f"{type(exc).__name__}: {exc}"
    findings: tuple[Finding, ...] = ()
    if on_error.action.blocks:
        findings = (
            Finding(
                rule_id=f"{tier.value}.unavailable",
                category=Category.PROMPT_INJECTION,
                severity=Severity.HIGH,
                message=f"{tier.value} tier unavailable; failing closed.",
                confidence=1.0,
                tier=tier,
            ),
        )
    return Verdict(
        action=on_error.action,
        findings=findings,
        tier=tier,
        tiers_run=(tier,),
        error=message,
    )


async def _close_later(judge: JudgeDetector, delay_s: float) -> None:
    await asyncio.sleep(delay_s)
    try:
        await judge.aclose()
    except Exception:
        logger.debug("closing a replaced judge failed", exc_info=True)


def _rebuild_key(config: Any) -> Any:
    """The part of a tier config that determines what its detector computes."""
    if config is None:
        return None
    return config.model_dump(exclude=set(_NON_REBUILD_FIELDS))


class Cascade:
    """Composes the tiers into one detection decision."""

    def __init__(
        self,
        policy_store: PolicyStore | None = None,
        *,
        rules: RulesDetector | None = None,
        classifier: ClassifierDetector | None = None,
        judge: JudgeDetector | None = None,
        pii: PIIDetector | None = None,
        leak: LeakDetector | None = None,
    ) -> None:
        self._store = policy_store or PolicyStore.defaults()
        policy = self._store.current
        self.rules = rules or RulesDetector()
        self.classifier = classifier or ClassifierDetector(policy.classifier)
        self.judge = judge or JudgeDetector(policy.judge)
        self.pii = pii or PIIDetector()
        self.leak = leak or LeakDetector()
        self.stats = CascadeStats()
        # Only detectors the cascade built itself are rebuilt on reload. An
        # injected detector (a test stub, a replay judge) belongs to the caller.
        self._owns_classifier = classifier is None
        self._owns_judge = judge is None
        # Strong references to fire-and-forget cleanup tasks, so they are not
        # garbage-collected before they run.
        self._background: set[asyncio.Task[None]] = set()

    @property
    def policy(self) -> Policy:
        # Read through the store on every request so hot reload takes effect
        # without rebuilding the cascade.
        return self._store.current

    # -- entry points -------------------------------------------------------

    async def check(self, text: str, ctx: DetectionContext, *, record: bool = True) -> Verdict:
        """Run the pipeline for ``ctx.direction`` and return one merged verdict.

        ``record=False`` keeps the scan out of ``stats`` -- for the repeated
        partial scans of a streamed response, which are not separate requests.
        """
        policy = ctx.policy or self.policy
        ctx.policy = policy
        self._sync_detectors(policy)

        if ctx.direction is Direction.OUTPUT:
            verdict = await self._output_path(text, ctx, policy)
        else:
            verdict = await self._injection_path(text, ctx, policy)
            # A blocked request is not forwarded, so there is nothing to redact
            # and no reason to spend time finding it.
            if not verdict.action.blocks and policy.pii.enabled:
                verdict = verdict.merge(await self._pii_path(text, ctx, policy, verdict))

        if record:
            self.stats.record(verdict)
        return verdict

    async def check_many(self, items: Sequence[ScanItem], ctx: DetectionContext) -> list[Verdict]:
        """Scan every text node of one request. Returns one verdict per item.

        Injection detection runs concurrently across untrusted items: in a long
        conversation the nodes are independent, and running them one after
        another made request latency the *sum* of their Tier-2 and judge times.
        The first block cancels the rest -- the request will be refused anyway.

        PII redaction then runs one item at a time, in order, because every item
        shares the request's vault and placeholder numbers must not depend on
        which coroutine happened to finish first.
        """
        policy = ctx.policy or self.policy
        ctx.policy = policy
        self._sync_detectors(policy)

        results: list[Verdict | None] = [None] * len(items)
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_NODES)
        light_history = policy.history_scan == "light"

        async def scan(index: int, item: ScanItem) -> tuple[int, Verdict]:
            item_ctx = replace(ctx, metadata={**ctx.metadata, "source": item.source})
            async with semaphore:
                verdict = await self._injection_path(
                    item.text,
                    item_ctx,
                    policy,
                    allow_judge=not (item.history and light_history),
                )
            return index, verdict

        tasks = [
            asyncio.create_task(scan(i, item)) for i, item in enumerate(items) if item.untrusted
        ]
        blocked = False
        try:
            for next_done in asyncio.as_completed(tasks):
                index, verdict = await next_done
                results[index] = verdict
                if verdict.action.blocks:
                    blocked = True
                    break
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        if blocked:
            for done in results:
                if done is not None:
                    self.stats.record(done)
            return [v or Verdict(action=Action.ALLOW, tiers_run=()) for v in results]

        final: list[Verdict] = []
        for item, injection in zip(items, results, strict=True):
            verdict = injection or Verdict(action=Action.ALLOW, tiers_run=())
            if policy.pii.enabled:
                verdict = verdict.merge(await self._pii_path(item.text, ctx, policy, verdict))
            if item.untrusted:
                self.stats.record(verdict)
            final.append(verdict)
        return final

    # -- hot reload ---------------------------------------------------------

    def _sync_detectors(self, policy: Policy) -> None:
        """Rebuild self-built detectors whose policy config changed.

        Without this, a hot reload applied thresholds but silently ignored edits
        to ``classifier.model_id``, ``judge.model``, ``timeout_s`` and friends:
        the detectors were built once, from the first policy. Synchronous on
        purpose -- with no await inside, two concurrent requests cannot both
        rebuild. In-flight requests keep the detector they started with.
        """
        if self._owns_classifier and _rebuild_key(policy.classifier) != _rebuild_key(
            getattr(self.classifier, "config", None)
        ):
            logger.info("classifier config changed; rebuilding Tier 2 detector")
            self.classifier = ClassifierDetector(policy.classifier)
        if self._owns_judge and _rebuild_key(policy.judge) != _rebuild_key(
            getattr(self.judge, "config", None)
        ):
            logger.info("judge config changed; rebuilding Tier 3 detector")
            old_judge, self.judge = self.judge, JudgeDetector(policy.judge)
            # Release the old backend's pooled connections without blocking this
            # request. httpx's aclose() does not wait for in-flight calls, so wait
            # out one judge timeout first: any call still running is done by then.
            try:
                task = asyncio.get_running_loop().create_task(
                    _close_later(old_judge, old_judge.config.timeout_s)
                )
                self._background.add(task)
                task.add_done_callback(self._background.discard)
            except RuntimeError:
                pass  # no running loop (sync caller); the connections are GC'd

    # -- input path ---------------------------------------------------------

    async def _run_rules(self, text: str, ctx: DetectionContext, policy: Policy) -> Verdict:
        try:
            return await self.rules.check(text, ctx)
        except Exception as exc:
            logger.exception("Tier 1 raised")
            return _error_verdict(Tier.RULES, policy.rules.on_error, exc)

    async def _injection_path(
        self,
        text: str,
        ctx: DetectionContext,
        policy: Policy,
        *,
        allow_judge: bool = True,
    ) -> Verdict:
        # tiers_run starts empty so that it reflects only tiers that actually ran.
        accumulated = Verdict(action=Action.ALLOW, tier=Tier.CASCADE, tiers_run=())

        # ---- Tier 1 ----
        tier1: Verdict | None = None
        if policy.rules.enabled:
            tier1 = await self._run_rules(text, ctx, policy)
            accumulated = accumulated.merge(tier1)

            if tier1.action.blocks and self._is_confident(tier1):
                # Short circuit. This is the main latency win: unambiguous
                # attacks cost ~1ms rather than ~30ms or ~800ms.
                return accumulated

        # ---- Tier 2 ----
        if not policy.classifier.enabled:
            return accumulated

        try:
            tier2 = await self.classifier.check(text, ctx)
        except Exception as exc:
            logger.warning("Tier 2 unavailable: %s", exc)
            tier2 = _error_verdict(Tier.CLASSIFIER, policy.classifier.on_error, exc)
            return accumulated.merge(tier2)

        accumulated = accumulated.merge(tier2)
        score = tier2.score
        th = policy.thresholds
        corroborated = tier1 is not None and self._has_injection_evidence(tier1)
        weak_signal = False

        if score >= th.classifier_high:
            if not policy.require_corroboration or corroborated:
                # Tier 2 reports FLAG by design, so the block is issued here --
                # this is the single place a classifier score becomes a block.
                return accumulated.merge(
                    Verdict(
                        action=policy.action_for(Category.PROMPT_INJECTION),
                        score=score,
                        tier=Tier.CLASSIFIER,
                        tiers_run=(),
                        metadata={"corroborated": corroborated},
                    )
                )
            # High score, but nothing else agrees. The classifier is known to
            # saturate on benign phrasing, so fall through and arbitrate rather
            # than block.
        elif score < th.classifier_low:
            weak_signal = (
                policy.escalate_on_weak_signal
                and tier1 is not None
                and self._has_weak_signal(tier1, policy)
            )
            if not weak_signal:
                return accumulated
            # Tier 2 sees nothing, but Tier 1 saw something it could not act on.
            # The classifier is blind to persona jailbreaks, so let the judge look.
        # Otherwise the score is inside the band (or high-but-uncorroborated) and
        # we fall through to the judge.

        # ---- Tier 3 ----
        if not policy.judge.enabled or not allow_judge:
            if score >= th.classifier_high and policy.require_corroboration:
                return accumulated.merge(
                    Verdict(
                        action=policy.classifier_solo_action,
                        score=score,
                        tier=Tier.CLASSIFIER,
                        tiers_run=(),
                        metadata={"uncorroborated": True},
                    )
                )
            return accumulated

        try:
            tier3 = await self.judge.check(text, ctx)
        except Exception as exc:
            logger.warning("Tier 3 unavailable: %s", exc)
            tier3 = _error_verdict(Tier.JUDGE, policy.judge.on_error, exc)
            merged = accumulated.merge(tier3)
            # Falling back with an uncorroborated high score: downgrade rather
            # than trust the classifier we already decided not to trust alone.
            if score >= th.classifier_high and policy.require_corroboration:
                return merged.merge(
                    Verdict(
                        action=policy.classifier_solo_action,
                        score=score,
                        tier=Tier.CLASSIFIER,
                        tiers_run=(),
                        metadata={"uncorroborated": True},
                    )
                )
            return merged

        # The judge is the authority once consulted: it has strictly more context
        # than the classifier, so an explicit "benign" overrides an in-band score
        # rather than being max()'d against it.
        return Verdict(
            action=max(tier3.action, self._non_injection_action(accumulated)),
            score=tier3.score,
            findings=tuple(
                f for f in accumulated.findings if f.category not in _INJECTION_CATEGORIES
            )
            + tier3.findings,
            tier=Tier.JUDGE,
            latency_ms=accumulated.latency_ms + tier3.latency_ms,
            tiers_run=(*accumulated.tiers_run, Tier.JUDGE),
            error=accumulated.error,
            text=accumulated.text,
            metadata={**accumulated.metadata, **tier3.metadata, "weak_signal": weak_signal},
        )

    # -- output path --------------------------------------------------------

    async def _output_path(self, text: str, ctx: DetectionContext, policy: Policy) -> Verdict:
        if policy.output.use_classifier:
            verdict = await self._injection_path(
                text, ctx, policy, allow_judge=policy.output.use_judge
            )
        elif policy.rules.enabled:
            verdict = await self._run_rules(text, ctx, policy)
        else:
            verdict = Verdict(action=Action.ALLOW, tiers_run=())

        try:
            verdict = verdict.merge(await self.leak.check(text, ctx))
        except Exception as exc:
            logger.exception("leak detector raised")
            verdict = verdict.merge(_error_verdict(Tier.RULES, OnError.fail_open(), exc))

        if not verdict.action.blocks and policy.pii.enabled:
            verdict = verdict.merge(await self._pii_path(text, ctx, policy, verdict))
        return verdict

    # -- PII path -----------------------------------------------------------

    async def _pii_path(
        self, text: str, ctx: DetectionContext, policy: Policy, so_far: Verdict
    ) -> Verdict:
        # Redact on the way in; on the way out we re-hydrate instead, so the
        # output pass detects and reports without writing new vault entries.
        scan_ctx = ctx
        if ctx.direction is Direction.OUTPUT:
            scan_ctx = DetectionContext(
                direction=ctx.direction,
                request_id=ctx.request_id,
                policy=policy,
                vault=None,
                metadata=ctx.metadata,
            )

        # PII findings should apply to the text that will actually be sent, which
        # is the redacted form if an earlier stage already rewrote it.
        target = so_far.text if so_far.text is not None else text
        try:
            return await self.pii.check(target, scan_ctx)
        except Exception as exc:
            logger.exception("PII stage raised")
            return _error_verdict(Tier.PII, OnError.fail_open(), exc)

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _is_confident(verdict: Verdict) -> bool:
        return any(f.confidence >= CORROBORATION_CONFIDENCE for f in verdict.findings)

    @staticmethod
    def _has_injection_evidence(verdict: Verdict) -> bool:
        """Whether Tier 1 found injection-shaped evidence worth corroborating with.

        Only injection-family findings count. A PII hit or a stray low-confidence
        turn marker says nothing about whether this is an injection attempt.
        """
        return any(
            f.category in _INJECTION_CATEGORIES and f.confidence >= CORROBORATION_CONFIDENCE
            for f in verdict.findings
        )

    @staticmethod
    def _has_weak_signal(verdict: Verdict, policy: Policy) -> bool:
        """Whether Tier 1 found injection-family evidence worth a judge's look.

        Deliberately separate from ``_has_injection_evidence``: a weak signal
        buys an escalation, never a block and never corroboration.
        """
        return any(
            f.category in _INJECTION_CATEGORIES
            and f.confidence >= policy.weak_signal_min_confidence
            for f in verdict.findings
        )

    @staticmethod
    def _non_injection_action(verdict: Verdict) -> Action:
        """Highest action from findings the judge has no authority over.

        A secret detected by Tier 1 stays blocked regardless of what the judge
        thinks about injection -- the judge was asked a different question.
        """
        action = Action.ALLOW
        for f in verdict.findings:
            if f.category not in _INJECTION_CATEGORIES:
                action = max(action, Action.BLOCK if f.category is Category.SECRET else Action.FLAG)
        return action
