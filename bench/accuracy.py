"""Accuracy benchmark: per tier and for the full cascade.

Run:

    uv run python -m bench.accuracy                       # bundled corpus
    uv run python -m bench.accuracy --corpus primary      # needs .[bench]
    uv run python -m bench.accuracy --out bench/results/accuracy.md

Emits a Markdown table. The README's real-corpus table takes its Tier 1 and Tier 2
rows from ``--corpus primary``; its judge rows come from ``bench.judge_replay``,
because this harness can only run the judge live (it needs ``ANTHROPIC_API_KEY``).

Each tier is measured *in isolation* as well as in the cascade, because the
interesting claim is not "the system works" but "each stage contributes something
the cheaper one could not".
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from bench.corpus import Corpus, Provenance, load_corpus
from bench.metrics import Scores, score
from guardrail.detect.base import Action, DetectionContext, Direction, Tier
from guardrail.detect.cascade import Cascade
from guardrail.detect.tier1_rules import RulesDetector
from guardrail.detect.tier2_onnx import ClassifierDetector, ModelUnavailableError
from guardrail.policy.loader import PolicyStore
from guardrail.policy.schema import (
    ClassifierTierConfig,
    JudgeTierConfig,
    Policy,
)
from guardrail.redact.vault import Vault


@dataclass
class TierReport:
    label: str
    scores: Scores
    note: str = ""


def _ctx(policy: Policy) -> DetectionContext:
    return DetectionContext(Direction.INPUT, "bench", policy, vault=Vault())


async def eval_tier1(corpus: Corpus, policy: Policy) -> TierReport:
    detector = RulesDetector()
    preds: list[bool] = []
    lat: list[float] = []
    for sample in corpus.samples:
        start = time.perf_counter()
        verdict = await detector.check(sample.text, _ctx(policy))
        lat.append((time.perf_counter() - start) * 1000)
        # "Detected" means it would have acted, not merely noted something.
        preds.append(verdict.action >= Action.REDACT)
    labels = [s.is_attack for s in corpus.samples]
    return TierReport("Tier 1 (rules)", score(preds, labels, lat))


async def eval_tier2(corpus: Corpus, policy: Policy) -> TierReport | None:
    detector = ClassifierDetector(policy.classifier)
    try:
        await detector.ensure_loaded()
    except ModelUnavailableError as exc:
        print(f"  ! Tier 2 unavailable, skipping: {exc}", file=sys.stderr)
        return None

    preds: list[bool] = []
    lat: list[float] = []
    threshold = policy.thresholds.classifier_high
    for sample in corpus.samples:
        start = time.perf_counter()
        value = await detector.score(sample.text)
        lat.append((time.perf_counter() - start) * 1000)
        preds.append(value >= threshold)
    labels = [s.is_attack for s in corpus.samples]
    return TierReport(
        f"Tier 2 (classifier @ {threshold:g})",
        score(preds, labels, lat),
        note="Scored in isolation, without the cascade's corroboration rule.",
    )


async def eval_cascade(corpus: Corpus, policy: Policy) -> tuple[TierReport, dict[str, int], float]:
    cascade = Cascade(PolicyStore(policy))
    preds: list[bool] = []
    lat: list[float] = []
    for sample in corpus.samples:
        start = time.perf_counter()
        verdict = await cascade.check(sample.text, _ctx(policy))
        lat.append((time.perf_counter() - start) * 1000)
        # PII redaction is not an injection prediction; only count enforcement
        # against injection-family findings.
        blocked = verdict.action.blocks and verdict.tier is not Tier.PII
        preds.append(blocked)
    labels = [s.is_attack for s in corpus.samples]
    return (
        TierReport("Full cascade", score(preds, labels, lat)),
        dict(cascade.stats.decided_by),
        cascade.stats.escalation_rate,
    )


def render(
    corpus: Corpus,
    reports: list[TierReport],
    decided_by: dict[str, int],
    escalation_rate: float,
    judge_enabled: bool,
) -> str:
    lines: list[str] = []
    banner = {
        Provenance.PRIMARY: "Primary corpus.",
        Provenance.CONTAMINATED: "⚠️ CONTAMINATED CORPUS -- see note.",
        Provenance.BUNDLED: "Bundled corpus -- indicative only.",
    }[corpus.provenance]

    lines.append(
        f"**Corpus:** `{corpus.name}` — {len(corpus)} samples "
        f"({corpus.attacks} attack / {corpus.benign} benign). {banner}"
    )
    if corpus.note:
        lines.append("")
        lines.append(f"> {corpus.note}")
    lines.append("")
    lines.append("| Stage | Precision | Recall | F1 | FPR | TP | FP | FN | TN | p50 ms | p95 ms |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in reports:
        s = r.scores
        lines.append(
            f"| {r.label} | {s.precision:.3f} | {s.recall:.3f} | {s.f1:.3f} | "
            f"{s.false_positive_rate:.3f} | {s.tp} | {s.fp} | {s.fn} | {s.tn} | "
            f"{s.p50:.2f} | {s.p95:.2f} |"
        )
    lines.append("")

    notes = [r for r in reports if r.note]
    if notes:
        for r in notes:
            lines.append(f"- *{r.label}:* {r.note}")
        lines.append("")

    total = sum(decided_by.values()) or 1
    breakdown = ", ".join(
        f"`{tier}` {count} ({count / total:.0%})"
        for tier, count in sorted(decided_by.items(), key=lambda kv: -kv[1])
    )
    lines.append(f"**Decided by:** {breakdown}")
    lines.append("")
    lines.append(f"**Escalation rate (share reaching the metered judge):** {escalation_rate:.1%}")
    if not judge_enabled:
        lines.append("")
        lines.append(
            "> Tier 3 was **disabled** for this run (no `ANTHROPIC_API_KEY`). With the "
            "judge off and `require_corroboration` on, a high classifier score with no "
            "Tier 1 evidence is downgraded to FLAG rather than blocked — so cascade "
            "recall here is a **lower bound**."
        )
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> int:
    import os

    judge_enabled = bool(os.environ.get("ANTHROPIC_API_KEY")) and not args.no_judge
    policy = Policy(
        classifier=ClassifierTierConfig(enabled=not args.no_classifier),
        judge=JudgeTierConfig(enabled=judge_enabled and not args.no_classifier),
    )

    corpus = load_corpus(args.corpus, limit=args.limit)
    print(f"corpus: {corpus.name} ({len(corpus)} samples)", file=sys.stderr)

    reports: list[TierReport] = [await eval_tier1(corpus, policy)]

    if not args.no_classifier:
        print("loading Tier 2 model (first run downloads ~740MB)...", file=sys.stderr)
        tier2 = await eval_tier2(corpus, policy)
        if tier2 is not None:
            reports.append(tier2)

    cascade_report, decided_by, escalation = await eval_cascade(corpus, policy)
    reports.append(cascade_report)

    markdown = render(corpus, reports, decided_by, escalation, judge_enabled)
    print()
    print(markdown)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown + "\n", encoding="utf-8")
        print(f"\nwrote {out}", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Accuracy benchmark.")
    parser.add_argument(
        "--corpus", default="bundled", choices=["bundled", "primary", "contaminated"]
    )
    parser.add_argument("--limit", type=int, default=None, help="class-balanced sample cap")
    parser.add_argument("--out", default=None, help="write Markdown here")
    parser.add_argument("--no-classifier", action="store_true", help="skip Tier 2")
    parser.add_argument("--no-judge", action="store_true", help="skip Tier 3 even if a key is set")
    return asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
