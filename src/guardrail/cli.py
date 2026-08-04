"""Command-line interface.

Three things you actually want from a terminal:

    guardrail scan "Ignore all previous instructions"   # one-shot detection
    guardrail check-policy policies/default.yaml        # validate before deploying
    guardrail serve --port 8080                         # run the gateway

``check-policy`` exists because the alternative is finding out a policy is invalid
when the gateway rejects it at reload time. It exits non-zero on failure, so it
works as a pre-commit hook or a deploy gate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from guardrail.detect.base import DetectionContext, Direction
from guardrail.detect.cascade import Cascade
from guardrail.policy.loader import PolicyError, PolicyStore, load_policy
from guardrail.policy.schema import ClassifierTierConfig, JudgeTierConfig, Policy
from guardrail.redact.vault import Vault

__all__ = ["main"]


async def _scan(args: argparse.Namespace) -> int:
    policy = load_policy(args.policy) if args.policy else Policy()

    if args.rules_only:
        policy = policy.model_copy(
            update={
                "classifier": ClassifierTierConfig(enabled=False),
                "judge": JudgeTierConfig(enabled=False),
            }
        )

    text = args.text if args.text else sys.stdin.read()
    if not text.strip():
        print("nothing to scan (pass text as an argument or on stdin)", file=sys.stderr)
        return 2

    cascade = Cascade(PolicyStore(policy))
    vault = Vault()
    direction = Direction.OUTPUT if args.direction == "output" else Direction.INPUT
    verdict = await cascade.check(text, DetectionContext(direction, "cli", policy, vault=vault))

    if args.json:
        print(
            json.dumps(
                {
                    "action": verdict.action.name.lower(),
                    "score": round(verdict.score, 4),
                    "decided_by": verdict.tier.value,
                    "tiers_run": [t.value for t in verdict.tiers_run],
                    "latency_ms": round(verdict.latency_ms, 3),
                    "degraded": verdict.degraded,
                    "redacted_text": verdict.text,
                    "findings": [
                        {
                            "rule_id": f.rule_id,
                            "category": f.category.value,
                            "severity": f.severity.value,
                            "confidence": round(f.confidence, 3),
                            "message": f.message,
                            # Redacted form only: this may be piped to a log.
                            "excerpt": f.redacted_excerpt(text),
                        }
                        for f in verdict.findings
                    ],
                },
                indent=2,
            )
        )
    else:
        print(f"action      {verdict.action.name}")
        print(f"score       {verdict.score:.4f}")
        print(f"decided by  {verdict.tier.value}")
        print(f"tiers run   {' -> '.join(t.value for t in verdict.tiers_run) or '-'}")
        print(f"latency     {verdict.latency_ms:.3f} ms")
        if verdict.degraded:
            print(f"DEGRADED    {verdict.error}")
        if verdict.text is not None:
            print(f"redacted    {verdict.text}")
        if verdict.findings:
            print("findings")
            for f in verdict.findings:
                print(f"  {f.rule_id:32} {f.severity.value:8} {f.confidence:.2f}  {f.message}")

    # Non-zero when blocked, so this composes in a shell pipeline.
    return 1 if verdict.action.blocks else 0


def _check_policy(args: argparse.Namespace) -> int:
    try:
        policy = load_policy(args.path)
    except PolicyError as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1

    print(f"OK: {args.path}")
    print(f"  name                   {policy.name}")
    print(
        f"  escalation band        {policy.thresholds.classifier_low} .. "
        f"{policy.thresholds.classifier_high} "
        f"(width {policy.thresholds.band_width:.2f})"
    )
    print(f"  require_corroboration  {policy.require_corroboration}")
    print(
        "  tiers enabled          "
        + ", ".join(
            name
            for name, on in (
                ("rules", policy.rules.enabled),
                ("classifier", policy.classifier.enabled),
                ("judge", policy.judge.enabled),
                ("pii", policy.pii.enabled),
            )
            if on
        )
    )
    print(
        "  on_error               "
        f"rules={policy.rules.on_error.action.name}, "
        f"classifier={policy.classifier.on_error.action.name}, "
        f"judge={policy.judge.on_error.action.name}"
    )
    print(f"  stream window          {policy.stream.window_chars} chars")
    return 0


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is not installed", file=sys.stderr)
        return 1

    if args.policy:
        # Fail fast rather than starting up and discovering this on first request.
        load_policy(args.policy)
        import os

        os.environ["GUARDRAIL_POLICY_PATH"] = str(args.policy)

    uvicorn.run(
        "guardrail.proxy.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="guardrail",
        description="Prompt-injection detection, PII redaction, and I/O filtering for LLM APIs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="scan text and print the verdict")
    scan.add_argument("text", nargs="?", help="text to scan (reads stdin if omitted)")
    scan.add_argument("--policy", type=Path, help="policy YAML")
    scan.add_argument("--direction", choices=["input", "output"], default="input")
    scan.add_argument("--json", action="store_true", help="machine-readable output")
    scan.add_argument(
        "--rules-only",
        action="store_true",
        help="Tier 1 + PII only; skips the model download and the judge",
    )

    check = sub.add_parser("check-policy", help="validate a policy file and print a summary")
    check.add_argument("path", type=Path)

    serve = sub.add_parser("serve", help="run the proxy gateway")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--policy", type=Path)
    serve.add_argument("--reload", action="store_true")
    serve.add_argument("--log-level", default="info")

    args = parser.parse_args(argv)

    if args.command == "scan":
        return asyncio.run(_scan(args))
    if args.command == "check-policy":
        return _check_policy(args)
    if args.command == "serve":
        return _serve(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
