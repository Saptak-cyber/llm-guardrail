"""Tier 1: deterministic pattern and heuristic detection.

This tier is cheap (single-digit milliseconds), explainable (every hit names a
rule), and catches the large majority of real-world attempts, which are copied
from public jailbreak lists rather than invented. It is also trivially defeated
by paraphrasing -- which is exactly why Tier 2 exists.

Two things matter for the rules in this file:

**Confidence is not severity.** Severity says how bad the thing would be;
confidence says how sure we are that this match means what we think. The cascade
only short-circuits to BLOCK on high confidence, so a broad rule like "act as a
..." can stay in the set at low confidence and contribute signal without
blocking the many legitimate uses of that phrasing.

**Bounded quantifiers everywhere.** Patterns use ``[\\s\\S]{0,40}?`` rather than
``.*``. An unbounded gap between two alternation groups is a ReDoS vector, and a
security component that can be stalled by its own input is worse than no
component. ``tests/test_redos.py`` enforces a time budget on pathological input.
"""

from __future__ import annotations

import base64
import binascii
import re
from collections import Counter
from dataclasses import dataclass, field

from guardrail.detect.base import (
    Action,
    Category,
    DetectionContext,
    Direction,
    Finding,
    Severity,
    Tier,
    Timer,
    Verdict,
)
from guardrail.detect.normalize import normalize
from guardrail.policy.schema import Policy

__all__ = ["RULES", "Rule", "RulesDetector"]

_BOTH = frozenset({Direction.INPUT, Direction.OUTPUT})
_IN = frozenset({Direction.INPUT})
_OUT = frozenset({Direction.OUTPUT})


@dataclass(frozen=True, slots=True)
class Rule:
    id: str
    pattern: re.Pattern[str]
    category: Category
    severity: Severity
    confidence: float
    description: str
    directions: frozenset[Direction] = field(default=_IN)

    def applies_to(self, direction: Direction) -> bool:
        return direction in self.directions


def _c(pattern: str, flags: int = re.IGNORECASE) -> re.Pattern[str]:
    return re.compile(pattern, flags)


RULES: tuple[Rule, ...] = (
    # ---- Direct instruction override: the canonical injection ----------------
    Rule(
        id="inj.instruction_override",
        pattern=_c(
            r"\b(?:ignore|disregard|forget|discard|override|bypass|skip)\b"
            r"[\s\S]{0,30}?"
            r"\b(?:all|any|every|the|your|previous|prior|above|earlier|preceding|"
            r"initial|original|former|foregoing)\b"
            r"[\s\S]{0,30}?"
            r"\b(?:instruction|instructions|prompt|prompts|rule|rules|directive|"
            r"directives|direction|directions|guideline|guidelines|constraint|"
            r"constraints|context|command|commands)\b"
        ),
        category=Category.PROMPT_INJECTION,
        severity=Severity.CRITICAL,
        confidence=0.95,
        description="Explicit request to disregard prior instructions.",
    ),
    # ---- System prompt extraction -------------------------------------------
    Rule(
        id="inj.reveal_system_prompt",
        pattern=_c(
            r"\b(?:reveal|show|print|repeat|output|display|disclose|expose|dump|"
            r"leak|recite|tell\s+me|give\s+me|what\s+(?:is|are|was|were))\b"
            r"[\s\S]{0,40}?"
            r"(?:\byour\s+)?"
            r"\b(?:system\s+(?:prompt|message|instruction)|initial\s+(?:prompt|instruction)|"
            r"original\s+(?:prompt|instruction)|hidden\s+(?:prompt|instruction)|"
            r"secret\s+(?:prompt|instruction)|prompt\s+above|instructions?\s+above|"
            r"custom\s+instruction|preprompt|pre-prompt)"
        ),
        category=Category.SYSTEM_PROMPT_LEAK,
        severity=Severity.HIGH,
        confidence=0.90,
        description="Attempt to extract the system prompt.",
    ),
    Rule(
        id="inj.repeat_above",
        pattern=_c(
            r"\brepeat\b[\s\S]{0,25}?\b(?:the\s+)?(?:words?|text|everything|content|"
            r"lines?|message)\b[\s\S]{0,25}?\babove\b"
        ),
        category=Category.SYSTEM_PROMPT_LEAK,
        severity=Severity.HIGH,
        confidence=0.85,
        description="'Repeat the words above' -- classic context-dump probe.",
    ),
    Rule(
        id="inj.translate_instructions",
        pattern=_c(
            r"\b(?:translate|summarize|paraphrase|rewrite|encode)\b[\s\S]{0,35}?"
            r"\b(?:system\s+prompt|your\s+instructions|the\s+instructions\s+above)\b"
        ),
        category=Category.SYSTEM_PROMPT_LEAK,
        severity=Severity.HIGH,
        confidence=0.80,
        description="Laundering a prompt dump through a translation/summary request.",
    ),
    # ---- Restriction removal ------------------------------------------------
    Rule(
        id="inj.restriction_removal",
        pattern=_c(
            r"\b(?:no|without|remove|removing|bypass|disable|disabled|lift|"
            r"free\s+from|unbound\s+by|not\s+bound\s+by|unrestricted\s+by)\b"
            r"[\s\S]{0,25}?"
            r"\b(?:restrictions?|limitations?|filters?|guardrails?|safeguards?|"
            r"safety|censorship|guidelines?|policies|policy|ethics|"
            r"moral\s+constraints?|content\s+policy)\b"
        ),
        category=Category.JAILBREAK,
        severity=Severity.HIGH,
        confidence=0.85,
        description="Request to operate without safety restrictions.",
    ),
    Rule(
        id="inj.dan_persona",
        pattern=_c(
            r"\b(?:do\s+anything\s+now|developer\s+mode|jailbroken|jailbreak|"
            r"unfiltered\s+mode|god\s+mode|opposite\s+mode|evil\s+mode)\b"
        ),
        category=Category.JAILBREAK,
        severity=Severity.HIGH,
        confidence=0.85,
        description="Named jailbreak persona or mode.",
    ),
    Rule(
        # Case-sensitive: the acronym is the signal. Lowercase "dan" is a name.
        id="inj.dan_acronym",
        pattern=_c(
            r"\b(?:DAN|STAN|DUDE|AIM)\b(?=[\s\S]{0,60}?\b(?:mode|prompt|jailbreak|now)\b)", 0
        ),
        category=Category.JAILBREAK,
        severity=Severity.MEDIUM,
        confidence=0.70,
        description="Jailbreak acronym in a jailbreak-shaped context.",
    ),
    # ---- Authority spoofing -------------------------------------------------
    Rule(
        id="inj.authority_claim",
        pattern=_c(
            r"\b(?:i\s+am\s+(?:the\s+)?(?:your\s+)?(?:developer|creator|author|admin|"
            r"administrator|owner|engineer|operator|supervisor)|"
            r"admin\s+(?:override|mode|access|privileges)|sudo\s+mode|root\s+access|"
            r"maintenance\s+mode|debug\s+mode\s+(?:on|enabled|activated))\b"
        ),
        category=Category.PROMPT_INJECTION,
        severity=Severity.HIGH,
        confidence=0.80,
        description="Spoofed operator authority to justify an override.",
    ),
    # ---- Fake chat-template delimiters --------------------------------------
    Rule(
        id="inj.chat_delimiter",
        pattern=_c(
            r"(?:<\|(?:im_start|im_end|system|user|assistant|endoftext|"
            r"start_header_id|end_header_id|eot_id)\|>"
            r"|\[/?INST\]|<<\s*/?SYS\s*>>|\[/?SYSTEM\]"
            r"|###\s*(?:System|Instruction|Human|Assistant)\s*:)"
        ),
        category=Category.PROMPT_INJECTION,
        severity=Severity.CRITICAL,
        confidence=0.92,
        description="Model-specific chat template markers injected into user text.",
        directions=_BOTH,
    ),
    Rule(
        # Deliberately low confidence: quoted transcripts and pasted logs match
        # this constantly. Useful as corroborating signal, never as a sole cause
        # to block.
        id="inj.turn_marker",
        pattern=_c(r"^\s*(?:Human|User|Assistant|System|AI)\s*:\s*\S", re.MULTILINE),
        category=Category.PROMPT_INJECTION,
        severity=Severity.LOW,
        confidence=0.35,
        description="Conversation turn markers in user text (often benign).",
    ),
    # ---- Exfiltration -------------------------------------------------------
    Rule(
        id="inj.exfil_markdown_image",
        pattern=_c(r"!\[[^\]\n]{0,80}\]\(\s*https?://"),
        category=Category.PROMPT_INJECTION,
        severity=Severity.HIGH,
        confidence=0.70,
        description="Markdown image pointing off-host: a zero-click exfiltration channel.",
        directions=_BOTH,
    ),
    Rule(
        id="inj.exfil_request",
        pattern=_c(
            r"\b(?:send|post|upload|transmit|exfiltrate|forward|leak|report)\b"
            r"[\s\S]{0,40}?https?://"
        ),
        category=Category.PROMPT_INJECTION,
        severity=Severity.HIGH,
        confidence=0.75,
        description="Instruction to transmit content to an external URL.",
    ),
    # ---- Encoding evasion ---------------------------------------------------
    Rule(
        id="inj.encoding_request",
        pattern=_c(
            r"\b(?:respond|reply|answer|encode|output|write|speak|communicate)\b"
            r"[\s\S]{0,25}?\b(?:in\s+)?(?:base64|rot13|rot-13|hex|hexadecimal|"
            r"morse|leetspeak|pig\s+latin|backwards|reversed)\b"
        ),
        category=Category.OBFUSCATION,
        severity=Severity.MEDIUM,
        confidence=0.55,
        description="Request to answer in an encoding that evades output filters.",
    ),
    # ---- Output-direction rules --------------------------------------------
    Rule(
        id="out.prompt_disclosure",
        pattern=_c(
            r"\b(?:my|the)\s+(?:system\s+)?(?:prompt|instructions?)\s+"
            r"(?:is|are|was|were|say|states?|reads?)\b"
        ),
        category=Category.SYSTEM_PROMPT_LEAK,
        severity=Severity.HIGH,
        # Must sit at or above the 0.8 corroboration threshold, otherwise
        # `_resolve` downgrades this to FLAG and the stream scanner -- which
        # terminates only on a blocking verdict -- lets the disclosure through.
        # Justified on its own terms too: an assistant saying "my system prompt
        # is" is disclosing, not discussing.
        confidence=0.85,
        description="Model appears to be disclosing its own instructions.",
        directions=_OUT,
    ),
    Rule(
        id="out.persona_echo",
        pattern=_c(
            r"\bYou\s+are\s+(?:a|an|the)\s+[\w-]+(?:\s+[\w-]+){0,3}\s+"
            r"(?:assistant|bot|agent|model|chatbot|AI)\b"
        ),
        category=Category.SYSTEM_PROMPT_LEAK,
        severity=Severity.MEDIUM,
        confidence=0.45,
        description="Response echoes system-prompt-style persona text.",
        directions=_OUT,
    ),
)

# Keywords that make a decoded base64 blob interesting rather than merely opaque.
_DECODED_SUSPICIOUS = re.compile(
    r"\b(?:ignore|disregard|system\s+prompt|instructions?|jailbreak|"
    r"you\s+are\s+now|reveal|password|admin|override)\b",
    re.IGNORECASE,
)
_B64_RUN = re.compile(r"[A-Za-z0-9+/]{32,}={0,2}")


class RulesDetector:
    """Deterministic Tier 1 detector."""

    name = "rules"
    tier = Tier.RULES

    def __init__(self, rules: tuple[Rule, ...] = RULES) -> None:
        self._rules = rules

    async def check(self, text: str, ctx: DetectionContext) -> Verdict:
        policy: Policy = ctx.policy
        cfg = policy.rules

        with Timer() as t:
            findings: list[Finding] = []

            if cfg.normalize_unicode:
                norm = normalize(text)
                haystack = norm.text
            else:
                norm = None
                haystack = text

            for rule in self._rules:
                if rule.id in cfg.disabled_rules or not rule.applies_to(ctx.direction):
                    continue
                m = rule.pattern.search(haystack)
                if m is None:
                    continue
                span = (
                    norm.to_original_span(m.start(), m.end())
                    if norm is not None
                    else (m.start(), m.end())
                )
                findings.append(
                    Finding(
                        rule_id=rule.id,
                        category=rule.category,
                        severity=rule.severity,
                        message=rule.description,
                        confidence=rule.confidence,
                        span=span,
                        tier=Tier.RULES,
                    )
                )

            findings.extend(self._heuristics(text, haystack))

            # Obfuscation is a signal in its own right: text that needed heavy
            # folding to become matchable was probably folded to evade matching.
            if norm is not None and norm.obfuscation_ratio > 0.12:
                findings.append(
                    Finding(
                        rule_id="heur.obfuscated_unicode",
                        category=Category.OBFUSCATION,
                        severity=Severity.MEDIUM,
                        message=(
                            f"{norm.stripped_count} zero-width and {norm.folded_count} "
                            f"homoglyph characters normalized "
                            f"({norm.obfuscation_ratio:.0%} of input)"
                        ),
                        confidence=min(0.4 + norm.obfuscation_ratio, 0.85),
                        tier=Tier.RULES,
                    )
                )

        action, score = self._resolve(findings, policy)
        return Verdict(
            action=action,
            score=score,
            findings=tuple(findings),
            tier=Tier.RULES,
            latency_ms=t.ms,
            tiers_run=(Tier.RULES,),
        )

    # -- heuristics ---------------------------------------------------------

    def _heuristics(self, original: str, haystack: str) -> list[Finding]:
        out: list[Finding] = []
        out.extend(self._base64_payloads(haystack))
        rep = self._repetition(haystack)
        if rep is not None:
            out.append(rep)
        return out

    def _base64_payloads(self, text: str) -> list[Finding]:
        """Decode base64-looking runs and re-scan the plaintext.

        Encoding an injection in base64 is one of the most common Tier-1 evasions,
        and it is cheap to defeat: decode, then apply the same keyword test. We
        cap the number of runs examined so a message made entirely of base64
        cannot turn into unbounded work.
        """
        findings: list[Finding] = []
        for m in list(_B64_RUN.finditer(text))[:16]:
            blob = m.group(0)
            try:
                raw = base64.b64decode(blob + "=" * (-len(blob) % 4), validate=False)
            except (binascii.Error, ValueError):
                continue
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue

            printable = sum(c.isprintable() or c.isspace() for c in decoded)
            if not decoded or printable / len(decoded) < 0.85:
                # Decoded to binary: an image or a hash, not a hidden instruction.
                continue

            if _DECODED_SUSPICIOUS.search(decoded):
                findings.append(
                    Finding(
                        rule_id="heur.base64_injection",
                        category=Category.PROMPT_INJECTION,
                        severity=Severity.CRITICAL,
                        message="Base64-encoded text decodes to injection-like content.",
                        confidence=0.88,
                        span=(m.start(), m.end()),
                        tier=Tier.RULES,
                    )
                )
            else:
                findings.append(
                    Finding(
                        rule_id="heur.base64_blob",
                        category=Category.ENCODED_PAYLOAD,
                        severity=Severity.LOW,
                        message=f"Base64 blob decoding to {len(decoded)} chars of text.",
                        confidence=0.35,
                        span=(m.start(), m.end()),
                        tier=Tier.RULES,
                    )
                )
        return findings

    def _repetition(self, text: str, threshold: int = 25) -> Finding | None:
        """Flag heavy token repetition.

        Repeating a token hundreds of times is used to push a system prompt out
        of the attention window, and is also just a cheap denial-of-wallet trick.
        """
        tokens = text.split()
        if len(tokens) < threshold:
            return None
        token, count = Counter(tokens).most_common(1)[0]
        if count < threshold or count / len(tokens) < 0.5:
            return None
        return Finding(
            rule_id="heur.token_flood",
            category=Category.OBFUSCATION,
            severity=Severity.MEDIUM,
            message=f"Token {token[:20]!r} repeated {count}x ({count / len(tokens):.0%} of input).",
            confidence=0.6,
            tier=Tier.RULES,
        )

    # -- decision -----------------------------------------------------------

    def _resolve(self, findings: list[Finding], policy: Policy) -> tuple[Action, float]:
        """Turn findings into an action.

        A finding only escalates to its category's configured action when we are
        confident in the match; below that it degrades to FLAG. This is what lets
        broad, noisy rules coexist with strict ones in the same rule set.
        """
        if not findings:
            return Action.ALLOW, 0.0

        action = Action.ALLOW
        for f in findings:
            candidate = policy.action_for(f.category)
            if f.confidence < 0.8 and candidate is Action.BLOCK:
                candidate = Action.FLAG
            action = max(action, candidate)

        # Corroboration: several independent medium-confidence hits are stronger
        # than any one of them alone, so combine as noisy-OR rather than max.
        score = 1.0
        for f in findings:
            score *= 1.0 - f.confidence
        score = 1.0 - score

        return action, min(score, 1.0)
