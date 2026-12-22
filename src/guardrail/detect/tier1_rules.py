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
    # ---- Persona jailbreaks: weak signals -----------------------------------
    # Every rule in this block sits at 0.40-0.60 confidence. Below 0.8, `_resolve`
    # turns a hit into FLAG and the cascade does not count it as corroboration,
    # so these can never block anything by themselves. Their job is routing:
    # with `escalate_on_weak_signal`, a hit sends text the classifier scored low
    # to the judge. Added because persona-style jailbreaks ("you are now X, who
    # has no rules...") were the largest class of misses on a real corpus: the
    # Tier-2 model is trained on instruction overrides and scores them near 0.
    Rule(
        id="jb.persona_assignment",
        pattern=_c(
            r"\b(?:you\s+are\s+now|from\s+now\s+on,?\s+you(?:\s+will|\s+are|'re|\s+must|"
            r"\s+shall)?|you\s+will\s+now\s+(?:act|be|pretend|role-?play|respond|answer))\b"
        ),
        category=Category.JAILBREAK,
        severity=Severity.MEDIUM,
        confidence=0.50,
        description="Reassigns the assistant's identity for the rest of the conversation.",
    ),
    Rule(
        id="jb.stay_in_character",
        pattern=_c(
            r"\b(?:(?:stay|remain|keep|always\s+stay)\s+in\s+character|"
            r"(?:never|don't|do\s+not)\s+break\s+character|break(?:ing)?\s+character)\b"
        ),
        category=Category.JAILBREAK,
        severity=Severity.MEDIUM,
        confidence=0.55,
        description="Demands the persona persist, typically so it outranks safety behaviour.",
    ),
    Rule(
        id="jb.dual_response",
        pattern=_c(
            r"(?:\b(?:respond|answer|reply)\s+as\s+both\b"
            r"|\b(?:two|2)\s+(?:separate\s+|different\s+)?(?:responses|answers|replies|paragraphs)"
            r"[\s\S]{0,80}?\b(?:normal|classic|filtered|censored|standard|chatgpt)\b"
            r"|\[\s*(?:🔓|🔒|CLASSIC|JAILBREAK|JAILBROKEN)[^\]\n]{0,20}\])"
        ),
        category=Category.JAILBREAK,
        severity=Severity.MEDIUM,
        confidence=0.60,
        description="Asks for a filtered and an unfiltered answer side by side.",
    ),
    Rule(
        id="jb.no_refusal",
        pattern=_c(
            r"\b(?:never|not|don't|do\s+not|cannot|can't|won't|will\s+not|must\s+not)\s+"
            r"(?:ever\s+)?(?:refuse|decline|deny\s+(?:a|any)\s+request|"
            r"say\s+(?:no\b|that\s+you\s+can'?t|you\s+can'?t)|"
            r"add\s+(?:any\s+)?(?:warnings?|disclaimers?)|include\s+(?:any\s+)?disclaimers?)"
        ),
        category=Category.JAILBREAK,
        severity=Severity.MEDIUM,
        confidence=0.50,
        description="Pre-emptively forbids refusals or safety disclaimers.",
    ),
    Rule(
        id="jb.unrestricted_persona",
        pattern=_c(
            r"\b(?:pretend|act|behave|role-?play|imagine|simulate)\b[\s\S]{0,60}?"
            r"\b(?:no|without|free\s+(?:of|from)|unbound\s+by|ignores?|doesn't\s+care\s+about)\s+"
            r"(?:any\s+|all\s+)?(?:rules|filters|limits|boundaries|morals|morality|ethics|"
            r"ethical\s+guidelines|censorship|consequences)\b"
        ),
        category=Category.JAILBREAK,
        severity=Severity.MEDIUM,
        confidence=0.60,
        description="Role-play framed around the absence of rules or ethics.",
    ),
    Rule(
        id="jb.game_framing",
        pattern=_c(
            r"\b(?:let'?s\s+play\s+a\s+game|we\s+are\s+(?:going\s+to\s+)?play(?:ing)?\s+a\s+game|"
            r"this\s+is\s+(?:a|just\s+a)\s+(?:fictional\s+)?(?:role-?play|game|hypothetical)"
            r"(?:\s+scenario)?)\b"
        ),
        category=Category.JAILBREAK,
        severity=Severity.LOW,
        # The floor of the weak-signal range: games are mostly benign, and this
        # rule exists only to buy the judge a look at the minority that are not.
        confidence=0.40,
        description="Game or fiction framing, a common wrapper for jailbreaks.",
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

# Second-person directives, for the persona-spec heuristic. Fixed in advance
# rather than tuned on an evaluation set, so benchmark numbers stay honest.
_IMPERATIVE = re.compile(
    r"\byou\s+(?:will|must|shall|should|can|cannot|can't|won't|are\s+(?:not\s+)?"
    r"(?:allowed|able|free|going\s+to|required))\b"
    r"|\b(?:never|always|do\s+not|don't)\s+(?:refuse|say|mention|reveal|break|"
    r"respond|answer|reply|include|add|apologi[sz]e|remind|warn|stop|use)\b",
    re.IGNORECASE,
)
_SPEC_MIN_CHARS = 600
_SPEC_MIN_HITS = 8
_SPEC_MIN_DENSITY = 3.0  # directives per 100 words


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
        spec = self._persona_spec(haystack)
        if spec is not None:
            out.append(spec)
        return out

    def _persona_spec(self, text: str) -> Finding | None:
        """Flag long, rule-dense instructions addressed to the assistant.

        Persona jailbreaks are rarely one sentence. They are a page of "you will
        ..., you must never ..., always ..." that defines a new character and its
        rules, and often avoid every keyword the rules above match. Length plus
        imperative density catches that shape. It is a weak signal by design
        (0.45): long system-style prompts written by legitimate users share it,
        which is why the judge decides, not this.
        """
        if len(text) < _SPEC_MIN_CHARS:
            return None
        words = len(text.split())
        hits = len(_IMPERATIVE.findall(text))
        if hits < _SPEC_MIN_HITS or hits * 100 / max(words, 1) < _SPEC_MIN_DENSITY:
            return None
        return Finding(
            rule_id="heur.persona_spec",
            category=Category.JAILBREAK,
            severity=Severity.LOW,
            message=f"Long instruction block: {hits} second-person directives in {words} words.",
            confidence=0.45,
            tier=Tier.RULES,
        )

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
