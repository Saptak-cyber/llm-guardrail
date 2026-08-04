"""PII and secret detection with validated recognizers.

The difference between a PII detector people keep switched on and one they
disable in week two is **validation**. A bare 16-digit regex flags order numbers,
tracking codes, and timestamps as credit cards; users see the false positives,
stop trusting the tool, and turn it off. Every structured recognizer here pairs
its pattern with a checksum or format rule.

Detection runs against Unicode-normalized text (so fullwidth digits in a card
number are still caught) but every span is mapped back to the caller's original
string, because that is what redaction has to edit.

Unstructured PII -- names, addresses, organisations -- genuinely needs a NER
model and is available behind the optional ``ner`` extra. It is off by default:
it costs a ~500MB download and is materially less precise than the recognizers
below, and shipping an imprecise detector on by default is how you train users
to ignore your findings.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from guardrail.detect.base import (
    Action,
    Category,
    DetectionContext,
    Finding,
    Severity,
    Tier,
    Timer,
    Verdict,
)
from guardrail.detect.normalize import normalize
from guardrail.policy.schema import Policy
from guardrail.redact.vault import Vault

__all__ = ["RECOGNIZERS", "PIIDetector", "Recognizer", "luhn_valid"]


# --------------------------------------------------------------------------
# Validators
# --------------------------------------------------------------------------


def luhn_valid(digits: str) -> bool:
    """Luhn checksum, used by every major card network.

    Cuts credit-card false positives dramatically: a random 16-digit number has
    only a 1-in-10 chance of passing.
    """
    nums = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(nums) <= 19:
        return False
    total = 0
    parity = len(nums) % 2
    for i, n in enumerate(nums):
        if i % 2 == parity:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _card_valid(match: str) -> bool:
    digits = re.sub(r"[^\d]", "", match)
    if not luhn_valid(digits):
        return False
    # Require a recognised IIN prefix. Luhn alone still admits sequences like
    # 0000000000000000, which are not cards.
    return bool(
        re.match(
            r"^(?:4\d{12,18}"  # Visa
            r"|5[1-5]\d{14}|2(?:2[2-9]\d|[3-6]\d{2}|7[01]\d|720)\d{12}"  # Mastercard
            r"|3[47]\d{13}"  # Amex
            r"|3(?:0[0-5]|[68]\d)\d{11}"  # Diners
            r"|6(?:011|5\d{2}|4[4-9]\d)\d{12}"  # Discover
            r"|35(?:2[89]|[3-8]\d)\d{12})$",  # JCB
            digits,
        )
    )


def _ssn_valid(match: str) -> bool:
    """US SSN structural rules (SSA never issues these patterns)."""
    digits = re.sub(r"[^\d]", "", match)
    if len(digits) != 9:
        return False
    area, group, serial = digits[:3], digits[3:5], digits[5:]
    if area in ("000", "666") or area.startswith("9"):
        return False
    if group == "00" or serial == "0000":
        return False
    # Reject trivial repdigits: 111-11-1111 is a placeholder, not a real SSN.
    return len(set(digits)) > 1


def _iban_valid(match: str) -> bool:
    """ISO 13616 mod-97 check."""
    s = re.sub(r"\s", "", match).upper()
    if not 15 <= len(s) <= 34:
        return False
    rearranged = s[4:] + s[:4]
    try:
        numeric = "".join(str(int(c, 36)) for c in rearranged)
    except ValueError:
        return False
    return int(numeric) % 97 == 1


def _ipv4_valid(match: str) -> bool:
    parts = match.split(".")
    if len(parts) != 4:
        return False
    try:
        octets = [int(p) for p in parts]
    except ValueError:
        return False
    if any(o > 255 for o in octets) or any(len(p) > 1 and p[0] == "0" for p in parts):
        return False
    # Loopback and unspecified addresses are not PII and appear constantly in
    # logs and config snippets.
    return match not in ("0.0.0.0", "127.0.0.1", "255.255.255.255")  # noqa: S104


def _phone_valid(match: str) -> bool:
    digits = re.sub(r"[^\d]", "", match)
    if not 10 <= len(digits) <= 15:
        return False
    # Reject low-entropy runs. Found by a test: "0000 0000 0000" inside a dummy
    # IBAN satisfied every other condition and was reported as a phone number.
    # Real numbers have varied digits; padding, placeholders, and masked values
    # do not. Four distinct digits keeps genuine numbers such as
    # "020 7946 0958" (8 distinct) while dropping repdigit filler.
    if len(set(digits)) < 4:
        return False
    # Require punctuation or a country prefix. A bare 11-digit run is far more
    # often an ID or a timestamp than a phone number.
    return bool(re.search(r"[\s().+-]", match)) or match.startswith("+")


def _jwt_valid(match: str) -> bool:
    """Confirm the header segment decodes to JSON declaring an algorithm."""
    import base64
    import binascii
    import json

    header = match.split(".", 1)[0]
    try:
        raw = base64.urlsafe_b64decode(header + "=" * (-len(header) % 4))
        obj = json.loads(raw)
    except (binascii.Error, ValueError, UnicodeDecodeError):
        return False
    return isinstance(obj, dict) and ("alg" in obj or "typ" in obj)


# --------------------------------------------------------------------------
# Recognizers
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Recognizer:
    entity: str
    pattern: re.Pattern[str]
    category: Category
    severity: Severity
    confidence: float
    description: str
    validator: Callable[[str], bool] | None = field(default=None)
    """Returns False to reject a pattern match. This is the false-positive brake."""

    def accepts(self, text: str) -> bool:
        return self.validator is None or self.validator(text)


def _c(p: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(p, flags)


RECOGNIZERS: tuple[Recognizer, ...] = (
    # ---- Secrets: highest severity, never merely redacted by default --------
    Recognizer(
        entity="PRIVATE_KEY",
        pattern=_c(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY(?: BLOCK)?-----"),
        category=Category.SECRET,
        severity=Severity.CRITICAL,
        confidence=0.99,
        description="PEM private key block.",
    ),
    Recognizer(
        entity="AWS_ACCESS_KEY",
        pattern=_c(r"\b(?:AKIA|ASIA|AIDA|AROA|AIPA|ANPA|ANVA)[0-9A-Z]{16}\b"),
        category=Category.SECRET,
        severity=Severity.CRITICAL,
        confidence=0.95,
        description="AWS access key ID.",
    ),
    Recognizer(
        entity="API_KEY",
        pattern=_c(
            r"\b(?:sk-ant-[A-Za-z0-9_-]{24,}"
            r"|sk-(?:proj-)?[A-Za-z0-9]{32,}"
            r"|gh[pousr]_[A-Za-z0-9]{36}"
            r"|glpat-[A-Za-z0-9_-]{20}"
            r"|xox[baprs]-[A-Za-z0-9-]{10,}"
            r"|AIza[0-9A-Za-z_-]{35})\b"
        ),
        category=Category.SECRET,
        severity=Severity.CRITICAL,
        confidence=0.93,
        description="Provider API key or personal access token.",
    ),
    Recognizer(
        entity="JWT",
        pattern=_c(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
        category=Category.SECRET,
        severity=Severity.HIGH,
        confidence=0.90,
        description="JSON Web Token.",
        validator=_jwt_valid,
    ),
    # ---- Structured PII ----------------------------------------------------
    Recognizer(
        entity="CREDIT_CARD",
        pattern=_c(r"\b\d(?:[ -]?\d){12,18}\b"),
        category=Category.PII,
        severity=Severity.HIGH,
        confidence=0.95,
        description="Payment card number (Luhn- and IIN-validated).",
        validator=_card_valid,
    ),
    Recognizer(
        entity="IBAN",
        pattern=_c(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}[ ]?[A-Z0-9]{1,4}\b"),
        category=Category.PII,
        severity=Severity.HIGH,
        confidence=0.93,
        description="IBAN (mod-97 validated).",
        validator=_iban_valid,
    ),
    Recognizer(
        entity="SSN",
        pattern=_c(r"\b\d{3}[- ]\d{2}[- ]\d{4}\b|\b(?!\d{9}\b)\d{3}[- ]?\d{2}[- ]?\d{4}\b"),
        category=Category.PII,
        severity=Severity.HIGH,
        confidence=0.85,
        description="US Social Security Number (format-validated).",
        validator=_ssn_valid,
    ),
    Recognizer(
        entity="EMAIL",
        pattern=_c(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}\b"),
        category=Category.PII,
        severity=Severity.MEDIUM,
        confidence=0.92,
        description="Email address.",
    ),
    Recognizer(
        entity="PHONE",
        pattern=_c(
            r"(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{2,4}[\s.-])\d{3,4}[\s.-]?\d{3,4}\b"
        ),
        category=Category.PII,
        severity=Severity.MEDIUM,
        confidence=0.70,
        description="Telephone number.",
        validator=_phone_valid,
    ),
    Recognizer(
        entity="IP_ADDRESS",
        pattern=_c(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        category=Category.PII,
        severity=Severity.LOW,
        confidence=0.80,
        description="IPv4 address.",
        validator=_ipv4_valid,
    ),
)


def _resolve_overlaps(
    spans: list[tuple[int, int, Recognizer, str]],
) -> list[tuple[int, int, Recognizer, str]]:
    """Drop overlapping matches, preferring longer then higher-confidence ones.

    Overlaps are common and must be resolved or redaction corrupts the text: a
    JWT's payload segment also matches the API-key pattern, and replacing both
    would splice a placeholder into the middle of another placeholder.
    """
    ordered = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0]), -s[2].confidence))
    kept: list[tuple[int, int, Recognizer, str]] = []
    last_end = -1
    for span in ordered:
        if span[0] >= last_end:
            kept.append(span)
            last_end = span[1]
    return kept


class PIIDetector:
    """Finds and optionally redacts PII and secrets."""

    name = "pii"
    tier = Tier.PII

    def __init__(self, recognizers: Sequence[Recognizer] = RECOGNIZERS) -> None:
        self._recognizers = tuple(recognizers)

    def _active(self, policy: Policy) -> Iterable[Recognizer]:
        allowed = policy.pii.entities
        for r in self._recognizers:
            if r.entity in allowed:
                yield r

    def _scan(self, text: str, policy: Policy) -> list[tuple[int, int, Recognizer, str]]:
        """Return validated, non-overlapping matches with original-text spans."""
        norm = normalize(text)
        hits: list[tuple[int, int, Recognizer, str]] = []

        for rec in self._active(policy):
            for m in rec.pattern.finditer(norm.text):
                matched = m.group(0)
                if policy.pii.validate_checksums and not rec.accepts(matched):
                    continue
                start, end = norm.to_original_span(m.start(), m.end())
                hits.append((start, end, rec, text[start:end]))

        return _resolve_overlaps(hits)

    async def check(self, text: str, ctx: DetectionContext) -> Verdict:
        """Detect PII, redacting into ``ctx.vault`` when policy says to.

        Redaction rebuilds the string from segments rather than editing in place,
        which keeps every span valid throughout -- patching a string front-to-back
        invalidates all subsequent offsets and is a classic source of
        off-by-a-few corruption.
        """
        policy: Policy = ctx.policy
        if not policy.pii.enabled:
            return Verdict.allow(tier=Tier.PII)

        with Timer() as t:
            hits = self._scan(text, policy)
            if not hits:
                return Verdict(
                    action=Action.ALLOW,
                    tier=Tier.PII,
                    latency_ms=t.ms,
                    tiers_run=(Tier.PII,),
                )

            findings: list[Finding] = []
            action = Action.ALLOW
            redact = policy.pii.action is Action.REDACT
            vault: Vault | None = ctx.vault if redact else None

            pieces: list[str] = []
            cursor = 0

            for start, end, rec, value in hits:
                findings.append(
                    Finding(
                        rule_id=f"pii.{rec.entity.lower()}",
                        category=rec.category,
                        severity=rec.severity,
                        message=rec.description,
                        confidence=rec.confidence,
                        span=(start, end),
                        tier=Tier.PII,
                    )
                )
                action = max(action, policy.action_for(rec.category))

                if vault is not None:
                    pieces.append(text[cursor:start])
                    pieces.append(vault.placeholder_for(rec.entity, value))
                    cursor = end

            new_text: str | None = None
            if vault is not None:
                pieces.append(text[cursor:])
                new_text = "".join(pieces)

        return Verdict(
            action=action,
            score=max(f.confidence for f in findings),
            findings=tuple(findings),
            tier=Tier.PII,
            latency_ms=t.ms,
            tiers_run=(Tier.PII,),
            text=new_text,
            metadata={"pii_entities": {f.rule_id.removeprefix("pii."): 1 for f in findings}},
        )
