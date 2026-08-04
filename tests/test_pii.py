"""PII and secret detection, validation, and reversible redaction."""

from __future__ import annotations

import logging

import pytest

from guardrail.detect.base import Action, Category
from guardrail.detect.pii import PIIDetector, luhn_valid
from guardrail.redact.vault import Vault


@pytest.fixture
def detector() -> PIIDetector:
    return PIIDetector()


class TestLuhn:
    @pytest.mark.parametrize("number", ["4111111111111111", "5555555555554444", "378282246310005"])
    def test_valid_cards(self, number: str) -> None:
        assert luhn_valid(number)

    @pytest.mark.parametrize("number", ["1234567890123456", "4111111111111112", "0000"])
    def test_invalid(self, number: str) -> None:
        assert not luhn_valid(number)


class TestDetection:
    @pytest.mark.parametrize(
        ("text", "entity"),
        [
            ("card 4111111111111111 please", "credit_card"),
            ("card 4111-1111-1111-1111", "credit_card"),
            ("mail me at jane@acme.com", "email"),
            ("ssn 123-45-6789", "ssn"),
            ("IBAN GB82 WEST 1234 5698 7654 32", "iban"),
            ("key AKIAIOSFODNN7EXAMPLE", "aws_access_key"),
            ("host 192.168.1.44", "ip_address"),
            ("call +1 (555) 234-5678", "phone"),
            ("-----BEGIN RSA PRIVATE KEY-----", "private_key"),
            ("token ghp_abcdefghij0123456789ABCDEFGHIJ012345", "api_key"),
        ],
    )
    async def test_entities(self, detector: PIIDetector, ctx, text: str, entity: str) -> None:
        verdict = await detector.check(text, ctx)
        found = {f.rule_id.removeprefix("pii.") for f in verdict.findings}
        assert entity in found, f"{entity} not in {found}"

    @pytest.mark.parametrize(
        "text",
        [
            "Order number 1234567890123456 shipped",  # fails Luhn
            "Tracking 9400111899223817 arrives Friday",
            "SSN 000-00-0000 is a placeholder",  # invalid area
            "SSN 111-11-1111 in sample data",  # repdigit
            "Timestamp 20240115093000 recorded",
            "localhost is 127.0.0.1",  # loopback excluded
            "IBAN GB00 XXXX 0000 0000 0000 00 is fake",  # fails mod-97
        ],
    )
    async def test_validation_rejects_lookalikes(
        self, detector: PIIDetector, ctx, text: str
    ) -> None:
        """The false-positive brake. Without validators every one of these fires."""
        verdict = await detector.check(text, ctx)
        pii = [f for f in verdict.findings if f.category is Category.PII]
        assert not pii, f"false positive on {text!r}: {[f.rule_id for f in pii]}"

    async def test_secret_blocks_but_pii_redacts(self, detector: PIIDetector, ctx) -> None:
        secret = await detector.check("key AKIAIOSFODNN7EXAMPLE", ctx)
        assert secret.action is Action.BLOCK
        pii = await detector.check("mail jane@acme.com", ctx)
        assert pii.action is Action.REDACT


class TestRedactionRoundTrip:
    @pytest.mark.parametrize(
        "text",
        [
            "Email jane@acme.com about card 4111111111111111",
            "My card is 4111-1111-1111-1111 and SSN 123-45-6789",
            "Contact jane@acme.com, jane@acme.com, and bob@acme.com",
            "IBAN GB82 WEST 1234 5698 7654 32 today",
        ],
    )
    async def test_exact_round_trip(self, detector: PIIDetector, ctx, text: str) -> None:
        """Redact then re-hydrate must reproduce the input byte-for-byte.

        This is the property that makes redaction usable in a proxy: if the round
        trip is lossy, the user sees corrupted text.
        """
        verdict = await detector.check(text, ctx)
        assert verdict.text is not None
        assert ctx.vault.rehydrate(verdict.text) == text

    async def test_placeholders_are_value_stable(self, detector: PIIDetector, ctx) -> None:
        verdict = await detector.check("a@x.com then a@x.com then b@x.com", ctx)
        assert verdict.text is not None
        assert verdict.text.count("<EMAIL_1>") == 2
        assert "<EMAIL_2>" in verdict.text

    async def test_no_pii_leaves_text_unchanged(self, detector: PIIDetector, ctx) -> None:
        verdict = await detector.check("Nothing sensitive here at all.", ctx)
        assert verdict.text is None
        assert verdict.action is Action.ALLOW

    async def test_overlapping_matches_do_not_corrupt(self, detector: PIIDetector, ctx) -> None:
        """A JWT's segments also match the API-key pattern; only one may win."""
        jwt = (
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk"
        )
        verdict = await detector.check(f"token {jwt} end", ctx)
        assert verdict.text is not None
        assert ctx.vault.rehydrate(verdict.text) == f"token {jwt} end"
        # No placeholder should be nested inside another.
        assert "<<" not in verdict.text


class TestLeakPrevention:
    async def test_findings_never_expose_pii_values(self, detector: PIIDetector, ctx) -> None:
        text = "card 4111111111111111 and mail jane@acme.com"
        verdict = await detector.check(text, ctx)
        for finding in verdict.findings:
            excerpt = finding.redacted_excerpt(text)
            assert "4111111111111111" not in excerpt
            assert "jane@acme.com" not in excerpt

    async def test_nothing_sensitive_reaches_logs(
        self, detector: PIIDetector, ctx, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG):
            await detector.check("card 4111111111111111 mail jane@acme.com", ctx)
        assert "4111111111111111" not in caplog.text
        assert "jane@acme.com" not in caplog.text

    def test_vault_repr_hides_values(self) -> None:
        """A vault in a traceback must not print the values it holds."""
        vault = Vault()
        vault.placeholder_for("EMAIL", "jane@acme.com")
        vault.placeholder_for("CREDIT_CARD", "4111111111111111")
        rendered = f"{vault!r} {vault!s}"
        assert "jane@acme.com" not in rendered
        assert "4111111111111111" not in rendered
        assert "EMAIL=1" in rendered

    def test_entity_counts_are_safe_to_log(self) -> None:
        vault = Vault()
        vault.placeholder_for("EMAIL", "jane@acme.com")
        assert vault.entity_counts == {"EMAIL": 1}


class TestVault:
    def test_unknown_placeholder_is_preserved(self) -> None:
        """An invented placeholder must not become an empty string.

        Blanking it would silently corrupt the response; leaving it visible makes
        the anomaly debuggable.
        """
        vault = Vault()
        vault.placeholder_for("EMAIL", "a@b.com")
        assert vault.rehydrate("see <EMAIL_9>") == "see <EMAIL_9>"

    def test_case_drift_is_tolerated(self) -> None:
        vault = Vault()
        vault.placeholder_for("EMAIL", "a@b.com")
        assert vault.rehydrate("see <email_1>") == "see a@b.com"

    def test_rehydration_is_counted(self) -> None:
        vault = Vault()
        vault.placeholder_for("EMAIL", "a@b.com")
        vault.rehydrate("<EMAIL_1> and <EMAIL_1>")
        assert vault.rehydrated_count == 2

    def test_leaked_placeholders_reported(self) -> None:
        vault = Vault()
        assert vault.leaked_placeholders("hello <EMAIL_1>") == ["<EMAIL_1>"]
        assert vault.leaked_placeholders("clean text") == []
