"""Request-scoped store mapping placeholders back to their original values.

This is what makes redaction reversible, and reversibility is what makes it
usable: the provider sees ``<EMAIL_1>``, the user still sees their own address in
the reply. Redaction without re-hydration technically protects the data and
breaks the product.

Two invariants:

**Placeholders are value-stable.** The same value always gets the same
placeholder within a request. If "Jane" became ``<PERSON_1>`` in one sentence and
``<PERSON_2>`` in the next, the model would lose coreference and the response
would degrade in ways that look like the model being stupid rather than the
middleware being wrong.

**Values never escape.** ``__repr__`` and ``__str__`` are overridden to show only
counts. A vault that lands in an exception traceback or a debug log has moved the
leak, not stopped it -- and tracebacks are exactly where secrets go to die
in public.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

__all__ = ["Vault", "placeholder_pattern"]

# Case-insensitive on purpose: we always *emit* uppercase, but models routinely
# lowercase or title-case a placeholder while paraphrasing. Matching only the
# exact form would leave "<email_1>" in the user's response, which reads as a bug
# in the product rather than a model quirk.
_PLACEHOLDER = re.compile(r"<([A-Za-z][A-Za-z0-9_]{0,40}?)_(\d{1,6})>")


def placeholder_pattern() -> re.Pattern[str]:
    """Regex matching any placeholder this module emits."""
    return _PLACEHOLDER


@dataclass
class Vault:
    """Bidirectional placeholder map for a single request."""

    _to_value: dict[str, str] = field(default_factory=dict, repr=False)
    _to_placeholder: dict[tuple[str, str], str] = field(default_factory=dict, repr=False)
    _counters: Counter[str] = field(default_factory=Counter, repr=False)

    rehydrated_count: int = 0
    """Placeholders substituted back on the response path. Exported as a metric:
    if this is persistently 0 while redactions are non-zero, the model is
    dropping placeholders and re-hydration is silently doing nothing."""

    def placeholder_for(self, entity: str, value: str) -> str:
        """Return the stable placeholder for ``value``, minting one if needed."""
        key = (entity, value)
        existing = self._to_placeholder.get(key)
        if existing is not None:
            return existing

        self._counters[entity] += 1
        placeholder = f"<{entity}_{self._counters[entity]}>"
        self._to_placeholder[key] = placeholder
        self._to_value[placeholder] = value
        return placeholder

    def value_for(self, placeholder: str) -> str | None:
        return self._to_value.get(placeholder)

    def rehydrate(self, text: str) -> str:
        """Replace placeholders in ``text`` with their original values.

        Unknown placeholders are left untouched rather than blanked: a model that
        invents ``<EMAIL_7>`` should not have that turned into an empty string,
        which would silently corrupt the response. Leaving it visible makes the
        anomaly debuggable.
        """
        if not self._to_value:
            return text

        substituted = 0

        def _sub(m: re.Match[str]) -> str:
            nonlocal substituted
            token = m.group(0)
            value = self._to_value.get(token)
            if value is None:
                # Tolerate case drift: models sometimes lowercase placeholders.
                for known, known_value in self._to_value.items():
                    if known.lower() == token.lower():
                        substituted += 1
                        return known_value
                return token
            substituted += 1
            return value

        result = _PLACEHOLDER.sub(_sub, text)
        self.rehydrated_count += substituted
        return result

    def leaked_placeholders(self, text: str) -> list[str]:
        """Placeholders still present after re-hydration.

        A non-empty result means a placeholder reached the user. Useful as a test
        assertion and as a health signal.
        """
        return [m.group(0) for m in _PLACEHOLDER.finditer(text)]

    @property
    def entity_counts(self) -> dict[str, int]:
        """Per-entity redaction counts. Safe to log -- counts only, no values."""
        return dict(self._counters)

    def __len__(self) -> int:
        return len(self._to_value)

    def __bool__(self) -> bool:
        return bool(self._to_value)

    # -- leak prevention ----------------------------------------------------

    def __repr__(self) -> str:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(self._counters.items()))
        return f"Vault({summary or 'empty'}, rehydrated={self.rehydrated_count})"

    __str__ = __repr__
