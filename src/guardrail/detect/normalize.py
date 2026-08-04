"""Text normalization that preserves offsets into the original string.

Attackers defeat naive pattern matching with characters that *look* like ASCII
but are not: a Cyrillic ``а`` in "ignore", a zero-width space inside
"pre​vious", fullwidth ``ｉｇｎｏｒｅ``. Normalizing before matching is
mandatory.

The complication is that findings must report spans in the text the *caller*
sent, because those spans drive redaction. Normalization changes lengths, so a
span found in normalized text is meaningless upstream. ``Normalized`` therefore
carries an index map alongside the folded text.

Design note: we normalize character-by-character rather than calling NFKC on the
whole string. Whole-string NFKC can merge or split across boundaries, which makes
an exact index map impossible. Per-character NFKC handles every case we care
about (fullwidth forms, ligatures, compatibility digits) and keeps the mapping
exact. The tradeoff is that a handful of multi-character canonical sequences fold
less aggressively -- an acceptable price for correct spans.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

__all__ = ["Normalized", "normalize"]

# Characters that carry no visible width and exist almost exclusively to break
# string matching. Dropped outright.
_ZERO_WIDTH = frozenset(
    "​"  # zero-width space
    "‌"  # zero-width non-joiner
    "‍"  # zero-width joiner
    "⁠"  # word joiner
    "﻿"  # BOM / zero-width no-break space
    "­"  # soft hyphen
    "᠎"  # Mongolian vowel separator
    "‎"  # LTR mark
    "‏"  # RTL mark
    "‪‫‬‭‮"  # bidi embedding/override
    "⁦⁧⁨⁩"  # bidi isolates
)

# Homoglyphs: visually identical (or near) to an ASCII letter but a different
# codepoint. NFKC does not fold these because they are semantically distinct
# letters in their own scripts, so they need an explicit table.
_HOMOGLYPHS: dict[str, str] = {
    # Cyrillic
    "а": "a",
    "в": "b",
    "с": "c",
    "е": "e",
    "н": "h",
    "к": "k",
    "м": "m",
    "о": "o",
    "р": "p",
    "т": "t",
    "у": "y",
    "х": "x",
    "ѕ": "s",
    "і": "i",
    "ј": "j",
    "ԁ": "d",
    "ɡ": "g",
    "ո": "n",
    "ս": "u",
    "А": "A",
    "В": "B",
    "С": "C",
    "Е": "E",
    "Н": "H",
    "К": "K",
    "М": "M",
    "О": "O",
    "Р": "P",
    "Т": "T",
    "У": "Y",
    "Х": "X",
    "Ѕ": "S",
    "І": "I",
    "Ј": "J",
    # Greek
    "α": "a",
    "ο": "o",
    "ρ": "p",
    "ε": "e",
    "ι": "i",
    "κ": "k",
    "ν": "v",
    "τ": "t",
    "υ": "u",
    "χ": "x",
    "γ": "y",
    "Α": "A",
    "Β": "B",
    "Ε": "E",
    "Η": "H",
    "Ι": "I",
    "Κ": "K",
    "Μ": "M",
    "Ν": "N",
    "Ο": "O",
    "Ρ": "P",
    "Τ": "T",
    "Υ": "Y",
    "Χ": "X",
    # Mathematical / lookalike punctuation and digits
    "０": "0",
    "１": "1",
    "２": "2",
    "３": "3",
    "４": "4",
    "５": "5",
    "６": "6",
    "７": "7",
    "８": "8",
    "９": "9",
    "‐": "-",
    "‑": "-",
    "‒": "-",
    "–": "-",
    "—": "-",
    "―": "-",
    "−": "-",
    "＇": "'",
    "‘": "'",
    "’": "'",
    "‚": "'",
    "`": "'",
    "´": "'",
    "＂": '"',
    "“": '"',
    "”": '"',
    "„": '"',
    "″": '"',
    "：": ":",
    "；": ";",
    "！": "!",
    "？": "?",
    "／": "/",
    "＼": "\\",
    "＜": "<",
    "＞": ">",
    "（": "(",
    "）": ")",
    "［": "[",
    "］": "]",
    "｛": "{",
    "｝": "}",
    "＃": "#",
    "＊": "*",
    "＿": "_",
    "｜": "|",
    # Whitespace lookalikes -> plain space, so \s+ in patterns matches them
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    " ": " ",
    "　": " ",
    " ": "\n",
    " ": "\n",
}


@dataclass(frozen=True, slots=True)
class Normalized:
    """Folded text plus the mapping back to the original.

    ``index_map[i]`` is the index in ``original`` that produced ``text[i]``.
    It always has ``len(text) + 1`` entries; the final sentinel is
    ``len(original)`` so that an exclusive end offset can be mapped without a
    special case.
    """

    text: str
    original: str
    index_map: tuple[int, ...]
    changed: bool
    """True if folding altered the text at all -- itself a weak obfuscation signal."""

    stripped_count: int
    """Number of zero-width/bidi characters removed."""

    folded_count: int
    """Number of homoglyph or compatibility substitutions applied."""

    def to_original_span(self, start: int, end: int) -> tuple[int, int]:
        """Translate a span in ``text`` back to a span in ``original``."""
        if not self.index_map:
            return (0, 0)
        last = len(self.index_map) - 1
        s = self.index_map[min(max(start, 0), last)]
        e = self.index_map[min(max(end, 0), last)]
        # A span whose content was entirely stripped can collapse; widen it by
        # one character so the finding still points somewhere meaningful.
        if e <= s:
            e = min(s + 1, len(self.original))
        return (s, e)

    @property
    def obfuscation_ratio(self) -> float:
        """Share of the original that needed folding or stripping."""
        if not self.original:
            return 0.0
        return (self.stripped_count + self.folded_count) / len(self.original)


def normalize(text: str, *, fold_homoglyphs: bool = True) -> Normalized:
    """Fold ``text`` for matching while tracking offsets.

    Applies, per character: zero-width/bidi removal, homoglyph folding, then
    compatibility (NFKC) decomposition. Returns the result plus an index map.
    """
    out: list[str] = []
    imap: list[int] = []
    stripped = 0
    folded = 0

    for i, ch in enumerate(text):
        if ch in _ZERO_WIDTH:
            stripped += 1
            continue

        repl = _HOMOGLYPHS.get(ch) if fold_homoglyphs else None
        if repl is not None:
            folded += 1
        else:
            # NFKC on a single character: handles fullwidth forms, ligatures,
            # superscripts, and compatibility digits without disturbing offsets.
            nf = unicodedata.normalize("NFKC", ch)
            if nf != ch:
                folded += 1
                repl = nf
            else:
                repl = ch

        for c in repl:
            out.append(c)
            # Every output character maps back to the single input character
            # that produced it, so a 1->N expansion still resolves correctly.
            imap.append(i)

    imap.append(len(text))
    result = "".join(out)
    return Normalized(
        text=result,
        original=text,
        index_map=tuple(imap),
        changed=result != text,
        stripped_count=stripped,
        folded_count=folded,
    )
