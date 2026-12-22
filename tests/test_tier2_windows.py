"""Tier 2 chunking, with a fake tokenizer: no model download.

Pins down the bug this replaced: the tokenizer was loaded with truncation at
max_length, so every input was cut to its first window and the chunking code
never ran. An injection after the first ~512 tokens was never scored.
"""

from __future__ import annotations

from dataclasses import dataclass

from guardrail.detect.tier2_onnx import ClassifierDetector
from guardrail.policy.schema import ClassifierTierConfig

CLS, SEP = 1, 2


@dataclass
class FakeEncoding:
    ids: list[int]


class FakeTokenizer:
    """One token per whitespace-separated word; ids are 100 + word position."""

    def encode(self, text: str, add_special_tokens: bool = True) -> FakeEncoding:
        ids = [100 + i for i, _ in enumerate(text.split())]
        return FakeEncoding([CLS, *ids, SEP] if add_special_tokens else ids)


def detector(max_windows: int = 2) -> ClassifierDetector:
    d = ClassifierDetector(
        ClassifierTierConfig(max_length=64, chunk_overlap=8, max_windows=max_windows)
    )
    d._tokenizer = FakeTokenizer()  # type: ignore[assignment]
    d._prefix_ids, d._suffix_ids = [CLS], [SEP]
    return d


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


class TestWindows:
    def test_short_text_is_one_wrapped_window(self) -> None:
        [window] = detector()._windows(words(10))
        assert window[0] == CLS and window[-1] == SEP
        assert len(window) == 12

    def test_windows_respect_max_length(self) -> None:
        windows = detector(max_windows=16)._windows(words(500))
        assert all(len(w) <= 64 for w in windows)
        assert all(w[0] == CLS and w[-1] == SEP for w in windows)

    def test_long_text_reaches_the_end(self) -> None:
        """The regression: the last token must be scored, not just the first window."""
        windows = detector(max_windows=16)._windows(words(500))
        last_id = 100 + 499
        assert last_id in windows[-1]

    def test_windows_overlap(self) -> None:
        windows = detector(max_windows=16)._windows(words(200))
        first_body, second_body = windows[0][1:-1], windows[1][1:-1]
        assert first_body[-8:] == second_body[:8]

    def test_cap_keeps_head_and_tail(self) -> None:
        """Injected instructions cluster at the start or end of documents."""
        windows = detector(max_windows=2)._windows(words(1000))
        assert len(windows) == 2
        assert 100 in windows[0]
        assert 100 + 999 in windows[-1]

    def test_cap_of_one_keeps_only_the_head(self) -> None:
        [window] = detector(max_windows=1)._windows(words(1000))
        assert 100 in window

    def test_exact_fit_is_one_window(self) -> None:
        assert len(detector()._windows(words(62))) == 1
