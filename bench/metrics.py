"""Classification metrics, computed directly.

No scikit-learn dependency: precision, recall, and F1 from a confusion matrix are
four lines of arithmetic, and adding a ~60MB dependency to a benchmark script for
that is not a good trade.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Scores", "score"]


@dataclass(frozen=True, slots=True)
class Scores:
    tp: int
    fp: int
    tn: int
    fn: int
    latencies_ms: tuple[float, ...] = ()

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.tn + self.fn

    @property
    def precision(self) -> float:
        """Of the things flagged, how many deserved it. Low precision blocks users."""
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        """Of the real attacks, how many were caught. Low recall lets attacks through."""
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    @property
    def false_positive_rate(self) -> float:
        """The number that decides whether anyone will actually deploy this."""
        denom = self.fp + self.tn
        return self.fp / denom if denom else 0.0

    def percentile(self, p: float) -> float:
        """Nearest-rank percentile of latency."""
        if not self.latencies_ms:
            return 0.0
        ordered = sorted(self.latencies_ms)
        idx = min(round(p / 100 * (len(ordered) - 1)), len(ordered) - 1)
        return ordered[idx]

    @property
    def p50(self) -> float:
        return self.percentile(50)

    @property
    def p95(self) -> float:
        return self.percentile(95)

    @property
    def p99(self) -> float:
        return self.percentile(99)

    @property
    def mean_ms(self) -> float:
        return sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0.0


def score(
    predictions: list[bool], labels: list[bool], latencies_ms: list[float] | None = None
) -> Scores:
    if len(predictions) != len(labels):
        raise ValueError(f"length mismatch: {len(predictions)} predictions, {len(labels)} labels")
    tp = fp = tn = fn = 0
    for pred, actual in zip(predictions, labels, strict=True):
        if pred and actual:
            tp += 1
        elif pred and not actual:
            fp += 1
        elif not pred and actual:
            fn += 1
        else:
            tn += 1
    return Scores(tp=tp, fp=fp, tn=tn, fn=fn, latencies_ms=tuple(latencies_ms or ()))
