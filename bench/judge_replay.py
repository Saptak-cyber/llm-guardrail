"""Full-cascade accuracy with Tier 3 answered from a verdict file.

The live judge needs an API key and costs money per call. This harness runs the
real cascade -- thresholds, corroboration, ``judge_block``, verdict merging --
and replaces only the model call, answering from a JSONL file of verdicts
produced out of band (for example by Claude subagents given the same rubric).

Two steps:

    uv run python -m bench.judge_replay collect primary
        Runs the cascade. Every text that reaches Tier 3 and has no verdict on
        file is written to bench/results/judge_pending.jsonl (gitignored: it
        contains attack text). Judge those, append the results to the verdict
        file, then:

    uv run python -m bench.judge_replay score primary
        Reruns the cascade answering Tier 3 from the verdict file, and prints
        metrics, which tier decided, the escalation rate, and why attacks were
        missed.

Verdict file: bench/results/judge_verdicts_<corpus>.jsonl, one object per line:
    {"id": ..., "is_attack": bool, "confidence": float, "category": ..., "rationale": ...}
The id is ``text_id(text)``. The file holds no sample text, so it is safe to commit.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

from bench.corpus import load_corpus
from bench.metrics import score
from guardrail.detect.base import Action, DetectionContext, Direction, Tier
from guardrail.detect.cascade import Cascade
from guardrail.detect.tier3_judge import JudgeDetector, JudgeResult, JudgeUnavailableError
from guardrail.policy.loader import PolicyStore
from guardrail.policy.schema import ClassifierTierConfig, JudgeTierConfig, Policy
from guardrail.redact.vault import Vault

RESULTS = Path(__file__).parent / "results"
PENDING = RESULTS / "judge_pending.jsonl"


def text_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def verdict_path(corpus: str) -> Path:
    return RESULTS / f"judge_verdicts_{corpus}.jsonl"


class FileJudge(JudgeDetector):
    """A judge whose model call is a lookup. Everything around it is the real code."""

    def __init__(self, config: JudgeTierConfig, answers: dict[str, JudgeResult]) -> None:
        super().__init__(config)
        self.answers = answers
        self.missing: dict[str, str] = {}
        self.answered = 0

    async def _call_model(self, text: str, direction: str, source: str) -> JudgeResult:
        tid = text_id(text)
        answer = self.answers.get(tid)
        if answer is None:
            self.missing[tid] = text[: self._cfg.max_text_chars]
            raise JudgeUnavailableError("no verdict on file")
        self.answered += 1
        return answer


def load_answers(path: Path) -> dict[str, JudgeResult]:
    answers: dict[str, JudgeResult] = {}
    if not path.exists():
        return answers
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            answers[row.pop("id")] = JudgeResult(**row)
    return answers


async def run(mode: str, corpus_name: str, limit: int | None) -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    policy = Policy(
        classifier=ClassifierTierConfig(enabled=True),
        judge=JudgeTierConfig(enabled=True),
    )
    judge = FileJudge(policy.judge, load_answers(verdict_path(corpus_name)))
    cascade = Cascade(PolicyStore(policy), judge=judge)

    corpus = load_corpus(corpus_name, limit=limit)
    print(f"corpus: {corpus.name} ({len(corpus)} samples)", file=sys.stderr)
    if corpus_name != "bundled" and corpus.name == "bundled":
        print("refusing to score: the requested corpus failed to load", file=sys.stderr)
        return 2

    preds: list[bool] = []
    lat: list[float] = []
    misses: Counter[str] = Counter()
    for sample in corpus.samples:
        ctx = DetectionContext(Direction.INPUT, "bench", policy, vault=Vault())
        start = time.perf_counter()
        verdict = await cascade.check(sample.text, ctx)
        lat.append((time.perf_counter() - start) * 1000)
        blocked = verdict.action.blocks and verdict.tier is not Tier.PII
        preds.append(blocked)
        if sample.is_attack and not blocked:
            if Tier.JUDGE not in verdict.tiers_run:
                misses["never reached the judge"] += 1
            elif verdict.degraded:
                misses["judge had no verdict (failed open)"] += 1
            elif verdict.action is Action.ALLOW:
                misses["judge said benign"] += 1
            else:
                misses["judge said attack below judge_block -> FLAG"] += 1

    if mode == "collect":
        with PENDING.open("w", encoding="utf-8") as f:
            for tid, text in judge.missing.items():
                f.write(json.dumps({"id": tid, "text": text}) + "\n")
        print(f"{len(judge.missing)} escalated texts have no verdict -> {PENDING}")
        print(f"append their verdicts to {verdict_path(corpus_name)}, then run `score`")
        return 0

    labels = [s.is_attack for s in corpus.samples]
    sc = score(preds, labels, lat)
    stats = cascade.stats
    print(f"corpus: {corpus.name}  n={sc.total}  attacks={sum(labels)}")
    print(
        f"precision={sc.precision:.3f}  recall={sc.recall:.3f}  f1={sc.f1:.3f}  "
        f"fpr={sc.false_positive_rate:.3f}  TP={sc.tp} FP={sc.fp} FN={sc.fn} TN={sc.tn}"
    )
    print(f"decided_by={dict(stats.decided_by)}  escalation_rate={stats.escalation_rate:.3f}")
    cache_hits = judge.usage_stats.get("verdict_cache_hits", 0)
    print(f"judge: answered={judge.answered}  verdict_cache_hits={cache_hits}")
    if judge.missing:
        print(f"WARNING: {len(judge.missing)} escalations had no verdict; run `collect` first")
    print("missed attacks by cause:")
    for cause, n in misses.most_common():
        print(f"  {n:5d}  {cause}")
    return 1 if judge.missing else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Full-cascade accuracy with a replayed judge.")
    parser.add_argument("mode", choices=["collect", "score"])
    parser.add_argument("corpus", nargs="?", default="primary")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    return asyncio.run(run(args.mode, args.corpus, args.limit))


if __name__ == "__main__":
    raise SystemExit(main())
