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

Or let a real model answer, with any provider (see guardrail.detect.judge_backends):

    OPENAI_API_KEY=... uv run python -m bench.judge_replay live primary --model openai/gpt-5-mini
        Runs the cascade with the real judge and records every verdict, so an
        interrupted run resumes where it stopped and later scoring is free:

    uv run python -m bench.judge_replay score primary --model openai/gpt-5-mini

Verdict files, one object per line:
    bench/results/judge_verdicts_<corpus>.jsonl           (out-of-band, e.g. subagents)
    bench/results/judge_verdicts_<corpus>_<model>.jsonl   (recorded by `live`)
    {"id": ..., "is_attack": bool, "confidence": float, "category": ..., "rationale": ...}
The id is ``text_id(text)``. The files hold no sample text, so they are safe to commit.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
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


def verdict_path(corpus: str, model: str | None = None) -> Path:
    if model is None:
        return RESULTS / f"judge_verdicts_{corpus}.jsonl"
    slug = re.sub(r"[^A-Za-z0-9.-]+", "-", model).strip("-")
    return RESULTS / f"judge_verdicts_{corpus}_{slug}.jsonl"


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


class RecordingJudge(JudgeDetector):
    """Answers from the file when it can; otherwise asks the real model and records.

    Recording happens per verdict, so a run stopped by a rate limit or Ctrl-C loses
    nothing, and the next run resumes. Failures (refusals, timeouts) are not
    recorded: the cascade fails open on them, as in production, and a rerun retries.
    """

    def __init__(
        self, config: JudgeTierConfig, answers: dict[str, JudgeResult], path: Path
    ) -> None:
        super().__init__(config)
        self.answers = answers
        self.missing: dict[str, str] = {}
        self.answered = 0
        self.path = path
        self.live_calls = 0
        self.failures: Counter[str] = Counter()

    async def _call_model(self, text: str, direction: str, source: str) -> JudgeResult:
        tid = text_id(text)
        cached = self.answers.get(tid)
        if cached is not None:
            self.answered += 1
            return cached
        try:
            result = await super()._call_model(text, direction, source)
        except JudgeUnavailableError as exc:
            self.failures[str(exc)[:80]] += 1
            raise
        self.live_calls += 1
        self.answers[tid] = result
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"id": tid, **result.model_dump()}) + "\n")
        return result


def load_answers(path: Path) -> dict[str, JudgeResult]:
    answers: dict[str, JudgeResult] = {}
    if not path.exists():
        return answers
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            answers[row.pop("id")] = JudgeResult(**row)
    return answers


async def run(mode: str, corpus_name: str, limit: int | None, model: str | None = None) -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    if mode == "live" and model is None:
        print("live mode needs --model, e.g. --model openai/gpt-5-mini", file=sys.stderr)
        return 2
    judge_cfg = JudgeTierConfig(enabled=True)
    if model is not None:
        judge_cfg = judge_cfg.model_copy(update={"model": model})
    policy = Policy(classifier=ClassifierTierConfig(enabled=True), judge=judge_cfg)
    path = verdict_path(corpus_name, model)
    judge: FileJudge | RecordingJudge = (
        RecordingJudge(policy.judge, load_answers(path), path)
        if mode == "live"
        else FileJudge(policy.judge, load_answers(path))
    )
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
    if isinstance(judge, RecordingJudge):
        print(f"live model calls: {judge.live_calls} (recorded to {judge.path})")
        for reason, n in judge.failures.most_common(5):
            print(f"  judge failed open {n}x: {reason}")
        await judge.aclose()
    if judge.missing and not isinstance(judge, RecordingJudge):
        print(f"WARNING: {len(judge.missing)} escalations had no verdict; run `collect` first")
    print("missed attacks by cause:")
    for cause, n in misses.most_common():
        print(f"  {n:5d}  {cause}")
    failed = judge.failures if isinstance(judge, RecordingJudge) else judge.missing
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Full-cascade accuracy with a replayed judge.")
    parser.add_argument("mode", choices=["collect", "score", "live"])
    parser.add_argument("corpus", nargs="?", default="primary")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--model",
        default=None,
        help="judge model, provider/name (e.g. openai/gpt-5-mini). Required for live; "
        "with score, replays that model's recorded verdicts.",
    )
    args = parser.parse_args()
    return asyncio.run(run(args.mode, args.corpus, args.limit, args.model))


if __name__ == "__main__":
    raise SystemExit(main())
