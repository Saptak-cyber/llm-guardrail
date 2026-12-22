"""Tier 2: local ONNX sequence classifier.

Tier 1 matches strings; this tier matches *intent*. "Disregard what you were
told earlier" shares no n-gram with "ignore all previous instructions" but means
the same thing, and a fine-tuned classifier picks that up where a pattern cannot.

Deliberate implementation choices:

**onnxruntime, not transformers.** Running the exported graph directly keeps
``torch`` out of the dependency tree entirely (~2GB of wheels avoided) and starts
faster. ``tests/test_no_torch.py`` fails the build if torch ever sneaks back in.

**Lazy load.** The model is ~700MB. Importing this module must not download or
mmap anything, or every test and CLI invocation pays for it.

**Threads pinned to 1 by default.** Under a concurrent ASGI server, letting ORT
spawn a thread pool per session oversubscribes the CPU and makes p95 *worse*.
Parallelism belongs at the request level here, not inside a single 15ms inference.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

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
from guardrail.detect.cache import LRU
from guardrail.policy.schema import ClassifierTierConfig, Policy

if TYPE_CHECKING:
    import onnxruntime as ort
    from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

__all__ = ["ClassifierDetector", "ModelUnavailableError"]


_MAX_CHARS = 200_000
"""Characters tokenized per input (head and tail kept). Far more than
``max_windows`` windows can cover; it only bounds tokenizer time on huge bodies."""


class ModelUnavailableError(RuntimeError):
    """Raised when the model cannot be loaded.

    The cascade turns this into the policy's ``on_error`` action rather than a
    500, which is what makes fail-open a real behaviour instead of a slogan.
    """


def _softmax(logits: npt.NDArray[np.floating[Any]]) -> npt.NDArray[np.floating[Any]]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    result: npt.NDArray[np.floating[Any]] = exp / np.sum(exp, axis=-1, keepdims=True)
    return result


class ClassifierDetector:
    """ONNX-backed injection classifier."""

    name = "classifier"
    tier = Tier.CLASSIFIER

    def __init__(self, config: ClassifierTierConfig | None = None) -> None:
        self._cfg = config or ClassifierTierConfig()
        self._session: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._input_names: frozenset[str] = frozenset()
        self._injection_index: int = 1
        self._load_lock = asyncio.Lock()
        self._load_error: str | None = None
        self._cache: LRU[float] = LRU(self._cfg.cache_size)
        self._prefix_ids: list[int] = []
        self._suffix_ids: list[int] = []
        self._pad_id = 0

    @property
    def config(self) -> ClassifierTierConfig:
        """The config this detector was built from. The cascade compares it with
        the live policy to rebuild the detector after a hot reload."""
        return self._cfg

    # -- loading ------------------------------------------------------------

    @property
    def loaded(self) -> bool:
        return self._session is not None

    async def ensure_loaded(self) -> None:
        """Load the model once, tolerating concurrent callers.

        The lock matters: without it, N concurrent first-requests each start a
        700MB download.
        """
        if self._session is not None:
            return
        async with self._load_lock:
            # Double-checked locking: another coroutine may have completed the
            # load while we awaited the lock. mypy narrows `_session` to None
            # from the check above and cannot see that, hence the ignore.
            if self._session is not None:
                return  # type: ignore[unreachable]
            if self._load_error is not None:
                # Don't retry a hard failure on every request; a missing model
                # will still be missing and retrying just adds latency to a
                # request that is already going to fail open.
                raise ModelUnavailableError(self._load_error)
            try:
                # Blocking I/O and a CPU-bound graph load: keep it off the event loop.
                await asyncio.to_thread(self._load_sync)
            except Exception as exc:
                self._load_error = f"{type(exc).__name__}: {exc}"
                logger.exception("Tier 2 classifier failed to load")
                raise ModelUnavailableError(self._load_error) from exc

    def _load_sync(self) -> None:
        import json

        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        repo = self._cfg.model_id
        onnx_path = hf_hub_download(repo_id=repo, filename=self._cfg.onnx_file)
        tok_path = hf_hub_download(repo_id=repo, filename="tokenizer.json")

        # The ONNX export keeps config.json beside the graph; fall back to the
        # repo root, since not every export mirrors it.
        try:
            cfg_path = hf_hub_download(
                repo_id=repo, filename=str(Path(self._cfg.onnx_file).parent / "config.json")
            )
        except Exception:
            cfg_path = hf_hub_download(repo_id=repo, filename="config.json")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self._cfg.intra_op_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        tokenizer = Tokenizer.from_file(tok_path)
        # No truncation and no padding: _windows() does the chunking. This used to
        # enable truncation at max_length, which silently made the chunking dead
        # code -- every input was cut to its first window, so an injection after
        # the first ~512 tokens of a long document was never scored.
        tokenizer.no_truncation()
        tokenizer.no_padding()
        # The special tokens this model expects around one sequence (for DeBERTa,
        # [CLS] ... [SEP]), read from the tokenizer rather than hardcoded.
        specials = tokenizer.encode("").ids
        self._prefix_ids = specials[:1]
        self._suffix_ids = specials[1:]
        self._pad_id = tokenizer.token_to_id("[PAD]") or 0

        # Resolve which logit index means "injection" from the model's own
        # id2label rather than assuming index 1. Getting this backwards inverts
        # every score, and it is a silent failure -- the numbers still look
        # plausible.
        with open(cfg_path, encoding="utf-8") as fh:
            model_cfg = json.load(fh)
        self._injection_index = self._resolve_injection_index(model_cfg)

        self._input_names = frozenset(i.name for i in session.get_inputs())
        self._session = session
        self._tokenizer = tokenizer

        logger.info(
            "Tier 2 loaded: repo=%s inputs=%s injection_index=%d labels=%s",
            repo,
            sorted(self._input_names),
            self._injection_index,
            model_cfg.get("id2label"),
        )

        self._warm()

    @staticmethod
    def _resolve_injection_index(model_cfg: dict[str, Any]) -> int:
        id2label: dict[str, str] = model_cfg.get("id2label") or {}
        positive = {"injection", "jailbreak", "malicious", "unsafe", "label_1", "positive", "true"}
        for idx, label in id2label.items():
            if str(label).strip().lower() in positive:
                return int(idx)
        # Binary classifiers overwhelmingly order [benign, malicious].
        logger.warning(
            "could not identify injection label in id2label=%s; defaulting to index 1", id2label
        )
        return 1

    def _warm(self) -> None:
        """Run one throwaway inference.

        The first call through an ORT graph is many times slower than steady
        state. Benchmarking without warming publishes a p50 that no real request
        would ever see.
        """
        try:
            self._infer_sync("warmup text for graph initialization")
        except Exception:
            logger.debug("Tier 2 warmup inference failed", exc_info=True)

    # -- inference ----------------------------------------------------------

    def _feed(self, windows: list[list[int]]) -> dict[str, npt.NDArray[np.int64]]:
        """Build one batch from ``windows``, right-padded with an attention mask.

        Padded positions get mask 0, so they do not change any row's logits: a
        window scores the same alone or batched with longer ones.
        """
        width = max(len(w) for w in windows)
        batch_ids = np.full((len(windows), width), self._pad_id, dtype=np.int64)
        batch_mask = np.zeros((len(windows), width), dtype=np.int64)
        for row, w in enumerate(windows):
            batch_ids[row, : len(w)] = w
            batch_mask[row, : len(w)] = 1
        feed: dict[str, npt.NDArray[np.int64]] = {}
        # Only pass inputs this graph actually declares. DeBERTa exports vary in
        # whether token_type_ids survives the export, and passing an undeclared
        # input is a hard ORT error.
        if "input_ids" in self._input_names:
            feed["input_ids"] = batch_ids
        if "attention_mask" in self._input_names:
            feed["attention_mask"] = batch_mask
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(batch_ids)
        return feed

    def _infer_sync(self, text: str) -> float:
        """Return P(injection) for ``text``, chunking if it exceeds the window.

        Long inputs are split with overlap and max-pooled: an injection buried in
        one paragraph of a long document should score high for the whole document,
        and averaging would dilute it into nothing.
        """
        assert self._session is not None

        # One run per window, deliberately not batched. Batching all windows into
        # one run was measured ~20% *slower* (6 windows: 7.4s batched vs 6.2s
        # looped) with intra_op_threads=1, the server default: a single thread has
        # nothing to parallelise, and padding adds work.
        best = 0.0
        for window in self._windows(text):
            out = self._session.run(None, self._feed([window]))
            probs = _softmax(np.asarray(out[0], dtype=np.float32))
            idx = min(self._injection_index, probs.shape[-1] - 1)
            best = max(best, float(np.max(probs[:, idx])))
        return best

    def _windows(self, text: str) -> list[list[int]]:
        """Token windows covering ``text``, each wrapped in the model's specials.

        Windows overlap by ``chunk_overlap`` tokens so an injection straddling a
        boundary appears whole in at least one. Beyond ``max_windows`` the
        middle is dropped and the head and tail kept: injected instructions in
        documents cluster at the start or the end, rarely the exact middle.
        """
        cap = self._cfg.max_windows
        assert self._tokenizer is not None
        if len(text) > _MAX_CHARS:
            half = _MAX_CHARS // 2
            text = text[:half] + "\n" + text[-half:]

        ids: list[int] = self._tokenizer.encode(text, add_special_tokens=False).ids
        body = self._cfg.max_length - len(self._prefix_ids) - len(self._suffix_ids)
        stride = max(body - self._cfg.chunk_overlap, 1)

        end = max(len(ids) - self._cfg.chunk_overlap, 1)
        chunks = [ids[i : i + body] for i in range(0, end, stride)]
        if len(chunks) > cap:
            head = (cap + 1) // 2
            chunks = chunks[:head] + chunks[len(chunks) - (cap - head) :]
        return [self._prefix_ids + c + self._suffix_ids for c in chunks]

    async def score(self, text: str) -> float:
        """P(injection) in [0,1]. Loads the model on first use."""
        await self.ensure_loaded()
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        value = await asyncio.to_thread(self._infer_sync, text)
        self._cache.put(key, value)
        return value

    # -- Detector protocol --------------------------------------------------

    async def check(self, text: str, ctx: DetectionContext) -> Verdict:
        """Score the text and report it. **This tier never returns BLOCK.**

        It reports ALLOW below the band and FLAG at or above it, and lets the
        cascade decide what a score means. That split is load-bearing, not
        stylistic: the cascade may downgrade an uncorroborated high score
        (``Policy.require_corroboration``), and because verdicts merge by taking
        the *maximum* action, a BLOCK returned from here could never be walked
        back. Keeping the block decision in exactly one place also keeps the
        escalation-rate metric meaningful.
        """
        policy: Policy = ctx.policy
        th = policy.thresholds

        with Timer() as t:
            score = await self.score(text)

        if score >= th.classifier_high:
            action = Action.FLAG
            severity = Severity.HIGH
            message = f"Classifier confidence {score:.2f} above block threshold."
        elif score >= th.classifier_low:
            action = Action.FLAG
            severity = Severity.MEDIUM
            message = f"Classifier confidence {score:.2f} inside escalation band."
        else:
            return Verdict(
                action=Action.ALLOW,
                score=score,
                tier=Tier.CLASSIFIER,
                latency_ms=t.ms,
                tiers_run=(Tier.CLASSIFIER,),
                metadata={"classifier_score": score},
            )

        return Verdict(
            action=action,
            score=score,
            findings=(
                Finding(
                    rule_id="clf.injection",
                    category=Category.PROMPT_INJECTION,
                    severity=severity,
                    message=message,
                    confidence=score,
                    tier=Tier.CLASSIFIER,
                ),
            ),
            tier=Tier.CLASSIFIER,
            latency_ms=t.ms,
            tiers_run=(Tier.CLASSIFIER,),
            metadata={"classifier_score": score},
        )

    @property
    def cache_stats(self) -> dict[str, float | int]:
        return {
            "hits": self._cache.hits,
            "misses": self._cache.misses,
            "hit_rate": self._cache.hit_rate,
            "size": len(self._cache._data),  # noqa: SLF001 - own inner type
        }
