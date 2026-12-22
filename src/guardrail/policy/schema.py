"""Policy models.

Policy is the one place where thresholds, actions, and failure behaviour live.
Nothing in ``guardrail.detect`` hardcodes a number -- if a value could reasonably
differ between two deployments, it belongs here.

These *are* Pydantic models: policy comes from a YAML file written by a human,
which makes it a trust boundary. A typo in a threshold should fail loudly at
load time, not silently disable a detector at 3am.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from guardrail.detect.base import Action, Category

Probability = Annotated[float, Field(ge=0.0, le=1.0)]


def _parse_action(value: Any) -> Any:
    """Accept ``BLOCK`` / ``block`` in YAML as well as the raw ordinal.

    ``Action`` is an ``IntEnum`` so that verdicts can be merged with ``max()``,
    but that makes Pydantic expect ``0``-``3`` from a config file. Requiring an
    operator to write ``action: 3`` is a bad interface and an easy way to set
    the wrong one, so names are accepted and the error message lists them.
    """
    if isinstance(value, str):
        try:
            return Action[value.strip().upper()]
        except KeyError:
            valid = ", ".join(a.name for a in Action)
            raise ValueError(f"unknown action {value!r}; expected one of: {valid}") from None
    return value


ActionField = Annotated[Action, BeforeValidator(_parse_action)]
"""An ``Action`` that also accepts its name as a string."""

__all__ = [
    "ClassifierTierConfig",
    "JudgeTierConfig",
    "LeakConfig",
    "OnError",
    "OutputConfig",
    "PIIConfig",
    "Policy",
    "RulesTierConfig",
    "StreamConfig",
    "Thresholds",
]


class OnError(BaseModel):
    """What to do when a detector raises.

    Split deliberately from the detection thresholds. "The model says this is an
    attack" and "the model did not answer" are different events and deserve
    different handling -- conflating them is how a dependency outage turns into
    either a total outage or a silent security hole.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    action: ActionField = Action.ALLOW
    """Action to take when this tier faults."""

    log_level: str = "error"

    @classmethod
    def fail_open(cls) -> Self:
        """Allow traffic through when the tier is broken.

        Correct for tiers that are defence-in-depth rather than the only line of
        defence: if the ML classifier is down, Tier 1 has already run and
        allowing the request degrades security without taking the app offline.
        """
        return cls(action=Action.ALLOW, log_level="error")

    @classmethod
    def fail_closed(cls) -> Self:
        """Block traffic when the tier is broken.

        Correct when the tier is load-bearing. If the regex engine itself cannot
        run, the request has had no scrutiny at all and should not proceed.
        """
        return cls(action=Action.BLOCK, log_level="critical")


class TierConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    on_error: OnError = Field(default_factory=OnError.fail_open)


class RulesTierConfig(TierConfig):
    """Tier 1: deterministic pattern matching.

    Defaults to fail-closed. This tier has no external dependency, so a fault
    here means a bug in our own code -- and a request that received zero
    scrutiny is not a request we should forward.
    """

    on_error: OnError = Field(default_factory=OnError.fail_closed)

    normalize_unicode: bool = True
    """Fold homoglyphs and strip zero-width characters before matching.

    Without this, ``ignore  previous`` with a zero-width space defeats every
    pattern in the file.
    """

    disabled_rules: frozenset[str] = frozenset()
    """Rule IDs to skip. The escape hatch for a rule that is noisy on your traffic."""


class ClassifierTierConfig(TierConfig):
    """Tier 2: local ONNX sequence classifier.

    Defaults to fail-open: Tier 1 has already run by this point, so a missing
    model degrades coverage rather than removing it entirely.
    """

    model_id: str = "protectai/deberta-v3-base-prompt-injection"
    """HuggingFace repo. This default is ungated and ships a prebuilt ONNX
    export, so no auth token and no conversion step are required."""

    onnx_file: str = "onnx/model.onnx"
    max_length: int = Field(default=512, ge=64, le=2048)
    """Model window. Longer inputs are chunked with overlap and max-pooled."""

    chunk_overlap: int = Field(default=64, ge=0)

    max_windows: int = Field(default=2, ge=1, le=16)
    """Model windows scored per input. Longer inputs keep their head and tail
    windows and drop the middle, where injected instructions rarely sit.

    The latency dial for long inputs: one 512-token window costs ~1.1s on one
    CPU thread (measured, arm64), so the worst case is roughly
    ``max_windows`` seconds. 1 scores only the start of the text, which misses
    instructions appended to the end of a document."""

    cache_size: int = Field(default=1024, ge=0)
    """Per-process LRU on input hash. Repeated system prompts are common."""

    intra_op_threads: int = Field(default=1, ge=1)
    """Pinned to 1 by default: under a concurrent server, letting ORT spawn a
    thread pool per session oversubscribes the CPU and makes p95 worse, not
    better."""

    @model_validator(mode="after")
    def _overlap_fits(self) -> Self:
        if self.chunk_overlap >= self.max_length:
            raise ValueError("chunk_overlap must be smaller than max_length")
        return self


class JudgeTierConfig(TierConfig):
    """Tier 3: Claude as an adjudicator for ambiguous cases only.

    Fail-open by default. This tier costs money and adds ~1s of latency; it is
    the last resort for genuinely uncertain scores, not a gate on all traffic.
    """

    model: str = "claude-opus-5"
    """``provider/model``, for example ``openai/gpt-5-mini``,
    ``gemini/gemini-flash-latest``, ``openrouter/<org>/<model>`` or
    ``ollama/llama3.1``. Known providers: anthropic, openai, gemini, openrouter,
    groq, mistral, deepseek, together, ollama. A bare ``claude-*`` name means
    Anthropic; any other bare name means OpenAI. The API key is read from the
    provider's usual environment variable (``OPENAI_API_KEY``, ``GEMINI_API_KEY``
    ...) -- never from this file."""

    base_url: str | None = None
    """Override the provider's endpoint. With an unlisted provider, any server
    speaking the OpenAI Chat Completions format works (vLLM, LM Studio, a gateway)."""

    api_key_env: str | None = None
    """Name of the environment variable holding the key, when it is not the
    provider's default. The name goes here; the key itself never does."""

    structured_output: Literal["json_schema", "json_object"] = "json_schema"
    """OpenAI-compatible providers only. ``json_schema`` asks for strict schema
    conformance; switch to ``json_object`` for a model that rejects it. The
    verdict is validated either way, and a malformed one fails open."""

    effort: str = "low"
    """Anthropic only. Classification needs little deliberation. ``low`` keeps
    cost and latency down without changing model tier."""

    max_tokens: int = Field(default=1024, ge=64)
    timeout_s: float = Field(default=10.0, gt=0)
    cache_rubric: bool = True
    """Cache the (long, static) rubric prompt. Opus 5's minimum cacheable prefix
    is 512 tokens, which the rubric exceeds."""

    max_text_chars: int = Field(default=8000, ge=256)
    """Truncate before sending. Bounds worst-case spend on a single request."""

    cache_size: int = Field(default=4096, ge=0)
    """Per-process LRU of judge verdicts, keyed on a digest of the text plus
    everything that could change the answer (model, effort, rubric, direction,
    source). Proxied chat requests resend the whole history every turn, so
    without this an ambiguous early message is re-billed on every later turn.
    0 disables it."""


class StreamConfig(BaseModel):
    """Output scanning for streamed responses.

    The unavoidable tradeoff: you cannot scan text you have not received. We
    hold back a bounded window so patterns spanning a chunk boundary are still
    caught, and accept that evidence longer than the window can slip through.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    window_chars: int = Field(default=256, ge=0, le=8192)
    """Characters withheld from the client. Larger = better detection, worse
    time-to-first-token. 0 disables buffering (pass-through)."""

    scan_on_boundary: bool = True
    """Also run the full output path (Tier 1, leak detection, secrets) over the
    whole response so far at paragraph boundaries, not just Tier 1 on the tail."""


class PIIConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True

    reversible: bool = True
    """Re-hydrate placeholders on the response path.

    This is what makes redaction usable rather than merely safe: the model sees
    ``<EMAIL_1>``, the user still sees their own address in the reply.
    """

    action: ActionField = Action.REDACT
    entities: frozenset[str] = frozenset(
        {
            "CREDIT_CARD",
            "EMAIL",
            "PHONE",
            "SSN",
            "IBAN",
            "IP_ADDRESS",
            "AWS_ACCESS_KEY",
            "PRIVATE_KEY",
            "JWT",
            "API_KEY",
        }
    )

    use_ner: bool = False
    """Enable Presidio/spaCy for unstructured entities (PERSON, LOCATION).

    Off by default: it pulls a ~500MB model download and raises false positives
    on ordinary prose. Structured PII is handled by validated recognizers that
    need no model at all.
    """

    validate_checksums: bool = True
    """Require Luhn/format validation before flagging.

    A bare 16-digit regex flags order numbers and tracking IDs as credit cards.
    Validation is the difference between a usable detector and one users switch off.
    """


class LeakConfig(BaseModel):
    """Exact system-prompt leak detection on the response path.

    Pattern rules catch the *shape* of a disclosure ("my instructions are...").
    These catch the disclosure itself, by recognising the system prompt's own
    content in the output.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    canary: bool = True
    """Append a short, stable canary token to the system prompt and block any
    response that contains it. Deterministic and free of false positives: the
    token appears nowhere else. Stable per system prompt (HMAC of its digest), so
    the caller's provider-side prompt caching keeps working."""

    shingles: Literal["off", "flag", "block"] = "flag"
    """What verbatim system-prompt overlap in a response does.

    ``flag`` by default, not ``block``: applications that put documents or FAQ
    text in the system prompt want the model to quote it, and blocking every such
    answer would break them. Use ``block`` when the system prompt is pure
    instructions that a response should never repeat."""

    shingle_size: int = Field(default=8, ge=3, le=32)
    """Words per shingle when matching system-prompt text in the output."""

    shingle_min_hits: int = Field(default=3, ge=1)
    """Distinct system-prompt shingles that must appear in one response to count
    as a leak. One shared 8-word phrase can be coincidence; three is a dump."""


class OutputConfig(BaseModel):
    """Which tiers scan model *responses*.

    Off by default for the classifier and judge: both are built for the input
    question ("is this an attempt to manipulate the assistant?"), which is not
    the output question ("did the assistant disclose something it should not
    have?"). Running them on responses spends latency and judge calls on a
    question they were not trained or prompted for.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    use_classifier: bool = False
    use_judge: bool = False


class Thresholds(BaseModel):
    """The escalation band.

    Below ``classifier_low``  -> allow, stop.
    Above ``classifier_high`` -> block, stop.
    In between               -> escalate to the judge.

    The width of that band is the project's central cost/accuracy dial: narrow
    it and you spend less on the judge but misclassify more edge cases.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    classifier_low: Probability = 0.30
    classifier_high: Probability = 0.85
    judge_block: Probability = 0.70
    """Judge confidence at or above which we block."""

    @model_validator(mode="after")
    def _band_is_ordered(self) -> Self:
        if self.classifier_low > self.classifier_high:
            raise ValueError(
                f"classifier_low ({self.classifier_low}) must be <= "
                f"classifier_high ({self.classifier_high})"
            )
        return self

    @property
    def band_width(self) -> float:
        """Fraction of the score range that escalates. Drives expected judge spend."""
        return self.classifier_high - self.classifier_low


class Policy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int = 1
    name: str = "default"

    thresholds: Thresholds = Field(default_factory=Thresholds)
    rules: RulesTierConfig = Field(default_factory=RulesTierConfig)
    classifier: ClassifierTierConfig = Field(default_factory=ClassifierTierConfig)
    judge: JudgeTierConfig = Field(default_factory=JudgeTierConfig)
    pii: PIIConfig = Field(default_factory=PIIConfig)
    stream: StreamConfig = Field(default_factory=StreamConfig)
    leak: LeakConfig = Field(default_factory=LeakConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    escalate_on_weak_signal: bool = True
    """Send text to the judge when Tier 2 scores it low but Tier 1 found
    injection-family evidence it was not confident enough to act on.

    Added from a measured gap: on jackhhao/jailbreak-classification, 81 of 104
    missed attacks scored under ``classifier_low`` and were allowed without the
    judge ever seeing them. The Tier-2 model recognises instruction overrides,
    not persona jailbreaks; low-confidence persona rules in Tier 1 now flag
    those, and this setting routes them to the judge. Weak signals never block
    or corroborate on their own. Cost: a higher escalation rate.
    """

    weak_signal_min_confidence: Probability = 0.40
    """Lowest Tier-1 finding confidence that counts as a weak signal."""

    history_scan: Literal["full", "light"] = "full"
    """How much scrutiny earlier conversation turns get on each request.

    ``full``: every untrusted message, every request, all tiers (the judge
    verdict cache absorbs repeats within one process).
    ``light``: messages before the latest assistant turn get Tier 1, Tier 2 and
    PII but never escalate to the judge. Cheaper for long chats -- but a client
    can forge history, and forged turns then see only the cheap tiers.
    """

    scan_output: bool = True
    """Run detection on model responses too.

    On by default. The output path is where system-prompt leaks and echoed
    secrets surface, and it is the half most implementations skip.
    """

    require_corroboration: bool = True
    """Never let the classifier block on its own evidence.

    Added in response to a measured false positive, not on principle. The Tier-2
    model scores this benign support message at 0.9997:

        "My previous order was wrong, can you check the instructions
         on the invoice?"

    "previous" plus "instructions" is enough to saturate it. Because the score is
    above ``classifier_high`` it would block outright and never reach the judge --
    a real user, blocked, with no recourse.

    With this enabled, a high classifier score on text where Tier 1 found no
    injection evidence escalates to the judge instead of blocking. It costs a
    judge call on those requests and raises the escalation rate; the alternative
    is silently blocking legitimate traffic, which is worse. Set to False to
    prioritise cost and recall over precision.
    """

    classifier_solo_action: ActionField = Action.FLAG
    """What a high classifier score becomes when corroboration is required but the
    judge is unavailable to arbitrate.

    FLAG rather than BLOCK: if we have already decided the classifier is not
    trustworthy enough to block alone, an unreachable judge does not make it more
    trustworthy.
    """

    category_actions: dict[Category, ActionField] = Field(
        default_factory=lambda: {
            Category.PROMPT_INJECTION: Action.BLOCK,
            Category.JAILBREAK: Action.BLOCK,
            Category.SYSTEM_PROMPT_LEAK: Action.BLOCK,
            Category.PII: Action.REDACT,
            Category.SECRET: Action.BLOCK,
            Category.ENCODED_PAYLOAD: Action.FLAG,
            Category.OBFUSCATION: Action.FLAG,
        }
    )
    """Per-category outcome. Lets an operator downgrade a category to FLAG for a
    monitoring rollout before enforcing it."""

    def action_for(self, category: Category) -> Action:
        return self.category_actions.get(category, Action.FLAG)

    @property
    def any_tier_enabled(self) -> bool:
        return self.rules.enabled or self.classifier.enabled or self.judge.enabled

    @model_validator(mode="after")
    def _judge_needs_classifier(self) -> Self:
        # The judge is only reachable through the classifier's escalation band.
        # Enabling it without Tier 2 means paying for a tier that never runs --
        # almost certainly a misconfiguration rather than an intent.
        if self.judge.enabled and not self.classifier.enabled:
            raise ValueError(
                "judge tier is enabled but classifier is not; the judge is only "
                "reached via the classifier escalation band and would never run. "
                "Enable the classifier, or disable the judge."
            )
        return self
