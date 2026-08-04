"""Policy validation, loading, and hot reload."""

from __future__ import annotations

from pathlib import Path

import pytest

from guardrail.detect.base import Action, Category
from guardrail.policy.loader import PolicyError, PolicyStore, load_policy
from guardrail.policy.schema import (
    ClassifierTierConfig,
    JudgeTierConfig,
    OnError,
    Policy,
    Thresholds,
)


class TestValidation:
    def test_defaults_are_valid(self) -> None:
        policy = Policy()
        assert policy.any_tier_enabled
        assert policy.thresholds.classifier_low < policy.thresholds.classifier_high

    def test_band_must_be_ordered(self) -> None:
        with pytest.raises(ValueError, match="classifier_low"):
            Thresholds(classifier_low=0.9, classifier_high=0.2)

    def test_probability_bounds_enforced(self) -> None:
        with pytest.raises(ValueError):
            Thresholds(classifier_low=1.5)

    def test_judge_without_classifier_is_rejected(self) -> None:
        """The judge is only reachable through the classifier band.

        Allowing this combination would mean paying for a tier that can never run
        -- almost certainly a misconfiguration, so it fails loudly.
        """
        with pytest.raises(ValueError, match="never run"):
            Policy(
                classifier=ClassifierTierConfig(enabled=False),
                judge=JudgeTierConfig(enabled=True),
            )

    def test_unknown_field_is_rejected(self) -> None:
        """A typo must not silently fall back to a default."""
        with pytest.raises(ValueError):
            Policy.model_validate({"thresholds": {"classifier_lo": 0.4}})

    def test_chunk_overlap_must_fit(self) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            ClassifierTierConfig(max_length=128, chunk_overlap=128)

    def test_band_width(self) -> None:
        assert Thresholds(classifier_low=0.3, classifier_high=0.85).band_width == pytest.approx(
            0.55
        )


class TestFailureDefaults:
    def test_rules_fails_closed(self) -> None:
        """Tier 1 has no dependency; a fault means the request got no scrutiny."""
        assert Policy().rules.on_error.action is Action.BLOCK

    def test_classifier_and_judge_fail_open(self) -> None:
        policy = Policy()
        assert policy.classifier.on_error.action is Action.ALLOW
        assert policy.judge.on_error.action is Action.ALLOW

    def test_helpers(self) -> None:
        assert OnError.fail_open().action is Action.ALLOW
        assert OnError.fail_closed().action is Action.BLOCK


class TestCategoryActions:
    def test_defaults(self) -> None:
        policy = Policy()
        assert policy.action_for(Category.PROMPT_INJECTION) is Action.BLOCK
        assert policy.action_for(Category.PII) is Action.REDACT
        assert policy.action_for(Category.SECRET) is Action.BLOCK
        assert policy.action_for(Category.OBFUSCATION) is Action.FLAG

    def test_can_downgrade_for_monitoring_rollout(self) -> None:
        """Operators need a way to observe before enforcing."""
        policy = Policy(category_actions={Category.PROMPT_INJECTION: Action.FLAG})
        assert policy.action_for(Category.PROMPT_INJECTION) is Action.FLAG


class TestLoading:
    def test_load_yaml(self, tmp_path: Path) -> None:
        p = tmp_path / "policy.yaml"
        p.write_text(
            "name: strict\nthresholds:\n  classifier_low: 0.2\n  classifier_high: 0.7\n",
            encoding="utf-8",
        )
        policy = load_policy(p)
        assert policy.name == "strict"
        assert policy.thresholds.classifier_high == 0.7

    def test_empty_file_means_all_defaults(self, tmp_path: Path) -> None:
        p = tmp_path / "empty.yaml"
        p.write_text("", encoding="utf-8")
        assert load_policy(p).name == "default"

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(PolicyError, match="cannot read"):
            load_policy(tmp_path / "nope.yaml")

    def test_malformed_yaml(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text("name: [unclosed\n", encoding="utf-8")
        with pytest.raises(PolicyError, match="not valid YAML"):
            load_policy(p)

    def test_non_mapping(self, tmp_path: Path) -> None:
        p = tmp_path / "list.yaml"
        p.write_text("- a\n- b\n", encoding="utf-8")
        with pytest.raises(PolicyError, match="must contain a mapping"):
            load_policy(p)

    def test_validation_error_names_the_field(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.yaml"
        p.write_text("thresholds:\n  classifier_low: 5.0\n", encoding="utf-8")
        with pytest.raises(PolicyError, match="classifier_low"):
            load_policy(p)


class TestActionParsing:
    """``Action`` is an IntEnum for merge semantics, but YAML must stay readable."""

    @pytest.mark.parametrize("name", ["BLOCK", "block", " Block ", "FLAG", "redact", "allow"])
    def test_action_names_are_accepted(self, name: str) -> None:
        policy = Policy.model_validate({"pii": {"action": name}})
        assert policy.pii.action is Action[name.strip().upper()]

    def test_ordinal_still_works(self) -> None:
        assert Policy.model_validate({"pii": {"action": 3}}).pii.action is Action.BLOCK

    def test_unknown_action_lists_valid_options(self) -> None:
        """The error must tell the operator what to write instead."""
        with pytest.raises(ValueError, match="expected one of: ALLOW, FLAG, REDACT, BLOCK"):
            Policy.model_validate({"pii": {"action": "DENY"}})

    def test_category_actions_accept_names(self) -> None:
        policy = Policy.model_validate({"category_actions": {"prompt_injection": "FLAG"}})
        assert policy.action_for(Category.PROMPT_INJECTION) is Action.FLAG

    def test_on_error_accepts_names(self) -> None:
        policy = Policy.model_validate({"classifier": {"on_error": {"action": "BLOCK"}}})
        assert policy.classifier.on_error.action is Action.BLOCK


class TestShippedPolicy:
    def test_default_policy_file_is_valid(self) -> None:
        """The policy we ship must load. It is also the documentation."""
        path = Path(__file__).resolve().parents[1] / "policies" / "default.yaml"
        policy = load_policy(path)
        assert policy.name == "default"
        assert policy.require_corroboration is True
        assert policy.rules.on_error.action is Action.BLOCK
        assert policy.classifier.on_error.action is Action.ALLOW

    def test_shipped_policy_matches_schema_defaults(self) -> None:
        """Drift guard.

        The file is meant to spell out the defaults. If a schema default changes
        and the file is not updated, the two disagree and the file becomes
        misleading documentation.
        """
        path = Path(__file__).resolve().parents[1] / "policies" / "default.yaml"
        assert load_policy(path) == Policy()


class TestHotReload:
    def test_reload_installs_new_policy(self, tmp_path: Path) -> None:
        p = tmp_path / "policy.yaml"
        p.write_text("name: first\n", encoding="utf-8")
        store = PolicyStore.from_path(p)
        assert store.current.name == "first"
        assert store.generation == 0

        p.write_text("name: second\n", encoding="utf-8")
        assert store.reload() is True
        assert store.current.name == "second"
        assert store.generation == 1

    def test_bad_edit_keeps_last_good_policy(self, tmp_path: Path) -> None:
        """The critical property: a typo must not disable enforcement.

        The alternative -- resetting to defaults or crashing -- turns a one-character
        mistake into either an outage or a silent security regression.
        """
        p = tmp_path / "policy.yaml"
        p.write_text("name: good\nthresholds:\n  classifier_high: 0.7\n", encoding="utf-8")
        store = PolicyStore.from_path(p)

        p.write_text(
            "name: broken\nthresholds:\n  classifier_high: not_a_number\n", encoding="utf-8"
        )
        assert store.reload() is False
        assert store.current.name == "good"
        assert store.current.thresholds.classifier_high == 0.7
        assert store.reload_failures == 1
        assert store.generation == 0

    def test_reload_is_noop_without_a_path(self) -> None:
        store = PolicyStore.defaults()
        assert store.reload() is False
