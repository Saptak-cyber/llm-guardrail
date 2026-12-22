"""Policy loading and hot reload.

The important property here is that a bad edit can never take the gateway down
or, worse, silently disable enforcement. ``PolicyStore`` validates a candidate
policy *before* swapping it in and keeps serving the last known-good version if
validation fails.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from guardrail.policy.schema import Policy

logger = logging.getLogger(__name__)

__all__ = ["PolicyError", "PolicyStore", "load_policy"]


class PolicyError(Exception):
    """Raised when a policy file cannot be parsed or fails validation."""


def load_policy(path: str | Path) -> Policy:
    """Read and validate a policy YAML file.

    Raises ``PolicyError`` with the underlying validation detail attached --
    Pydantic's messages name the offending field, which is exactly what an
    operator needs and what a bare "invalid policy" would throw away.
    """
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyError(f"cannot read policy file {p}: {exc}") from exc

    try:
        data: Any = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise PolicyError(f"policy file {p} is not valid YAML: {exc}") from exc

    if data is None:
        # An empty file is a legitimate way to say "use every default".
        data = {}
    if not isinstance(data, dict):
        raise PolicyError(f"policy file {p} must contain a mapping, got {type(data).__name__}")

    try:
        return Policy.model_validate(data)
    except ValidationError as exc:
        raise PolicyError(f"policy file {p} failed validation:\n{exc}") from exc


class PolicyStore:
    """Holds the active policy and optionally reloads it on change.

    Reads are lock-free: ``current`` returns an immutable ``Policy`` and reload
    rebinds the attribute. Python attribute assignment is atomic under the GIL,
    so a request either sees the old policy or the new one, never a half-applied
    mixture. That matters -- a request evaluated against Tier 2's old threshold
    and Tier 3's new one would be genuinely hard to debug.
    """

    def __init__(
        self,
        policy: Policy,
        path: Path | None = None,
        transform: Callable[[Policy], Policy] | None = None,
    ) -> None:
        """``transform`` is applied to every policy this store installs from a
        file -- the initial one and every reload. Deployment settings that must
        win over the file (``GUARDRAIL_JUDGE_MODEL``, demo-mode limits) go there,
        so a hot reload cannot silently undo them."""
        self._transform = transform
        self._policy = transform(policy) if transform else policy
        self._path = path
        self._task: asyncio.Task[None] | None = None
        self._generation = 0
        self.reload_failures = 0

    @classmethod
    def from_path(
        cls, path: str | Path, transform: Callable[[Policy], Policy] | None = None
    ) -> PolicyStore:
        p = Path(path)
        return cls(load_policy(p), p, transform)

    @classmethod
    def defaults(cls) -> PolicyStore:
        """In-memory store using schema defaults. Used by tests and the SDK."""
        return cls(Policy())

    @property
    def current(self) -> Policy:
        return self._policy

    def set_current(self, policy: Policy) -> None:
        """Install ``policy`` programmatically, without touching the file.

        Used by tests and embedders. Not passed through ``transform``, and does
        not bump ``generation``, which counts reloads from disk.
        """
        self._policy = policy

    @property
    def generation(self) -> int:
        """Increments on every successful reload. Exported as a metric so a
        deploy can assert the new policy actually landed."""
        return self._generation

    def reload(self) -> bool:
        """Re-read from disk. Returns True if a new policy was installed.

        A validation failure is logged and counted, and the existing policy stays
        active. Refusing to apply a broken policy is the whole point: the
        alternative is a typo in a threshold silently setting it to a default.
        """
        if self._path is None:
            return False
        try:
            candidate = load_policy(self._path)
        except PolicyError:
            self.reload_failures += 1
            logger.exception(
                "policy reload failed; continuing with generation %d", self._generation
            )
            return False

        self._policy = self._transform(candidate) if self._transform else candidate
        self._generation += 1
        logger.info("policy reloaded: name=%s generation=%d", candidate.name, self._generation)
        return True

    async def watch(self) -> None:
        """Reload whenever the policy file changes on disk.

        ``watchfiles`` debounces internally, which matters because editors
        typically write via a temp file and rename, producing several events for
        one logical save.
        """
        if self._path is None:
            return
        try:
            from watchfiles import awatch
        except ImportError:
            logger.warning("watchfiles not installed; policy hot reload disabled")
            return

        logger.info("watching %s for policy changes", self._path)
        async for _ in awatch(self._path):
            self.reload()

    def start_watching(self) -> None:
        if self._path is None or self._task is not None:
            return
        self._task = asyncio.create_task(self.watch())

    async def stop_watching(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        finally:
            self._task = None
