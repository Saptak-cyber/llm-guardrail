"""Request/response shape handling for the Anthropic and OpenAI APIs.

The proxy must be genuinely drop-in: a caller changes ``base_url`` and nothing
else. That means we forward payloads we do not fully understand, touching only the
text nodes we need to inspect or rewrite and leaving every other field -- tools,
metadata, sampling params, future additions -- exactly as received.

Hence the path-based approach below rather than parsing into typed models: an
unknown field cannot be dropped if we never deserialize it into a schema that
lacks it.

**Which text gets scanned.** Only ``user`` and ``tool`` roles are treated as
untrusted for injection purposes. The ``system`` prompt is authored by the
application, so scanning it for injection would flag the developer's own
instructions. Tool results are included deliberately -- they are the main vector
for *indirect* injection, where the payload arrives through a retrieved document
or an API response rather than from the user directly.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

__all__ = ["APIFormat", "TextNode", "extract_stream_text", "iter_text_nodes", "set_at"]

Path = tuple[str | int, ...]

UNTRUSTED_ROLES = frozenset({"user", "tool", "function"})


class APIFormat(StrEnum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"


@dataclass(frozen=True, slots=True)
class TextNode:
    path: Path
    text: str
    role: str

    @property
    def untrusted(self) -> bool:
        return self.role in UNTRUSTED_ROLES


def iter_text_nodes(payload: dict[str, Any], fmt: APIFormat) -> Iterator[TextNode]:
    """Yield every addressable text node in a request body.

    Handles both content shapes each API accepts: a bare string, or a list of
    typed blocks. Non-text blocks (images, documents, tool_use) are skipped
    rather than stringified.
    """
    messages = payload.get("messages")
    if isinstance(messages, list):
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "user"))
            content = msg.get("content")

            if isinstance(content, str):
                yield TextNode(("messages", i, "content"), content, role)
                continue

            if not isinstance(content, list):
                continue

            for j, block in enumerate(content):
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text" and isinstance(block.get("text"), str):
                    yield TextNode(("messages", i, "content", j, "text"), block["text"], role)
                elif btype == "tool_result":
                    # Indirect injection lands here: content fetched by a tool and
                    # replayed into the conversation.
                    inner = block.get("content")
                    if isinstance(inner, str):
                        yield TextNode(("messages", i, "content", j, "content"), inner, "tool")
                    elif isinstance(inner, list):
                        for k, sub in enumerate(inner):
                            if isinstance(sub, dict) and isinstance(sub.get("text"), str):
                                yield TextNode(
                                    ("messages", i, "content", j, "content", k, "text"),
                                    sub["text"],
                                    "tool",
                                )

    # Anthropic keeps the system prompt out of `messages`; OpenAI puts it in as a
    # role. Either way it is application-authored, so it is surfaced with role
    # "system" and callers can decide (we scan it for PII, not for injection).
    if fmt is APIFormat.ANTHROPIC:
        system = payload.get("system")
        if isinstance(system, str):
            yield TextNode(("system",), system, "system")
        elif isinstance(system, list):
            for i, block in enumerate(system):
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    yield TextNode(("system", i, "text"), block["text"], "system")


def set_at(payload: dict[str, Any], path: Path, value: str) -> None:
    """Write ``value`` at ``path``, mutating ``payload`` in place."""
    cursor: Any = payload
    for key in path[:-1]:
        cursor = cursor[key]
    cursor[path[-1]] = value


def get_at(payload: dict[str, Any], path: Path) -> Any:
    """Read the value at ``path``."""
    cursor: Any = payload
    for key in path:
        cursor = cursor[key]
    return cursor


def last_assistant_index(payload: dict[str, Any]) -> int:
    """Index in ``messages`` of the latest assistant turn, or -1 if there is none.

    Messages before it are conversation history the gateway has (normally)
    already scanned on an earlier request; messages after it are new this turn.
    """
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return -1
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            return i
    return -1


def is_history(node: TextNode, last_assistant: int) -> bool:
    """Whether ``node`` sits before the latest assistant turn."""
    path = node.path
    return (
        len(path) >= 2
        and path[0] == "messages"
        and isinstance(path[1], int)
        and path[1] < last_assistant
    )


def extract_stream_text(event: dict[str, Any], fmt: APIFormat) -> str | None:
    """Pull the incremental text out of one streaming event.

    Returns ``None`` for events that carry no text (message start/stop, ping,
    tool-use deltas), which pass through untouched.
    """
    if fmt is APIFormat.ANTHROPIC:
        if event.get("type") != "content_block_delta":
            return None
        delta = event.get("delta")
        if isinstance(delta, dict) and delta.get("type") == "text_delta":
            text = delta.get("text")
            return text if isinstance(text, str) else None
        return None

    choices = event.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
    if isinstance(delta, dict):
        content = delta.get("content")
        return content if isinstance(content, str) else None
    return None


def rewrite_stream_text(event: dict[str, Any], fmt: APIFormat, text: str) -> dict[str, Any]:
    """Return a copy of ``event`` carrying ``text`` as its delta."""
    import copy

    out = copy.deepcopy(event)
    if fmt is APIFormat.ANTHROPIC:
        out["delta"]["text"] = text
    else:
        out["choices"][0]["delta"]["content"] = text
    return out


def extract_response_texts(payload: dict[str, Any], fmt: APIFormat) -> list[tuple[Path, str]]:
    """Addressable text nodes in a non-streaming response body."""
    out: list[tuple[Path, str]] = []
    if fmt is APIFormat.ANTHROPIC:
        content = payload.get("content")
        if isinstance(content, list):
            for i, block in enumerate(content):
                if (
                    isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                ):
                    out.append((("content", i, "text"), block["text"]))
    else:
        choices = payload.get("choices")
        if isinstance(choices, list):
            for i, choice in enumerate(choices):
                if not isinstance(choice, dict):
                    continue
                msg = choice.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    out.append((("choices", i, "message", "content"), msg["content"]))
    return out
