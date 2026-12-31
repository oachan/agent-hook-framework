"""Choose old tool results to leave out of a request, once the conversation grows long."""

import json
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from .redaction import CALLS, MEDIA, SIGNED

CLEARED = "[cleared]"


def check_settings(trigger_tokens: int, keep: int, exclude: Collection[str] = ()) -> None:
    if type(trigger_tokens) is not int or trigger_tokens < 0:
        raise ValueError("trigger_tokens must be zero or a positive integer")
    if type(keep) is not int or keep < 0:
        raise ValueError("keep must be zero or a positive integer")
    if isinstance(exclude, str) or not all(isinstance(name, str) for name in exclude):
        raise ValueError("exclude must be a list of tool names")


def results_to_clear(
    messages: Sequence[Mapping[str, Any]], *, trigger_tokens: int = 100_000, keep: int = 3, exclude: Collection[str] = (),
) -> list[int]:
    """Return the positions of the tool results whose content can be replaced by a placeholder.

    ``messages`` is the whole conversation, oldest first, as ``{"role", "content"}``. A reply that requests tools has
    ``tool_calls`` with ``id``, ``name``, and ``args``; a result has the matching ``tool_call_id``. Nothing is removed,
    so calls and results stay paired. The newest ``keep`` results and results without a matching call are left alone.
    """
    if estimate_tokens(messages) <= trigger_tokens:
        return []
    results = [index for index, message in enumerate(messages) if message["role"] == "tool"]
    old = results[:-keep] if keep else results
    chosen, calls = set(old), {}
    positions = []
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            # A later reply may use the same call IDs again, so only the latest reply counts.
            calls = {call["id"]: call["name"] for call in message.get("tool_calls") or ()}
        elif index in chosen and calls.get(message.get("tool_call_id"), None) not in (None, *exclude):
            positions.append(index)
    return positions


def estimate_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Estimate from text and tool arguments: four ASCII characters, or one other character, count as a token.

    Structured blocks count with their JSON. Real tokenizers differ, and images, reasoning, the system prompt, and tool definitions are not included.
    """
    parts = []
    for message in messages:
        content = message.get("content")
        blocks = content if isinstance(content, list) else [content]
        for block in blocks:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") not in MEDIA | SIGNED | CALLS:  # Calls are counted below.
                parts.append(json.dumps(block, ensure_ascii=False, default=str))
        parts += [json.dumps(call["args"], ensure_ascii=False) for call in message.get("tool_calls") or ()]
    text = "".join(parts)
    ascii_length = sum(character.isascii() for character in text)
    return ascii_length // 4 + len(text) - ascii_length
