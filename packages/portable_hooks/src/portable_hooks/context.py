"""Choose old tool results to leave out of a request, once the conversation grows long."""

import json
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from .redaction import CALLS, MEDIA, SIGNED, holds_blocks

CLEARED = "[cleared]"
_TEXT = {"text", "text-plain", "input_text", "output_text"}
# Calls that the platform runs are in ``tool_calls`` and counted there. Those that the provider runs are only blocks.
_NOT_COUNTED = MEDIA | SIGNED | (CALLS - {"server_tool_use", "server_tool_call"}) | {
    "input_image", "input_file", "input_video", "output_audio", "image_generation_call", "computer_screenshot", "media",
}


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
    so calls and results stay paired. The newest ``keep`` results are left alone, and so is every result that does not
    belong to exactly one call: its ID is missing, unknown, or used twice in the same turn.
    """
    if estimate_tokens(messages) <= trigger_tokens:
        return []
    results = [index for index, message in enumerate(messages) if message["role"] == "tool"]
    old = results[:-keep] if keep else results
    chosen, names = set(old), {}
    found: dict[int, tuple[int, str]] = {}  # The turn and call ID of each result.
    turn = 0
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            # A later reply may use the same call IDs again, so results belong to the latest reply only.
            turn += 1
            calls = [(call.get("id"), call.get("name")) for call in message.get("tool_calls") or ()]
            ids = [call_id for call_id, _ in calls]
            names.update({(turn, call_id): name for call_id, name in calls if isinstance(call_id, str) and ids.count(call_id) == 1})
        elif message["role"] == "tool" and isinstance(call_id := message.get("tool_call_id"), str) and call_id.strip():
            found[index] = (turn, call_id)
    uses = Counter(found.values())
    return [
        index for index, pair in found.items()
        if index in chosen and uses[pair] == 1 and names.get(pair) and names[pair] not in exclude
    ]


def estimate_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Estimate from text and tool arguments: four ASCII characters, or one other character, count as a token.

    Structured blocks count with their JSON. Real tokenizers differ, and images, files, reasoning, the system prompt,
    and tool definitions are not included.
    """
    parts = []
    for message in messages:
        parts += _counted(message.get("content"))
        parts += [_json(call["args"]) for call in message.get("tool_calls") or ()]
    text = "".join(parts)
    ascii_length = sum(character.isascii() for character in text)
    return ascii_length // 4 + len(text) - ascii_length


def _counted(content: Any) -> list[str]:
    """Return the text to count in message content. The type of a block decides, since any block may have ``text``."""
    if content is None:
        return []
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [text for block in content for text in _counted(block)]
    kind = content.get("type") if isinstance(content, dict) else None
    if isinstance(kind, str):
        if kind in _NOT_COUNTED:
            return []
        if kind in _TEXT and isinstance(content.get("text"), str):
            return [content["text"]]
        if kind == "text-plain":
            return []  # A text file, by its data or address.
        if kind == "non_standard":  # Where LangChain keeps a provider's own block.
            return _counted(content.get("value"))
        source = content.get("source")
        if kind == "document" and isinstance(source, dict):
            # Its text is in one of these fields. Otherwise it is a file, by its data or address.
            field = {"text": "data", "content": "content"}.get(str(source.get("type")))
            return _counted([content.get("title"), content.get("context"), source.get(field)])
        if holds_blocks(kind) and isinstance(content.get("content"), list):  # A tool result inside a message may hold images too.
            rest = {key: item for key, item in content.items() if key != "content"}
            return [_json(rest), *_counted(content["content"])]
    return [_json(content)]


def _json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):  # Keys that JSON does not allow, or data that contains itself.
        return str(value)
