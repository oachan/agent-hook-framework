"""Replace personal data that follows a pattern. Names, addresses, and other free text are not recognized."""

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any


def _luhn(text: str) -> bool:
    digits = [int(character) for character in reversed(text) if character.isdigit()]
    return sum(digit if index % 2 == 0 else sum(divmod(digit * 2, 10)) for index, digit in enumerate(digits)) % 10 == 0


def _taiwan_id(text: str) -> bool:
    code = "ABCDEFGHJKLMNPQRSTUVXYWZIO".index(text[0].upper()) + 10
    digits = [code // 10, code % 10, *map(int, text[1:])]
    return sum(digit * weight for digit, weight in zip(digits, (1, 9, 8, 7, 6, 5, 4, 3, 2, 1, 1))) % 10 == 0


# Letters and digits around a match are excluded explicitly: \b treats a Chinese character as part of the word.
# The end of an escape such as \n or \u8a71 is a boundary too, for JSON inside other text.
_ESCAPED = r"(?<=\\[nrtbf])|(?<=\\u[0-9a-fA-F]{4})"
_START, _END = rf"(?:(?<![A-Za-z0-9])|{_ESCAPED})", r"(?![A-Za-z0-9])"
KINDS: dict[str, tuple[re.Pattern[str], Callable[[str], bool] | None]] = {
    "email": (
        re.compile(rf"(?:(?<![A-Za-z0-9._%+\\-])|{_ESCAPED})[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{{2,}}"), None,
    ),
    "credit_card": (
        re.compile(_START + r"(?:[2-6]\d{3}(?:[ -]?\d{4}){3}|3[47]\d{2}[ -]?\d{6}[ -]?\d{5})" + _END), _luhn,
    ),
    "tw_id": (re.compile(_START + r"[A-Za-z][1289]\d{8}" + _END), _taiwan_id),
    "tw_mobile": (re.compile(_START + r"(?:\+?886[ -]?9|09)\d{2}[ -]?\d{3}[ -]?\d{3}" + _END), None),
}
DEFAULT_KINDS = tuple(KINDS)

_SIGNED = {"thinking", "redacted_thinking", "reasoning", "reasoning_content"}
_MEDIA = {"image", "image_url", "audio", "input_audio", "video", "file"}
_MEDIA_DATA = {"data", "base64", "url", "image_url", "file_data", "file_id"}
_FIXED = {"type", "id", "call_id", "tool_use_id", "tool_call_id", "signature", "cache_control"}
_CALLS = {"tool_use", "server_tool_use", "tool_call", "server_tool_call", "function_call"}  # Their name is a tool.
_PROTOCOL_KEY = re.compile(r"(?:^|_)(?:ids?|signatures?)_*$")


def check_settings(kinds: Sequence[str], patterns: Mapping[str, str]) -> None:
    """Reject settings that would leave data unprotected without notice."""
    if isinstance(kinds, str) or not all(isinstance(kind, str) for kind in kinds):
        raise ValueError("kinds must be a list of names")
    if unknown := sorted(set(kinds) - set(KINDS)):
        raise ValueError(f"Unknown kinds: {', '.join(unknown)}; choose from {', '.join(KINDS)}")
    if not kinds and not patterns:
        raise ValueError("Choose at least one kind or pattern")
    for name, pattern in patterns.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in KINDS:
            raise ValueError(f"Pattern name {name!r} must be new, lowercase, and use letters, digits, or _")
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Pattern {name!r} is not valid: {exc}") from exc
        if compiled.search("") or any(compiled.search(_label(label)) for label in (*KINDS, *patterns)):
            raise ValueError(f"Pattern {name!r} matches empty text or a replacement label")


def redact(value: Any, kinds: Sequence[str] = DEFAULT_KINDS, patterns: Mapping[str, str] | None = None) -> Any:
    """Return a copy of plain data with every match replaced by a label such as ``[REDACTED_EMAIL]``.

    A whole number is checked by its digits, also as a float such as ``4111111111111111.0``, and becomes the label.
    Dictionary keys are covered, and stay distinct. Text that is JSON is treated as the data it holds, and written
    again only when something was replaced. Repeated keys in it are all checked, and then numbered.
    """
    if isinstance(value, str):
        if value.lstrip()[:1] in ("{", "[", '"'):
            try:
                data = json.loads(value, object_pairs_hook=_keep_repeated)
                changed = redact(data, kinds, patterns)
                return value if changed == data else json.dumps(changed, ensure_ascii=False)
            except (ValueError, RecursionError):
                pass  # Not JSON, or nested too deeply: check it as text.
        return _cover(value, _spans(value, kinds, patterns))
    if type(value) is int or type(value) is float and math.isfinite(value) and value.is_integer():
        if abs(value) >= 10**100:
            return value  # Longer than any supported format, and Python limits how long a number it writes out.
        text = str(int(value))
        changed = redact(text, kinds, patterns)
        return value if changed == text else changed
    if isinstance(value, (list, tuple)):
        return [redact(item, kinds, patterns) for item in value]
    if isinstance(value, dict):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            name = redact(key, kinds, patterns) if isinstance(key, (str, int)) else key
            if name != key:
                base, count = name, 1
                while name in result or name in value:
                    count += 1
                    name = f"{base}#{count}"
            result[name] = redact(item, kinds, patterns)
        return result
    return value


def redact_content(content: Any, kinds: Sequence[str] = DEFAULT_KINDS, patterns: Mapping[str, str] | None = None) -> Any:
    """Redact message content: text, or a list of blocks.

    Signed reasoning, media data, and identifiers pass through, because a provider rejects them when they change.
    Personal data inside an image, a recording, or an attached file is therefore not covered.
    """
    if not isinstance(content, list):
        return redact(content, kinds, patterns)
    result: list[Any] = []
    run: list[Any] = []  # Consecutive text blocks. A model reads them as one text.
    for block in content:
        text = _text(block)
        if text is None or _is_json(text):
            result += _redact_run(run, kinds, patterns)
            run = []
            result.append(_block(block, kinds, patterns) if isinstance(block, dict) else redact(block, kinds, patterns))
        else:
            run.append(block)
    return result + _redact_run(run, kinds, patterns)


def redact_message(
    message: Mapping[str, Any], kinds: Sequence[str] = DEFAULT_KINDS, patterns: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return the fields of a message that may hold personal data, redacted.

    Uses ``content``, ``name``, ``additional_kwargs``, and the ``args`` in ``tool_calls`` and ``invalid_tool_calls``,
    where present. Identifiers that pair a call with its result stay the same everywhere. An author name with personal data is removed, since providers accept only plain names.
    """
    changed: dict[str, Any] = {"content": redact_content(message.get("content"), kinds, patterns)}
    if message.get("name") and redact(message["name"], kinds, patterns) != message["name"]:
        changed["name"] = None
    if message.get("additional_kwargs"):
        changed["additional_kwargs"] = {
            key: _raw_call(item, kinds, patterns) if key in ("tool_calls", "function_call")
            else item if _PROTOCOL_KEY.search(key) else redact(item, kinds, patterns)
            for key, item in message["additional_kwargs"].items()
        }
    for field in ("tool_calls", "invalid_tool_calls"):
        if message.get(field):
            changed[field] = [{**call, "args": redact(call["args"], kinds, patterns)} for call in message[field]]
    return changed


def _block(block: dict[str, Any], kinds: Sequence[str], patterns: Mapping[str, str] | None) -> dict[str, Any]:
    if block.get("type") in _SIGNED:
        return block
    media, call = block.get("type") in _MEDIA, block.get("type") in _CALLS
    result = {}
    for key, item in block.items():
        if key in _FIXED or call and key == "name" or media and key in _MEDIA_DATA and isinstance(item, str):
            result[key] = item
        elif key == "content":  # Blocks inside a tool result.
            result[key] = redact_content(item, kinds, patterns)
        elif media and isinstance(item, dict):
            result[key] = _block({**item, "type": block["type"]}, kinds, patterns)
            if "type" not in item:
                del result[key]["type"]
            else:
                result[key]["type"] = item["type"]
        else:
            result[key] = redact(item, kinds, patterns)
    return result


def _raw_call(call: Any, kinds: Sequence[str], patterns: Mapping[str, str] | None) -> Any:
    """Redact the arguments of tool calls in the provider's own form: a list, one call, or its ``function`` part."""
    if isinstance(call, list):
        return [_raw_call(item, kinds, patterns) for item in call]
    if not isinstance(call, dict):
        return redact(call, kinds, patterns)
    return {
        key: item if key in _FIXED or key in ("name", "index")
        else _raw_call(item, kinds, patterns) if key == "function" else redact(item, kinds, patterns)
        for key, item in call.items()
    }


def _text(block: Any) -> str | None:
    if isinstance(block, dict):
        block = block.get("text") if block.get("type") == "text" else None
    return block if isinstance(block, str) else None


def _is_json(text: str) -> bool:
    if text.lstrip()[:1] not in ("{", "[", '"'):
        return False
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def _redact_run(run: list[Any], kinds: Sequence[str], patterns: Mapping[str, str] | None) -> list[Any]:
    """Redact consecutive text blocks. They stay separate unless a match, or JSON, is split between them."""
    texts = [_text(block) or "" for block in run]
    whole = "".join(texts)
    blocks = [_block(block, kinds, patterns) if isinstance(block, dict) else redact(block, kinds, patterns) for block in run]
    if len(run) > 1 and _is_json(whole):
        changed = redact(whole, kinds, patterns)
        return blocks if changed == whole else [_merge(blocks, changed)]
    # Matches in the whole text count, and so do those that are visible only in one block.
    spans, edges = _spans(whole, kinds, patterns), [0]
    for text in texts:
        spans += [(start + edges[-1], end + edges[-1], name) for start, end, name in _spans(text, kinds, patterns)]
        edges.append(edges[-1] + len(text))
    if any(start < edge < end for start, end, _ in spans for edge in edges):
        return [_merge(blocks, _cover(whole, spans))]
    return blocks


def _merge(blocks: list[Any], text: str) -> dict[str, Any]:
    merged = {"type": "text"}
    for block in blocks:
        merged.update(block if isinstance(block, dict) else {})
    return {**merged, "text": text}


def _keep_repeated(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Python keeps only the last of several equal keys, but a model reads them all."""
    result: dict[str, Any] = {}
    names = {key for key, _ in pairs}
    for key, item in pairs:
        name, count = key, 1
        while name in result:
            count += 1
            name = f"{key}#{count}" if f"{key}#{count}" not in names else name
        result[name] = item
    return result


def _spans(text: str, kinds: Sequence[str], patterns: Mapping[str, str] | None) -> list[tuple[int, int, str]]:
    """Find every match as (start, end, name). Matches may overlap."""
    spans = []
    for kind in kinds:
        expression, valid = KINDS[kind]
        position = 0
        while match := expression.search(text, position):
            if valid is None:
                position = match.end()
            else:
                # Another number may stand right before a card number, so look for overlapping candidates too.
                position = match.start() + 1
                if not valid(match[0]):
                    continue
            spans.append((match.start(), match.end(), kind))
    for name, pattern in (patterns or {}).items():
        spans += [(match.start(), match.end(), name) for match in re.finditer(pattern, text) if match[0]]
    return spans


def _cover(text: str, spans: list[tuple[int, int, str]]) -> str:
    """Replace the matches. Those that overlap become one label, named after the first and longest."""
    joined: list[tuple[int, int, str]] = []
    for start, end, name in sorted(spans, key=lambda span: (span[0], -span[1])):
        if joined and start < joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end), joined[-1][2])
        else:
            joined.append((start, end, name))
    parts, position = [], 0
    for start, end, name in joined:
        parts += [text[position:start], _label(name)]
        position = end
    return "".join([*parts, text[position:]])


def _label(name: str) -> str:
    return f"[REDACTED_{name.upper()}]"
