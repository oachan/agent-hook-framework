"""Replace personal data that follows a pattern. Names, addresses, and other free text are not recognized."""

import json
import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any


def _luhn(text: str) -> bool:
    digits = [int(character) for character in reversed(text) if character.isdigit()]
    return sum(digit if index % 2 == 0 else sum(divmod(digit * 2, 10)) for index, digit in enumerate(digits)) % 10 == 0


def _taiwan_id(text: str) -> bool:
    code = "ABCDEFGHJKLMNPQRSTUVXYWZIO".index(text[0].upper()) + 10
    digits = [code // 10, code % 10, *map(int, text[1:])]
    return sum(digit * weight for digit, weight in zip(digits, (1, 9, 8, 7, 6, 5, 4, 3, 2, 1, 1))) % 10 == 0


# Letters and digits around a match are excluded explicitly: \b treats a Chinese character as part of the word.
# The end of an escape such as \n, \xa0, or \u8a71 is a boundary too, for JSON and Python objects written as text.
_ESCAPED = r"(?<=\\[nrtbf])|(?<=\\x[0-9a-fA-F]{2})|(?<=\\u[0-9a-fA-F]{4})|(?<=\\U[0-9a-fA-F]{8})"
# Any other backslash is only a character, as in DOMAIN\user or DOMAIN\u1234@example.com.
_BACKSLASH = r"(?<=\\)(?!(?:[nrtbf]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8})(?!@))"
_START, _END = rf"(?:(?<![A-Za-z0-9])|{_ESCAPED})", r"(?![A-Za-z0-9])"
KINDS: dict[str, tuple[re.Pattern[str], Callable[[str], bool] | None]] = {
    "email": (
        re.compile(rf"(?:(?<![A-Za-z0-9._%+\\-])|{_ESCAPED}|{_BACKSLASH})[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{{2,}}"), None,
    ),
    "credit_card": (
        re.compile(_START + r"(?:[2-6]\d{3}(?:[ -]?\d{4}){3}|3[47]\d{2}[ -]?\d{6}[ -]?\d{5})" + _END), _luhn,
    ),
    "tw_id": (re.compile(_START + r"[A-Za-z][1289]\d{8}" + _END), _taiwan_id),
    "tw_mobile": (re.compile(_START + r"(?:\+?886[ -]?9|09)\d{2}[ -]?\d{3}[ -]?\d{3}" + _END), None),
}
DEFAULT_KINDS = tuple(KINDS)

SIGNED = {"thinking", "redacted_thinking", "reasoning", "reasoning_content"}
MEDIA = {"image", "image_url", "audio", "input_audio", "video", "file"}
_MEDIA_DATA = {"data", "base64", "url", "image_url", "file_data", "file_id"}
FIXED = {"type", "id", "call_id", "tool_use_id", "tool_call_id", "signature"}
_FIELDS = FIXED | MEDIA | _MEDIA_DATA | {"cache_control", "text", "content", "extras", "name", "input", "output"}  # Never renamed.
CALLS = {"tool_use", "server_tool_use", "tool_call", "server_tool_call", "function_call"}  # Their name is a tool.
# The types that providers and LangChain define. Any other block is plain data, such as a record of a "phone_call",
# where a field like ``signature`` or ``id`` has no meaning to a provider.
_TEXTS = {"text", "input_text", "output_text"}
_RESULTS = {
    "tool_result", "server_tool_result", "mcp_tool_result", "web_search_tool_result", "web_fetch_tool_result",
    "code_execution_tool_result", "bash_code_execution_tool_result", "text_editor_code_execution_tool_result",
    "tool_search_tool_result", "function_call_output", "custom_tool_call_output", "computer_call_output",
    "local_shell_call_output", "shell_call_output", "apply_patch_call_output",
}
_WITHOUT_IDS = {"document", "search_result"}  # Also natural names for plain records.
_PROTOCOL = _TEXTS | _RESULTS | _WITHOUT_IDS | MEDIA | CALLS | {
    "text-plain", "refusal", "non_standard", "input_image", "input_file", "input_video", "output_audio", "mcp_tool_use",
    "invalid_tool_call", "custom_tool_call", "web_search_call", "file_search_call", "computer_call", "mcp_call",
    "code_interpreter_call", "image_generation_call", "local_shell_call", "shell_call", "apply_patch_call",
    "tool_search_call", "computer_screenshot",
}
_OPAQUE = re.compile(r"[A-Za-z0-9+/=_.:-]{32,}")  # A provider's signature, unlike a name or an address.
# In valid JSON: a string, with the colon after a key, a bracket, or a number.
_JSON_TOKEN = re.compile(r'("(?:[^"\\]|\\.)*")(\s*:)?|[{}]|-?\d[\d.eE+-]*')
_LABEL = re.compile(r".*\[REDACTED_[A-Z0-9_]+\].*?(?=#\d+$|$)", re.DOTALL)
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
    again only when something was replaced. Repeated keys in it are all checked, and then numbered. Text blocks in a
    list are checked as the one text that a model reads.
    """
    if isinstance(value, str):
        if value.lstrip()[:1] in ("{", "[", '"'):
            try:
                data = _read_json(value)
                changed = redact(data, kinds, patterns)
                start, end = len(value) - len(value.lstrip()), len(value.rstrip())
                return value if changed == data else value[:start] + _write_json(changed) + value[end:]
            except (ValueError, RecursionError):
                pass  # Not JSON, or nested too deeply: check it as text.
        labels = [(start, end, _label(name)) for start, end, name in _join(_spans(value, kinds, patterns))]
        return _replace(value, labels, 0, len(value))
    if type(value) is int or isinstance(value, float) and math.isfinite(value) and value.is_integer():
        if abs(value) >= 10**100:
            return value  # Longer than any supported format, and Python limits how long a number it writes out.
        text = str(int(value))
        changed = redact(text, kinds, patterns)
        return value if changed == text else changed
    if isinstance(value, (list, tuple)):
        if any(isinstance(item, dict) and _text(item) is not None for item in value):
            return _redact_blocks(value, redact, kinds, patterns)
        return [redact(item, kinds, patterns) for item in value]
    if isinstance(value, (set, frozenset)):
        return [redact(item, kinds, patterns) for item in value]
    if isinstance(value, dict):
        names = _names(value, kinds, patterns)
        return {names[key]: redact(item, kinds, patterns) for key, item in value.items()}
    return value


def _names(value: Mapping[Any, Any], kinds: Sequence[str], patterns: Mapping[str, str] | None) -> dict[Any, Any]:
    """Return the redacted name of every key. Names stay distinct."""
    names: dict[Any, Any] = {}
    taken, counts = set(value), {}
    for key in value:
        name = redact(key, kinds, patterns) if isinstance(key, (str, int, float)) else key
        if name != key:
            base = name
            while name in taken:
                counts[base] = counts.get(base, 1) + 1
                name = f"{base}#{counts[base]}"
            taken.add(name)
        names[key] = name
    return names


def redact_content(content: Any, kinds: Sequence[str] = DEFAULT_KINDS, patterns: Mapping[str, str] | None = None) -> Any:
    """Redact message content: text, or a list of blocks.

    Signed reasoning, media data, and identifiers pass through, because a provider rejects them when they change.
    Personal data inside an image, a recording, or an attached file is therefore not covered.
    """
    if not isinstance(content, list):
        return redact(content, kinds, patterns)
    return _redact_blocks(content, _block, kinds, patterns)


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
            key: redact_raw_calls(item, kinds, patterns) if key in ("tool_calls", "function_call")
            else item if _PROTOCOL_KEY.search(key) else redact(item, kinds, patterns)
            for key, item in message["additional_kwargs"].items()
        }
    for field in ("tool_calls", "invalid_tool_calls"):
        if message.get(field):
            changed[field] = [{**call, "args": redact(call["args"], kinds, patterns)} for call in message[field]]
    return changed


def holds_blocks(kind: Any) -> bool:
    """Whether the ``content`` list of a block of this type holds more blocks. In other data it is only a field."""
    return isinstance(kind, str) and kind in _RESULTS | _WITHOUT_IDS


def _fixed(key: Any, item: Any) -> bool:
    """Whether a provider rejects a changed value: an identifier that pairs messages, or a signature."""
    if key == "signature":
        return isinstance(item, str) and _OPAQUE.fullmatch(item) is not None
    return key in FIXED and not isinstance(item, (dict, list, tuple, set, frozenset))


def _block(block: Any, kinds: Sequence[str], patterns: Mapping[str, str] | None) -> Any:
    kind = block.get("type") if isinstance(block, dict) else None
    if not isinstance(kind, str):
        return redact(block, kinds, patterns)
    if kind in SIGNED:
        return block
    if kind not in _PROTOCOL:
        return redact(block, kinds, patterns)
    media, call, with_ids = kind in MEDIA, kind in CALLS, kind not in _WITHOUT_IDS
    result = {}
    for key, item in block.items():
        kept = key == "type" or with_ids and _fixed(key, item) or call and key == "name"
        if kept or media and key in _MEDIA_DATA and isinstance(item, str):
            result[key] = item
        elif key == "content" and holds_blocks(kind):
            result[key] = redact_content(item, kinds, patterns)
        elif key == "extras" and isinstance(item, dict):  # Where LangChain keeps a provider's own fields.
            names = _names(item, kinds, patterns)
            result[key] = {
                name if name in FIXED else names[name]: value if with_ids and _fixed(name, value) else redact(value, kinds, patterns)
                for name, value in item.items()
            }
        elif media and key in MEDIA | {"source"} and isinstance(item, dict):
            result[key] = _block({**item, "type": kind}, kinds, patterns)
            if "type" not in item:
                del result[key]["type"]
            else:
                result[key]["type"] = redact(item["type"], kinds, patterns)
        else:
            result[key] = redact(item, kinds, patterns)
    names = _names(result, kinds, patterns)
    return {key if key in _FIELDS else names[key]: item for key, item in result.items()}


def redact_raw_calls(call: Any, kinds: Sequence[str], patterns: Mapping[str, str] | None) -> Any:
    """Redact the arguments of tool calls in the provider's own form: a list, one call, or its ``function`` part."""
    if isinstance(call, list):
        return [redact_raw_calls(item, kinds, patterns) for item in call]
    if not isinstance(call, dict):
        return redact(call, kinds, patterns)
    return {
        key: item if key in FIXED or key in ("name", "index")
        else redact_raw_calls(item, kinds, patterns) if key == "function" else redact(item, kinds, patterns)
        for key, item in call.items()
    }


def _text(block: Any, in_content: bool = False) -> str | None:
    """Return the text of a text block. In plain data only ``type: text`` counts, since records may look like the rest."""
    if isinstance(block, dict):
        known = block.get("type") == "text" or in_content and (
            block.get("type") in ("input_text", "output_text") or block.keys() == {"text"}  # Bedrock gives no type.
        )
        block = block.get("text") if known else None
    return block if isinstance(block, str) else None


def _is_json(text: str) -> bool:
    if text.lstrip()[:1] not in ("{", "[", '"'):
        return False
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def _redact_blocks(
    blocks: Sequence[Any], redact_one: Callable[..., Any], kinds: Sequence[str], patterns: Mapping[str, str] | None,
) -> list[Any]:
    """Redact each block with ``redact_one``, but the text of consecutive text blocks as one text."""
    result: list[Any] = []
    run: list[Any] = []
    for block in blocks:
        if _text(block, redact_one is _block) is None:
            result += _redact_run(run, redact_one, kinds, patterns)
            run = []
            result.append(redact_one(block, kinds, patterns))
        else:
            run.append(block)
    return result + _redact_run(run, redact_one, kinds, patterns)


def _redact_run(
    run: list[Any], redact_one: Callable[..., Any], kinds: Sequence[str], patterns: Mapping[str, str] | None,
) -> list[Any]:
    """Redact consecutive text blocks. Only those that share a match, or together form JSON, are merged."""
    blocks = [redact_one(block, kinds, patterns) for block in run]
    if len(run) < 2:
        return blocks
    texts = [_text(block, redact_one is _block) or "" for block in run]
    whole = "".join(texts)
    if _is_json(whole):
        changed = redact(whole, kinds, patterns)
        return blocks if changed == whole else [_merge(blocks, changed)]
    # Matches that are visible in one block alone count too, and so do those in the data of a block that is JSON.
    spans, values, edges = _spans(whole, kinds, patterns), [], [0]
    for text, block in zip(texts, blocks):
        start = edges[-1]
        if _is_json(text):
            changes, alone = _json_changes(text, kinds, patterns), _text(block, redact_one is _block) or ""
            if not _same_json(_replace(text, changes, 0, len(text)), alone):
                # Its data holds split text itself, which was joined there. Matches in the block are covered by that.
                changes = [(0, len(text), alone)]
                end = start + len(text)
                spans = [span for span in spans if not (start <= span[0] and span[1] <= end)]
            values += [(start + first, start + last, new) for first, last, new in changes]
        else:
            spans += [(start + first, start + last, name) for first, last, name in _spans(text, kinds, patterns)]
        edges.append(start + len(text))
    replacements = _replacements(whole, spans, values)
    starts = [start for start, _, _ in replacements]
    result, first = [], 0
    for last, edge in enumerate(edges[1:]):
        before = bisect_left(starts, edge) - 1
        if last + 1 < len(run) and before >= 0 and replacements[before][1] > edge:
            continue
        inside = replacements[bisect_left(starts, edges[first]):bisect_left(starts, edge)]
        text = _replace(whole, inside, edges[first], edge)
        if last > first:
            result.append(_merge(blocks[first:last + 1], text))
        else:
            result.append({**blocks[last], "text": text} if isinstance(blocks[last], dict) else text)
        first = last + 1
    return result


def _json_changes(text: str, kinds: Sequence[str], patterns: Mapping[str, str] | None) -> list[tuple[int, int, str]]:
    """Find the strings and numbers to replace in valid JSON. Keys stay distinct in their object, as in ``redact``."""
    changes = []
    objects: list[list[re.Match[str]]] = []  # The keys of each object that is open.
    for token in _JSON_TOKEN.finditer(text):
        if token[0] == "{":
            objects.append([])
        elif token[0] == "}":
            keys = objects.pop()
            distinct = _keep_repeated([(json.loads(key[1]), None) for key in keys])
            names = _names(distinct, kinds, patterns)
            changes += [(*key.span(1), _write_json(names[name])) for key, name in zip(keys, distinct) if names[name] != name]
        elif token[2]:
            objects[-1].append(token)
        else:
            data = json.loads(token[0], parse_float=_Float)
            if (changed := redact(data, kinds, patterns)) != data:
                changes.append((*token.span(), _write_json(changed)))
    return sorted(changes)


def _same_json(text: str, other: str) -> bool:
    try:
        return _read_json(text) == _read_json(other)
    except (ValueError, RecursionError):  # Nested too deeply: the block was checked as text, and its values one by one.
        return True


def _read_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_keep_repeated, parse_float=_Float)


def _replacements(
    whole: str, spans: list[tuple[int, int, str]], values: list[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    """Combine matches in the text with values that were redacted as data. A value wins when it hides the match too."""
    joined = _join(spans)
    starts, ends = [start for start, _, _ in joined], [end for _, end, _ in joined]
    kept, hidden, wider = [], set(), []
    for start, end, text in values:
        touching = joined[bisect_right(ends, start):bisect_left(starts, end)]
        if all(start <= first and last <= end and whole[first:last] not in text for first, last, _ in touching):
            hidden.update(touching)
            kept.append((start, end, text))
        else:
            wider.append((start, end, touching[0][2]))
    labels = _join([span for span in joined if span not in hidden] + wider)
    return sorted(kept + [(start, end, _label(name)) for start, end, name in labels])


def _merge(blocks: list[Any], text: str) -> dict[str, Any]:
    fields = [block if isinstance(block, dict) else {"type": "text"} for block in blocks]
    return {**_merge_fields(fields), "text": text}


def _merge_fields(blocks: list[dict[str, Any]]) -> dict[str, Any]:
    """The last value of a field counts, but lists are joined, and no entry whose key was redacted is lost."""
    merged: dict[str, Any] = {}
    counts: dict[str, int] = {}
    taken = {key for block in blocks for key in block}
    for block in blocks:
        for key, item in block.items():
            old = merged.get(key)
            if key in merged and isinstance(key, str) and (label := _LABEL.match(key)):
                base = label[0]
                while key in taken:
                    counts[base] = counts.get(base, 1) + 1
                    key = f"{base}#{counts[base]}"
                taken.add(key)
            elif isinstance(item, list) and isinstance(old, list):  # Such as citations.
                item = old + item
            elif key == "extras" and isinstance(item, dict) and isinstance(old, dict):
                item = _merge_fields([old, item])
            elif item is None and key in merged:
                continue
            merged[key] = item
    return merged


class _Float(float):
    """A number in JSON that is written again exactly as it was."""

    def __new__(cls, text: str) -> "_Float":
        number = super().__new__(cls, text)
        number.text = text
        return number


def _write_json(value: Any) -> str:
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_write_json(key)}: {_write_json(item)}" for key, item in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(_write_json, value)) + "]"
    if isinstance(value, _Float):
        return value.text
    text = json.dumps(value, ensure_ascii=False)
    try:
        text.encode()
    except UnicodeEncodeError:  # Half of an emoji can only be written as an escape.
        return json.dumps(value)
    return text


def _keep_repeated(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Python keeps only the last of several equal keys, but a model reads them all."""
    result: dict[str, Any] = {}
    names = {key for key, _ in pairs}
    counts: dict[str, int] = {}
    for key, item in pairs:
        name = key
        while name in result or name != key and name in names:
            counts[key] = counts.get(key, 1) + 1
            name = f"{key}#{counts[key]}"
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


def _join(spans: Iterable[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Sort the matches. Those that overlap become one, named after the first and longest."""
    joined: list[tuple[int, int, str]] = []
    for start, end, name in sorted(spans, key=lambda span: (span[0], -span[1], span[2])):
        if joined and start < joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end), joined[-1][2])
        else:
            joined.append((start, end, name))
    return joined


def _replace(text: str, replacements: Sequence[tuple[int, int, str]], position: int, stop: int) -> str:
    """Return the text from position to stop with the replacements, which are sorted and do not overlap."""
    parts = []
    for start, end, new in replacements:
        parts += [text[position:start], new]
        position = end
    return "".join([*parts, text[position:stop]])


def _label(name: str) -> str:
    return f"[REDACTED_{name.upper()}]"
