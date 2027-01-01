"""Replace personal data that follows a pattern. Names, addresses, and other free text are not recognized."""

import base64
import json
import math
import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from functools import partial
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
CALLS = {"tool_use", "server_tool_use", "tool_call", "server_tool_call", "function_call"}  # Their name is a tool.
RESULTS = {"tool_result", "search_result"}  # Their content is a list of blocks.
FIXED = {"type", "id", "call_id", "tool_use_id", "tool_call_id", "signature"}
_MEDIA_DATA = {"data", "base64", "url", "image_url", "file_data", "file_id"}
# Never renamed.
_FIELDS = FIXED | MEDIA | _MEDIA_DATA | {"cache_control", "text", "content", "extras", "name", "input", "output"}
_PAIRING = {"tool_use_id", "tool_call_id", "call_id"}  # Where a result names its call.
# The names that providers and LangChain give to blocks. Any other type in a tool result is data.
_TYPES = SIGNED | MEDIA | CALLS | RESULTS | {
    "text", "input_text", "output_text", "input_image", "input_file", "document", "json", "base64", "url", "content", "non_standard",
}
_URL = re.compile(r"(?:https?|gs|s3)://\S+")
_FILE_ID = re.compile(r"file[-_](?=[\w-]*[A-Za-z])[\w-]{16,}")
_BASE64 = re.compile(r"(?:data:[^,\s]*;base64,)?((?:[A-Za-z0-9+/_-]{60,}\r?\n)*[A-Za-z0-9+/_-]*={0,2})\s*")
# The files that a model can read: PNG, JPEG, GIF, TIFF, PDF, new and old Office, WebP and WAV, MP4 and HEIC, Ogg, FLAC, MP3, and WebM.
# Each shows more than its first bytes, which text may have too.
_FILE = re.compile(
    rb"\x89PNG\r\n\x1a\n.{4}IHDR|\xff\xd8\xff.*\xff\xd9|GIF8[79]a.*;\Z|%PDF-.*%%EOF|PK\x03\x04.*PK\x05\x06|RIFF.{4}WAVE|RIFF.{4}WEBP"
    rb"|II\*\0\x08\0\0\0|MM\0\*\0\0\0\x08|\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
    rb"|\0\0.{2}ftyp|OggS\0\x02|fLaC\0\0\0\x22|ID3[\x02-\x04]\0\0[\0-\x7f]{4}|\x1aE\xdf\xa3.{0,60}(?:webm|matroska)",
    re.DOTALL,
)
_MODEL = {"assistant", "ai", "AIMessageChunk"}
# In a reply: what the provider needs back as it was, and what the model wrote as data for a tool.
_PROVIDER_KEY = re.compile(r"(?:^|_)(?:ids?|signatures?)$|(?:Id|Signature)$|^encrypted_")
_ARGUMENTS = {"input", "args", "arguments", "parameters", "action"}
# In valid JSON: a string, with the colon after a key, a brace, or another plain value.
_JSON_TOKEN = re.compile(r'("(?:[^"\\]++|\\.)*+")(\s*:)?|[{}]|-?\d[\d.eE+-]*|true|false|null|NaN|-?Infinity')
_JSON_ESCAPE = re.compile(r"\\+(?:u[0-9a-fA-F]{4}|.)")  # Also of JSON in JSON.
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
        return _replace(value, _changes(value, kinds, patterns), 0, len(value))
    if type(value) is int or isinstance(value, float) and math.isfinite(value) and value.is_integer():
        if abs(value) >= 10**100:
            return value  # Longer than any supported format, and Python limits how long a number it writes out.
        text = str(int(value))
        changed = redact(text, kinds, patterns)
        if changed != text:
            return changed
    if isinstance(value, float) and patterns and math.isfinite(value):  # Only own patterns may be about decimals.
        text = getattr(value, "text", str(value))
        changed = redact(text, (), patterns)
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


def redact_content(
    content: Any, kinds: Sequence[str] = DEFAULT_KINDS, patterns: Mapping[str, str] | None = None, *,
    from_model: bool = False, ids: Collection[str] = (),
) -> Any:
    """Redact message content: text, or a list of blocks.

    Everything is redacted by default, since a tool may return data that looks like any block. Only files and their
    addresses stay, and the given ``ids`` where a block names the call that it answers.

    ``from_model`` is for replies: their identifiers, signatures, and reasoning came from the provider, which rejects
    them when they change. Whoever knows where the content came from decides this; its form does not.
    """
    if not isinstance(content, list):
        return redact(content, kinds, patterns)
    return _redact_blocks(content, _model_block if from_model else partial(_block, ids=ids), kinds, patterns, in_content=True)


def redact_message(
    message: Mapping[str, Any], kinds: Sequence[str] = DEFAULT_KINDS, patterns: Mapping[str, str] | None = None, *,
    from_model: bool | None = None, call_ids: Collection[str] | None = None,
) -> dict[str, Any]:
    """Return the fields of a message that may hold personal data, redacted.

    Uses ``content``, ``name``, ``additional_kwargs``, and the ``args`` in ``tool_calls`` and ``invalid_tool_calls``,
    where present. An author name with personal data is removed, since providers accept only plain names.

    ``from_model`` tells whether a model wrote it; see ``redact_content``. Without it, ``role`` and ``type`` decide, so
    set it for messages that someone else may have written. Blocks may name the calls in ``call_ids``: give the IDs of
    the model's own calls. Without them, a tool message may name its own ``tool_call_id``, so check where it came from.
    """
    if from_model is None:
        claims = [message[key] for key in ("role", "type") if message.get(key) not in (None, "message")]
        from_model = bool(claims) and all(claim in _MODEL for claim in claims) and not message.get("tool_call_id")
    if call_ids is None:
        own = message.get("tool_call_id")
        call_ids = {own} if isinstance(own, str) and "tool" in (message.get("role"), message.get("type")) else ()
    changed: dict[str, Any] = {
        "content": redact_content(message.get("content"), kinds, patterns, from_model=from_model, ids=call_ids),
    }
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


def _block(
    block: Any, kinds: Sequence[str], patterns: Mapping[str, str] | None, ids: Collection[str] = (),
) -> Any:
    """Redact a block from a tool or a user."""
    kind = block.get("type") if isinstance(block, dict) else None
    if not isinstance(kind, str):
        return redact(block, kinds, patterns)
    media, result = kind in MEDIA, {}
    for key, item in block.items():
        text = item if isinstance(item, str) else ""
        if key == "type" and text in _TYPES or key in _PAIRING and text in ids or media and _is_file(key, text):
            result[key] = item
        elif key == "content" and kind in RESULTS:
            result[key] = redact_content(item, kinds, patterns)
        elif isinstance(item, dict) and (media and key in MEDIA or key == "source" and kind in MEDIA | {"document"}):
            result[key] = _media(item, kind if media else "file", _block, kinds, patterns)
        else:
            result[key] = redact(item, kinds, patterns)
    return _rename(result, kinds, patterns)


def _is_file(key: str, text: str) -> bool:
    """Whether a field of a media block holds a file or its address, and not text that only looks like one."""
    if key == "file_id":
        return bool(_FILE_ID.fullmatch(text))
    if key not in _MEDIA_DATA:
        return False
    if key in ("url", "image_url") and not text.startswith("data:"):
        return bool(_URL.fullmatch(text))
    encoded = _BASE64.fullmatch(text)
    if not encoded or len(encoded[1]) < 24:
        return False
    encoded = re.sub(r"[\r\n=]", "", encoded[1]).translate({ord("-"): "+", ord("_"): "/"})
    try:
        data = base64.b64decode(encoded + "=" * (-len(encoded) % 4))
        if _FILE.match(data):
            return True
        decoded = data.decode()  # A text file. Text that was not encoded gives bytes that no text has.
    except ValueError:
        return False
    decoded = re.sub(r"[\r\n\t]", "", decoded)
    return decoded.isprintable() or all(
        character.isprintable() or unicodedata.category(character) in ("Zs", "Cf") for character in decoded
    )


def _model_block(block: Any, kinds: Sequence[str], patterns: Mapping[str, str] | None) -> Any:
    """Redact a block that a provider sent, or a part of it. What the provider needs back as it was stays."""
    if isinstance(block, list):
        return _redact_blocks(block, _model_block, kinds, patterns, in_content=True)
    if not isinstance(block, dict):
        return redact(block, kinds, patterns)
    kind = block.get("type") if isinstance(block.get("type"), str) else ""
    if kind in SIGNED:
        return block
    media, call, result = kind in MEDIA, kind in CALLS or kind.endswith("_call"), {}
    for key, item in block.items():
        fixed = key == "type" or call and key == "name" or media and key in _MEDIA_DATA
        fixed = fixed or isinstance(key, str) and bool(_PROVIDER_KEY.search(key))
        if fixed and (isinstance(item, str) or isinstance(item, list) and all(isinstance(part, str) for part in item)):
            result[key] = item
        elif media and isinstance(item, dict):
            result[key] = _media(item, kind, _model_block, kinds, patterns)
        else:
            result[key] = (redact if key in _ARGUMENTS else _model_block)(item, kinds, patterns)
    return _rename(result, kinds, patterns)


def _media(
    item: dict[str, Any], kind: str, redact_one: Callable[..., Any], kinds: Sequence[str], patterns: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Redact the part of a media block that holds its data, which may have a type of its own, such as base64."""
    if item.get("type") == "text":
        return redact(item, kinds, patterns)
    result = redact_one({**item, "type": kind}, kinds, patterns)
    if "type" in item:
        return {**result, "type": item["type"] if _known(item["type"]) else redact(item["type"], kinds, patterns)}
    del result["type"]
    return result


def _known(kind: Any) -> bool:
    return isinstance(kind, str) and kind in _TYPES


def _rename(result: dict[Any, Any], kinds: Sequence[str], patterns: Mapping[str, str] | None) -> dict[Any, Any]:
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
    in_content: bool = False,
) -> list[Any]:
    """Redact each block with ``redact_one``, but the text of consecutive text blocks as one text."""
    result: list[Any] = []
    run: list[tuple[Any, str]] = []
    for block in blocks:
        if (text := _text(block, in_content)) is None:
            result += _redact_run(run, redact_one, kinds, patterns, in_content)
            run = []
            result.append(redact_one(block, kinds, patterns))
        else:
            run.append((block, text))
    return result + _redact_run(run, redact_one, kinds, patterns, in_content)


def _redact_run(
    run: list[tuple[Any, str]], redact_one: Callable[..., Any], kinds: Sequence[str], patterns: Mapping[str, str] | None,
    merge: bool,
) -> list[Any]:
    """Redact consecutive text blocks as one text.

    In message content, those that share a match, or a JSON value that changes, become one block. In plain data they are
    records, so all of them stay, and what they share is replaced in the first.
    """
    if len(run) < 2:
        return [redact_one(block, kinds, patterns) for block, _ in run]
    # The other fields of each block. Its text is redacted once below, since text in text may be nested.
    blocks = [redact_one({**block, "text": ""}, kinds, patterns) if isinstance(block, dict) else block for block, _ in run]
    return _redact_texts(blocks, [text for _, text in run], kinds, patterns, merge)


def _redact_texts(
    blocks: list[Any], texts: list[str], kinds: Sequence[str], patterns: Mapping[str, str] | None, merge: bool,
) -> list[Any]:
    """Redact the texts of consecutive blocks, whose other fields are redacted already."""

    def with_text(index: int, text: str) -> Any:
        return {**blocks[index], "text": text} if isinstance(blocks[index], dict) else text

    whole = "".join(texts)
    # Matches that are visible in one block alone count too.
    alone, edges = [], [0]
    for text in texts:
        start = edges[-1]
        if not _is_json(text):
            alone += [(start + first, start + last, name) for first, last, name in _spans(text, kinds, patterns)]
        elif text.lstrip()[0] == '"' and (changed := redact(text, kinds, patterns)) != text:
            alone.append((start, start + len(text), changed))
        edges.append(start + len(text))
    if _is_json(whole) and not _uncovered(alone, _spans(whole, kinds, patterns)):
        changed = redact(whole, kinds, patterns)
        if changed != whole:
            if merge:
                return [_merge(blocks, changed)]
            texts = [changed] + [""] * (len(texts) - 1)
        return [with_text(index, text) for index, text in enumerate(texts)]
    if not merge:
        # A match that ends with its record does not go on in the next one, as in "bob@example.com" and "paid".
        rules = {**{kind: KINDS[kind][0] for kind in kinds}, **{name: re.compile(rule) for name, rule in (patterns or {}).items()}}
        ends = {
            end for start, end, name in alone
            if name in rules and end < len(whole) and (match := rules[name].match(whole[start:end + 100])) and match.end() > end - start
        }
        if ends:  # JSON over several records stays one value.
            parts = _json_parts(whole)
            starts = [start for start, _ in parts]
            ends = {end for end in ends if (part := bisect_left(starts, end) - 1) < 0 or parts[part][1] <= end}
        cuts = [0, *(index for index, edge in enumerate(edges) if edge in ends and index), len(texts)]
        if ends and len(cuts) > 2:
            return [
                item for first, last in zip(cuts, cuts[1:])
                for item in _redact_texts(blocks[first:last], texts[first:last], kinds, patterns, merge)
            ]
    replacements = _changes(whole, kinds, patterns, alone)
    starts = [start for start, _, _ in replacements]
    if not merge:
        result, position = [], 0
        for index, (first, last) in enumerate(zip(edges, edges[1:])):
            inside = replacements[bisect_left(starts, first):bisect_left(starts, last)]
            result.append(with_text(index, _replace(whole, inside, max(first, position), last)))
            position = inside[-1][1] if inside else position
        return result
    result, first = [], 0
    for last, edge in enumerate(edges[1:]):
        before = bisect_left(starts, edge) - 1
        if last + 1 < len(texts) and before >= 0 and replacements[before][1] > edge:
            continue
        inside = replacements[bisect_left(starts, edges[first]):bisect_left(starts, edge)]
        text = _replace(whole, inside, edges[first], edge)
        if last > first:
            result.append(_merge(blocks[first:last + 1], text))
        else:
            result.append(with_text(last, text))
        first = last + 1
    return result


def _changes(
    text: str, kinds: Sequence[str], patterns: Mapping[str, str] | None, alone: Iterable[tuple[int, int, str]] = (),
) -> list[tuple[int, int, str]]:
    """Find what to replace in text that is not JSON as a whole. JSON values inside it are redacted as data."""
    parts, found, names = _json_parts(text), _spans(text, kinds, patterns), {*kinds, *(patterns or {})}
    starts, wide = [start for start, _ in parts], _join(found)
    firsts, lasts = [start for start, _, _ in wide], [end for _, end, _ in wide]
    values = []
    in_parts: dict[int, list[tuple[int, int, str]]] = {}

    def part_of(span: tuple[int, int, str]) -> int | None:
        part = bisect_right(starts, span[0]) - 1
        return part if part >= 0 and span[1] <= parts[part][1] else None

    # Data decides on the matches in it. Those of own patterns may show more, such as a key with its value.
    spans = [span for span in found if part_of(span) is None]
    own: dict[int, set[tuple[int, int, str]]] = {}
    for span in [*found, *alone]:
        if (part := part_of(span)) is not None and span[2] in names and span[2] not in KINDS:
            own.setdefault(part, set()).add(span)
    for span in alone:
        part = part_of(span)
        if span[2] not in names:
            values += [span] if part is None else []
            continue
        near = wide[bisect_right(lasts, span[0]):bisect_left(firsts, span[1])]
        if part is None:
            spans.append(span)
        elif span[2] in KINDS and not any(start <= span[0] and span[1] <= end for start, end, _ in near):  # The whole text shows it less.
            in_parts.setdefault(part, []).extend([span, *(item for item in near if part_of(item) == part)])
    for part, (start, end) in enumerate(parts):
        inside = [(first - start, last - start, name) for first, last, name in in_parts.get(part, ())]
        changes = _json_changes(text[start:end], kinds, patterns, inside)
        if part in own:
            shown = sorted((first - start, last - start, name) for first, last, name in own[part])
            single, crossing = _by_token(text[start:end], shown, changes)
            spans += [(start + first, start + last, name) for first, last, name in crossing]
            if single:
                changes = _json_changes(text[start:end], kinds, patterns, inside + single)
        values += [(start + first, start + last, new) for first, last, new in changes]
    return _replacements(text, spans, values)


def _by_token(
    text: str, matches: list[tuple[int, int, str]], changes: list[tuple[int, int, str]],
) -> tuple[list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    """Split the matches in valid JSON that the changes leave: those in one string or number, and those that go beyond."""
    single, crossing = [], []
    tokens = [token.span(1) if token[1] else token.span() for token in _JSON_TOKEN.finditer(text) if token[0] not in "{}"]
    starts, changed = [start for start, _ in tokens], [start for start, _, _ in changes]
    inside: dict[int, set[str]] = {}  # The matches that each change covers.
    for start, end, _ in matches:
        change = bisect_right(changed, start) - 1
        if change >= 0 and end <= changes[change][1]:
            inside.setdefault(change, set()).add(text[start:end])
    left = {change: _found_in(changes[change][2], shown) for change, shown in inside.items()}
    for start, end, name in matches:
        change = bisect_right(changed, start) - 1
        if change >= 0 and end <= changes[change][1] and text[start:end] not in left[change]:
            continue
        token = bisect_right(starts, start) - 1
        if token < 0 or tokens[token][1] < end:
            crossing.append((start, end, name))
            continue
        first, last = tokens[token]
        if text[first] == '"':  # The quotes stay.
            start, end = max(start, first + 1), min(end, last - 1)
        single += [(start, end, name)] if start < end else []
    return single, crossing


def _json_parts(text: str) -> list[tuple[int, int]]:
    """Find the objects and lists in text that are valid JSON, or the whole text when it is a JSON string."""
    if text.lstrip()[:1] == '"' and _is_json(text):
        return [(0, len(text))]  # One string, which may hold JSON too.
    parts, position, failures = [], 0, 0
    known: dict[int, int | None] = {}  # Where the value ends that starts at a bracket, or None when it is not valid.
    while opening := _OPENING.search(text, position):
        start = opening.start()
        if start not in known and failures < 20:  # The fast way, but each error costs time for all the text before it.
            try:
                known[start] = _DECODER.raw_decode(text, start)[1]
            except (ValueError, RecursionError):
                failures += 1
        if start not in known:
            _scan_json(text, start, known)
        if known[start] is None:
            position = start + 1
        else:
            position = known[start]
            parts.append((start, position))
    return parts


def _scan_json(text: str, position: int, known: dict[int, int | None]) -> None:
    """Read one value, and note for every bracket in it where its value ends. So no bracket has to be read again."""
    opened: list[int] = []
    expected = "value"
    while token := _JSON_SCAN.match(text, position):
        position = token.end()
        string, plain, mark = token.groups()
        if mark in ("{", "[") and expected in ("value", "value or end"):
            opened.append(token.start(3))
            expected = "key or end" if mark == "{" else "value or end"
        elif mark in ("}", "]") and text[opened[-1]] == {"}": "{", "]": "["}[mark] and (
            expected == "comma" or expected.endswith("or end")
        ):
            known[opened.pop()] = position
            if not opened:
                return
            expected = "comma"
        elif (string or plain) and expected in ("value", "value or end"):
            expected = "comma"
        elif string and expected in ("key", "key or end"):
            expected = "colon"
        elif mark == ":" and expected == "colon":
            expected = "value"
        elif mark == "," and expected == "comma":
            expected = "key" if text[opened[-1]] == "{" else "value"
        else:
            break
    known.update(dict.fromkeys(opened))


def _json_changes(
    text: str, kinds: Sequence[str], patterns: Mapping[str, str] | None, inside: Sequence[tuple[int, int, str]] = (),
) -> list[tuple[int, int, str]]:
    """Find the strings and numbers to replace in valid JSON. Keys stay distinct in their object, as in ``redact``.

    ``inside`` are more matches to hide, which the data does not show. A number that holds one is replaced as a whole.
    """
    if inside:
        hidden, inside = [], _join(inside)
        starts, ends = [start for start, _, _ in inside], [end for _, end, _ in inside]
        for token in _JSON_TOKEN.finditer(text):
            matches = inside[bisect_right(ends, token.start()):bisect_left(starts, token.end())]
            if matches and token[1]:
                # A text block may end inside an escape. What is left of the escape stays, so that the JSON is valid.
                escapes = [escape.span() for escape in _JSON_ESCAPE.finditer(text, *token.span(1))]

                def outside(position: int) -> int:
                    index = bisect_left(escapes, (position,)) - 1
                    return max(position, escapes[index][1]) if index >= 0 else position

                for start, end, name in matches:
                    start, end = outside(start), outside(end)
                    hidden += [(start, end, _label(name))] if start < end else []
            elif matches:
                hidden.append((*token.span(), f'"{_label(matches[0][2])}"'))
        written = _replace(text, hidden, 0, len(text))
        if written == text:  # They were all parts of escapes.
            return _json_changes(text, kinds, patterns)
        return [(0, len(text), _replace(written, _json_changes(written, kinds, patterns) or _repeated(written), 0, len(written)))]
    try:
        data = _read_json(text)
        if _has_text_blocks(data):  # Their strings are checked together, so the value is written as a whole.
            changed = redact(data, kinds, patterns)
            return [] if changed == data else [(0, len(text), _write_json(changed))]
    except RecursionError:
        pass
    changes = []
    for keys, distinct in _objects(text):
        names = _names(distinct, kinds, patterns)
        changes += [(*key.span(1), _write_json(names[name])) for key, name in zip(keys, distinct) if names[name] != name]
    for token in _JSON_TOKEN.finditer(text):
        if token[0] not in "{}" and not token[2]:
            data = _read_json(token[0])
            if (changed := redact(data, kinds, patterns)) != data:
                changes.append((*token.span(), _write_json(changed)))
    # Once anything changes, equal keys are numbered too, as in JSON that is the whole text.
    done = {start for start, _, _ in changes}
    return sorted(changes + [change for change in _repeated(text) if change[0] not in done]) if changes else []


def _objects(text: str) -> Iterable[tuple[list[re.Match[str]], dict[str, None]]]:
    """Yield the keys of each object in valid JSON, with the distinct names of equal ones."""
    objects: list[list[re.Match[str]]] = []  # Those that are open.
    for token in _JSON_TOKEN.finditer(text):
        if token[0] == "{":
            objects.append([])
        elif token[0] == "}":
            keys = objects.pop()
            yield keys, _keep_repeated([(json.loads(key[1]), None) for key in keys])
        elif token[2]:
            objects[-1].append(token)


def _repeated(text: str) -> list[tuple[int, int, str]]:
    """Number equal keys in valid JSON."""
    return sorted(
        (*key.span(1), _write_json(name))
        for keys, distinct in _objects(text) for key, name in zip(keys, distinct) if json.loads(key[1]) != name
    )


def _has_text_blocks(data: Any) -> bool:
    if isinstance(data, dict):
        return any(map(_has_text_blocks, data.values()))
    if not isinstance(data, list):
        return False
    return sum(isinstance(item, dict) and _text(item) is not None for item in data) > 0 or any(map(_has_text_blocks, data))


def _read_json(text: str) -> Any:
    return _DECODER.decode(text)


def _replacements(
    whole: str, spans: list[tuple[int, int, str]], values: list[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    """Combine matches in the text with values that were redacted as data. A value wins when it hides the match too."""
    joined = _join(spans)
    starts, ends = [start for start, _, _ in joined], [end for _, end, _ in joined]
    kept, hidden, wider = [], set(), []
    for start, end, text in values:
        touching = joined[bisect_right(ends, start):bisect_left(starts, end)]
        covered = all(start <= first and last <= end for first, last, _ in touching)
        if covered and not _found_in(text, {whole[first:last] for first, last, _ in touching}):
            hidden.update(touching)
            kept.append((start, end, text))
        else:
            wider.append((start, end, touching[0][2]))
    labels = _join([span for span in joined if span not in hidden] + wider)
    return sorted(kept + [(start, end, _label(name)) for start, end, name in labels])


def _found_in(text: str, matches: set[str]) -> set[str]:
    """Return the matches that the text still shows. Many of one length are looked up by how they start, in one pass."""
    lengths: dict[int, list[str]] = {}
    for match in matches:
        lengths.setdefault(min(len(match), 32), []).append(match)
    found = set()
    for length, group in lengths.items():
        if len(group) >= 20:
            wanted = {match[:length] for match in group}
            shown = {part for start in range(len(text) - length + 1) if (part := text[start:start + length]) in wanted}
            if length < 32:
                found |= shown
                continue
            group = [match for match in group if match[:length] in shown]
        found.update(match for match in group if match in text)
    return found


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


_OPENING = re.compile(r"""\{(?=\s*["}])|\[(?=\s*["\d\-\[\]{tfnNI])""")
# Python limits how long a number it reads, and no match is that long.
_DECODER = json.JSONDecoder(
    object_pairs_hook=_keep_repeated, parse_float=_Float, parse_int=lambda text: int(text) if len(text) < 1000 else _Float(text),
)
# The next string, other plain value, or mark in JSON, as Python reads it.
_JSON_SCAN = re.compile(
    r"""[ \t\n\r]*+(?:("(?:[^"\\\x00-\x1f]++|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*+")"""
    r"""|(-?(?:0|[1-9][0-9]*+)(?:\.[0-9]++)?+(?:[eE][+-]?[0-9]++)?+|true|false|null|NaN|-?Infinity)|([{}\[\],:]))""",
)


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
    ends = set()
    for _, end, _ in spans:  # Right after a match, the next one needs no other boundary. New ones are checked in turn.
        if end in ends:
            continue
        ends.add(end)
        rest = text[end:end + 400]
        for kind in kinds if rest[:1].isalnum() else ():
            expression, valid = KINDS[kind]
            if (match := expression.match(rest)) and (valid is None or valid(match[0])):
                spans.append((end, end + match.end(), kind))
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


def _uncovered(alone: Iterable[tuple[int, int, str]], found: Iterable[tuple[int, int, str]]) -> bool:
    """Whether one block shows a match that the whole text hides, such as a number right after a letter."""
    joined = _join(found)
    starts = [start for start, _, _ in joined]
    return any((index := bisect_right(starts, start) - 1) < 0 or joined[index][1] < end for start, end, _ in alone)


def _replace(text: str, replacements: Sequence[tuple[int, int, str]], position: int, stop: int) -> str:
    """Return the text from position to stop with the replacements, which are sorted and do not overlap."""
    parts = []
    for start, end, new in replacements:
        parts += [text[position:start], new]
        position = end
    return "".join([*parts, text[position:stop]])


def _label(name: str) -> str:
    return f"[REDACTED_{name.upper()}]"
