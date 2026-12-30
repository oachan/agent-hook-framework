"""Replace personal data that follows a pattern. Names, addresses, and other free text are not recognized."""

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
_START, _END = r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9])"
KINDS: dict[str, tuple[re.Pattern[str], Callable[[str], bool]]] = {
    "email": (re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}"), lambda text: True),
    "credit_card": (
        re.compile(_START + r"(?:[2-6]\d{3}(?:[ -]?\d{4}){3}|3[47]\d{2}[ -]?\d{6}[ -]?\d{5})" + _END), _luhn,
    ),
    "tw_id": (re.compile(_START + r"[A-Za-z][1289]\d{8}" + _END), _taiwan_id),
    "tw_mobile": (re.compile(r"(?<![A-Za-z0-9+])(?:\+?886[ -]?9|09)\d{2}[ -]?\d{3}[ -]?\d{3}" + _END), lambda text: True),
}
DEFAULT_KINDS = tuple(KINDS)

_OPAQUE = {
    "thinking", "redacted_thinking", "reasoning", "reasoning_content", "image", "image_url", "audio", "input_audio",
    "video", "file",
}
_FIXED = {"type", "id", "tool_use_id", "tool_call_id", "signature", "cache_control"}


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
        if compiled.search("") or compiled.search(_label(name)):
            raise ValueError(f"Pattern {name!r} matches empty text or its own replacement")


def redact(value: Any, kinds: Sequence[str] = DEFAULT_KINDS, patterns: Mapping[str, str] | None = None) -> Any:
    """Return a copy of plain data with every match replaced by a label such as ``[REDACTED_EMAIL]``.

    A number that matches as a whole becomes the label too. Dictionary keys are covered, and stay distinct.
    """
    if isinstance(value, str):
        for kind in kinds:
            expression, valid = KINDS[kind]
            value = expression.sub(lambda match: _label(kind) if valid(match[0]) else match[0], value)
        for name, pattern in (patterns or {}).items():
            value = re.sub(pattern, lambda match: _label(name), value)
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        text = str(value)
        changed = redact(text, kinds, patterns)
        return value if changed == text else changed
    if isinstance(value, (list, tuple)):
        return [redact(item, kinds, patterns) for item in value]
    if isinstance(value, dict):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            name = redact(key, kinds, patterns) if isinstance(key, str) else key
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

    Reasoning, media, and identifiers pass through, because a provider rejects them when they change. Personal data
    inside an image, a recording, or an attached file is therefore not covered.
    """
    if not isinstance(content, list):
        return redact(content, kinds, patterns)
    return [
        block if isinstance(block, dict) and block.get("type") in _OPAQUE
        else {key: item if key in _FIXED else redact(item, kinds, patterns) for key, item in block.items()}
        if isinstance(block, dict) else redact(block, kinds, patterns)
        for block in content
    ]


def _label(name: str) -> str:
    return f"[REDACTED_{name.upper()}]"
