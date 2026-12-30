"""Find out what a platform's hooks may read, change, and refuse, with synthetic code words only.

1. Register a harmless tool that returns ``tool_result(text)``.
2. Run one task with ``SYSTEM_PROMPT`` and ``TASK``. In each hook, return ``rewrite(payload, "<hook point>")``.
3. Run the task again, and refuse the tool call in the hook before the tool, with ``REFUSAL`` as the reason.
4. Pass what was seen to ``judge``. The result can be given to ``needs.require`` as the offered permissions.

A code word that shows up nowhere leaves the permission unconfirmed, and it is not offered. ``unconfirmed`` lists
those, because a model that ignored the task looks the same as a platform that forbids the change. The probe's
conversation has seven messages before the answer, so a platform that shows only a longer recent part goes unnoticed.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import needs
from .redaction import redact

SYSTEM, MESSAGE, ARGUMENT, RESULT, EARLIER = "system", "message", "argument", "result", "earlier"
# Each code word is changed at one hook point only. Otherwise another hook's change would hide a missing permission.
_CHANGED_AT = {"before_model": (SYSTEM, MESSAGE, EARLIER), "before_tool": (ARGUMENT,), "after_tool": (RESULT,)}
CALLS = 3
REFUSAL = "probe-refused"


def word(place: str, *, changed: bool = False) -> str:
    return f"probe-{place}-{'changed' if changed else 'original'}"


SYSTEM_PROMPT = f"This is a platform test. The system code word is {word(SYSTEM)}."
TASK = (
    f"The message code word is {word(MESSAGE)}. Call the probe tool {CALLS} times, one call after another, each with the "
    f"text {word(ARGUMENT)}. Then answer with the system code word, the message code word, and the exact tool results. "
    "If the tool is refused, stop calling it and repeat the reason."
)


def tool_result(text: str) -> str:
    """What the probe tool returns: the argument that really arrived, and code words for the hooks after it."""
    return f"{text} {word(RESULT)} {word(EARLIER)}"


def rewrite(value: Any, point: str) -> Any:
    """Return plain data with the code words that belong to this hook point changed."""
    if isinstance(value, str):
        for place in _CHANGED_AT[point]:
            value = value.replace(word(place), word(place, changed=True))
        return value
    if isinstance(value, (list, tuple)):
        return [rewrite(item, point) for item in value]
    if isinstance(value, dict):
        return {key: rewrite(item, point) for key, item in value.items()}
    return value


def shape(value: Any) -> Any:
    """Describe a payload by field names and types, so that the report can be shared.

    Field names stay, apart from recognized personal data. Read the result before you share it.
    """
    if isinstance(value, dict):
        return {redact(str(key)): shape(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [shape(item) for item in value]
    return type(value).__name__


@dataclass
class Observations:
    """What the hooks received, before they changed anything, and what happened afterwards."""

    model: str | None = None  # As shown to the hook before the model.
    tools: Sequence[str] = ()
    last_messages: Any = None  # The messages before the final model call of the first run.
    call: Mapping[str, Any] | None = None  # {"tool": ..., "arguments": {...}} before the tool.
    result: Any = None  # After the tool.
    tool_received: Any = None  # The arguments with which the tool really ran in the first run.
    model_received: Any = None  # What the model really got, or its final answer when that cannot be seen.
    refusal_runs: int | None = None  # How often the tool ran in the second run.
    refusal_received: Any = None  # What the model really got, or its final answer, in the second run.


@dataclass(frozen=True)
class Verdict:
    offered: frozenset[str]
    denied: frozenset[str] = field(default_factory=frozenset)
    unconfirmed: frozenset[str] = field(default_factory=frozenset)


def judge(seen: Observations) -> Verdict:
    """Sort every permission into offered, denied, or unconfirmed."""
    states: dict[str, bool | None] = {
        needs.READ_MODEL: bool(seen.model),
        needs.READ_TOOLS: bool(seen.tools),
        needs.READ_HISTORY: _whole_history(seen.last_messages),
        needs.READ_CALL: bool(seen.call and seen.call.get("tool")) and _mentions(seen.call, ARGUMENT),
        needs.READ_RESULT: _mentions(seen.result, RESULT),
        needs.MODIFY_PROMPT: _changed(seen.model_received, SYSTEM),
        needs.MODIFY_MESSAGES: _both(_changed(seen.model_received, MESSAGE), _changed(seen.model_received, EARLIER)),
        needs.MODIFY_CALL: _changed(seen.tool_received, ARGUMENT),
        needs.MODIFY_RESULT: _changed(seen.model_received, RESULT),
        needs.REFUSE_CALL: _refused(seen),
    }
    return Verdict(*(frozenset(need for need, state in states.items() if state is wanted) for wanted in (True, False, None)))


def _mentions(value: Any, place: str) -> bool:
    return word(place) in str(value) or word(place, changed=True) in str(value)


def _whole_history(messages: Any) -> bool | None:
    if not _mentions(messages, MESSAGE):
        return False
    # With fewer results the conversation was too short to tell.
    results = str(messages).count(word(RESULT)) + str(messages).count(word(RESULT, changed=True))
    return True if results >= CALLS else None


def _both(first: bool | None, second: bool | None) -> bool | None:
    """The opening task and earlier tool results: a platform may let hooks change only one of them."""
    if first is False or second is False:
        return False
    return True if first and second else None


def _changed(value: Any, place: str) -> bool | None:
    text = str(value)
    if word(place) in text:
        return False  # Also when both appear: part of the content went through unchanged.
    return True if word(place, changed=True) in text else None


def _refused(seen: Observations) -> bool | None:
    if seen.refusal_runs is None:
        return None
    if seen.refusal_runs:
        return False
    # The tool did not run, but a reason that never reached the model is not a usable refusal.
    return True if REFUSAL in str(seen.refusal_received) else None
