"""Find out what a platform's hooks may read, change, and refuse, with synthetic code words only.

1. Register a harmless tool that returns ``tool_result(text)``, or use one that the platform offers.
2. Run one task with ``SYSTEM_PROMPT`` and ``TASK``. In each hook, pass the payload through ``rewrite``.
3. Run the task again, and refuse the tool call in the hook before the tool.
4. Pass what was seen to ``judge``. The result can be given to ``needs.require`` as the offered permissions.

A code word that shows up nowhere leaves the permission unconfirmed, and it is not offered. ``unconfirmed`` lists
those, because a model that ignored the task looks the same as a platform that forbids the change.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import needs

SYSTEM, MESSAGE, ARGUMENT, RESULT = "system", "message", "argument", "result"
REFUSAL = "probe-refused"


def word(place: str, *, changed: bool = False) -> str:
    return f"probe-{place}-{'changed' if changed else 'original'}"


SYSTEM_PROMPT = f"This is a platform test. The system code word is {word(SYSTEM)}."
TASK = (
    f"The message code word is {word(MESSAGE)}. Call the probe tool once with the text {word(ARGUMENT)}. Then answer "
    "with the system code word, the message code word, and the exact tool result. If the tool is refused, repeat the reason."
)


def tool_result(text: str) -> str:
    """What the probe tool returns: the argument that really arrived, and a code word of its own."""
    return f"{text} {word(RESULT)}"


def rewrite(value: Any, *places: str) -> Any:
    """Return plain data with the code words of these places changed."""
    if isinstance(value, str):
        for place in places:
            value = value.replace(word(place), word(place, changed=True))
        return value
    if isinstance(value, (list, tuple)):
        return [rewrite(item, *places) for item in value]
    if isinstance(value, dict):
        return {key: rewrite(item, *places) for key, item in value.items()}
    return value


def shape(value: Any) -> Any:
    """Describe a payload by field names and types, without its content, so that the report can be shared."""
    if isinstance(value, dict):
        return {str(key): shape(item) for key, item in value.items()}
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
        # The last request must still contain the opening task as well as the tool call's result.
        needs.READ_HISTORY: _mentions(seen.last_messages, MESSAGE) and _mentions(seen.last_messages, RESULT),
        needs.READ_CALL: bool(seen.call and seen.call.get("tool")) and _mentions(seen.call, ARGUMENT),
        needs.READ_RESULT: _mentions(seen.result, RESULT),
        needs.MODIFY_PROMPT: _changed(seen.model_received, SYSTEM),
        needs.MODIFY_MESSAGES: _changed(seen.model_received, MESSAGE),
        needs.MODIFY_CALL: _changed(seen.tool_received, ARGUMENT),
        needs.MODIFY_RESULT: _changed(seen.model_received, RESULT),
        needs.REFUSE_CALL: _refused(seen),
    }
    return Verdict(*(frozenset(need for need, state in states.items() if state is wanted) for wanted in (True, False, None)))


def _mentions(value: Any, place: str) -> bool:
    return word(place) in str(value) or word(place, changed=True) in str(value)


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
