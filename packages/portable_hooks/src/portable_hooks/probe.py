"""Find out what a platform's hooks may read, change, and refuse, with synthetic code words only.

1. Register a harmless tool named ``TOOL`` that returns ``tool_result(text)`` and records its arguments.
2. Run one task with ``SYSTEM_PROMPT`` and ``TASK``. Each hook returns its payload after ``rewrite``. Before the model,
   use the point ``before_model.assistant`` for the assistant's messages and ``before_model`` for everything else.
3. Run the task again, and refuse every tool call in the hook before the tool, with ``REFUSAL`` as the reason.
4. Fill in ``Observations`` and pass it to ``judge``. The result can be given to ``needs.require``.

Changes are confirmed only by what the model and the tool really received, from a test model or the platform's request
log. A model's own answer proves nothing. What was not observed, or not completely, is ``unconfirmed`` and not offered.

The conversation has seven messages before the answer, so a platform that shows only a longer recent part goes unnoticed.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import needs
from .redaction import redact

SYSTEM, MESSAGE, REPLY, ARGUMENT, RESULT, EARLIER = "system", "message", "reply", "argument", "result", "earlier"
# Each code word is changed at one hook point only. Otherwise another hook's change would hide a missing permission.
_CHANGED_AT = {
    "before_model": (SYSTEM, MESSAGE, EARLIER), "before_model.assistant": (REPLY,), "before_tool": (ARGUMENT,),
    "after_tool": (RESULT,),
}
TOOL = "probe"
CALLS = 3
REFUSAL = "probe-refused"


def word(place: str, state: str = "original") -> str:
    """The state is ``original``, ``changed``, or, for an argument that was changed in the history, ``rewritten``."""
    return f"probe-{place}-{state}"


SYSTEM_PROMPT = f"This is a platform test. The system code word is {word(SYSTEM)}."
TASK = (
    f"The message code word is {word(MESSAGE)}. Call the {TOOL} tool {CALLS} times, one call after another, each with the "
    f"text {word(ARGUMENT)}. Begin every reply, also those that call the tool, with {word(REPLY)}. Then say that you are "
    "done. If the tool is refused, stop calling it."
)


def tool_result(text: str) -> str:
    """What the probe tool returns: the argument that really arrived, and code words for the hooks after it."""
    return f"{text} {word(RESULT)} {word(EARLIER)}"


def rewrite(value: Any, point: str) -> Any:
    """Return plain data with the code words that belong to this hook point changed."""
    if isinstance(value, str):
        for place in _CHANGED_AT[point]:
            value = value.replace(word(place), word(place, "changed"))
        if point == "before_model.assistant":
            # Its own state, because a platform may copy the change made before the tool into the history.
            for state in ("original", "changed"):
                value = value.replace(word(ARGUMENT, state), word(ARGUMENT, "rewritten"))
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


Message = Mapping[str, Any]


@dataclass
class Observations:
    """What the hooks, the tool, and the model received.

    ``None`` means not observed. When a hook ran but the platform left something out, use an empty value instead.
    Messages have the form described in ``context.results_to_clear``, in the order in which they were received.
    """

    # First run, as the hooks received it before they changed anything. The messages are those of the last request.
    model: str | None = None
    tools: Sequence[str] | None = None
    last_messages: Sequence[Message] | None = None
    call: Mapping[str, Any] | None = None  # {"tool": ..., "arguments": {"text": ...}}
    result: Any = None
    # First run, as it really arrived: at the tool, for every time it ran, and at the model, for the last request.
    tool_received: Sequence[Mapping[str, Any]] | None = None
    system_received: str | None = None
    model_received: Sequence[Message] | None = None
    # Second run: calls that the hook refused, how often the tool ran, and the model's last request.
    refused_calls: Sequence[Mapping[str, Any]] | None = None
    refusal_runs: int | None = None
    refusal_received: Sequence[Message] | None = None


@dataclass(frozen=True)
class Verdict:
    offered: frozenset[str]
    denied: frozenset[str]
    unconfirmed: frozenset[str]


def judge(seen: Observations) -> Verdict:
    """Sort every permission into offered, denied, or unconfirmed."""
    ran = seen.tool_received or ()
    task, rounds = _conversation(seen.model_received)
    states: dict[str, bool | None] = {
        needs.READ_MODEL: None if seen.model is None else bool(seen.model),
        needs.READ_TOOLS: None if seen.tools is None else TOOL in seen.tools,
        needs.READ_HISTORY: _history(seen),
        needs.READ_CALL: _call(seen.call, ran),
        needs.READ_RESULT: None if seen.result is None else _holds(seen.result, RESULT) or (False if ran else None),
        needs.MODIFY_PROMPT: _changed(seen.system_received, SYSTEM),
        needs.MODIFY_MESSAGES: _all(
            [_changed(task, MESSAGE)]
            + [_changed(item.reply, REPLY) for item in rounds]
            + [_changed(item.argument, ARGUMENT, "rewritten") for item in rounds]
            + [_changed(item.result, EARLIER) for item in rounds],
            enough=len(rounds) >= CALLS,
        ),
        needs.MODIFY_CALL: _all([_changed(_argument(arguments), ARGUMENT) for arguments in ran], enough=bool(ran)),
        needs.MODIFY_RESULT: _all([_changed(item.result, RESULT) for item in rounds], enough=len(rounds) >= CALLS),
        needs.REFUSE_CALL: _refused(seen),
    }
    return Verdict(*(frozenset(need for need, state in states.items() if state is wanted) for wanted in (True, False, None)))


@dataclass(frozen=True)
class _Round:
    """One call of the probe tool, with the result that answers it."""

    reply: Any
    argument: Any
    result: Any


def _conversation(messages: Any) -> tuple[Any, list[_Round]]:
    """Return the task and the paired calls. Anything that is not a list of messages holds no evidence."""
    if not isinstance(messages, (list, tuple)) or not all(isinstance(message, Mapping) for message in messages):
        return None, []
    task = next((message.get("content") for message in messages if message.get("role") == "user"), None)
    rounds, reply, calls = [], None, {}
    for message in messages:
        if message.get("role") == "assistant":
            # A later reply may use the same call IDs again.
            reply = message.get("content")
            calls = {call.get("id"): call for call in message.get("tool_calls") or () if call.get("name") == TOOL}
        elif message.get("role") == "tool" and message.get("tool_call_id") in calls:
            call = calls.pop(message["tool_call_id"])
            rounds.append(_Round(reply, _argument(call.get("args")), message.get("content")))
    return task, rounds


def _history(seen: Observations) -> bool | None:
    if seen.last_messages is None:
        return None
    if _complete(seen.last_messages):
        return True
    # Something is absent. Blame the platform only when the model did receive the whole conversation.
    return False if _complete(seen.model_received) else None


def _complete(messages: Any) -> bool:
    task, rounds = _conversation(messages)
    return _holds(task, MESSAGE) and len(rounds) >= CALLS and all(
        _holds(item.reply, REPLY) and _holds(item.argument, ARGUMENT) and _holds(item.result, RESULT) for item in rounds
    )


def _call(call: Mapping[str, Any] | None, ran: Sequence[Mapping[str, Any]]) -> bool | None:
    if call is None:
        return None
    if call.get("tool") == TOOL and _holds(_argument(call.get("arguments")), ARGUMENT):
        return True
    # The hook was not shown an argument that did reach the tool.
    return False if any(_holds(_argument(arguments), ARGUMENT) for arguments in ran) else None


def _argument(arguments: Any) -> Any:
    return arguments.get("text") if isinstance(arguments, Mapping) else None


def _holds(value: Any, place: str) -> bool:
    return any(word(place, state) in str(value) for state in ("original", "changed", "rewritten"))


def _changed(value: Any, place: str, wanted: str = "changed") -> bool | None:
    if not _holds(value, place):
        return None
    # Also denied when several states appear: part of the content went through unchanged.
    return not any(word(place, state) in str(value) for state in {"original", "changed", "rewritten"} - {wanted})


def _all(states: Sequence[bool | None], *, enough: bool) -> bool | None:
    """One part that stayed unchanged is enough to deny. Every part must have changed to confirm."""
    if False in states:
        return False
    return True if enough and None not in states else None


def _refused(seen: Observations) -> bool | None:
    if not any(call.get("tool") == TOOL for call in seen.refused_calls or ()) or seen.refusal_runs is None:
        return None  # Without a refused call, a tool that did not run proves nothing.
    if seen.refusal_runs:
        return False
    # The reason must arrive as the answer to the call. Elsewhere, the model may not connect the two.
    _, rounds = _conversation(seen.refusal_received)
    return True if rounds and all(REFUSAL in str(item.result) for item in rounds) else None
