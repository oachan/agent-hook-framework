"""Find out what a platform's hooks may read, change, and refuse, with synthetic code words only.

1. Register a harmless tool named ``TOOL`` that returns ``tool_result(text)`` and records its arguments.
2. Run one task with ``SYSTEM_PROMPT`` and ``TASK``. Each hook returns its payload after ``rewrite``. Before the model,
   use the point ``before_model.assistant`` for the assistant's messages and ``before_model`` for everything else.
3. Run the task again, and refuse every tool call in the hook before the tool, with exactly ``REFUSAL`` as the reason.
   Record the ``id``, ``tool``, and ``arguments`` of each refused call. In both runs, record only calls of ``TOOL``.
4. Fill in ``Observations`` and pass it to ``judge``. The result can be given to ``needs.require``.

Changes are confirmed only by what the model and the tool really received, from a test model or the platform's request
log. A model's own answer proves nothing.

A permission is offered only when the records are exactly those of this conversation: one task, then calls of ``TOOL``
with only ``text``, each with its ID and one result, and the same calls in every record. Anything else, such as another
tool, another user message, or a tool that ran twice for one call, is ``unconfirmed``. Three additions are accepted: system
messages, text around the prompt and the task, and text after the code word of a reply.

The conversation has seven messages before the answer, so a platform that shows only a longer recent part goes unnoticed.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import needs
from .redaction import SIGNED, redact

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
    """Return plain data with the code words that belong to this hook point changed, except in signed reasoning."""
    if _is_signed(value):
        return value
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
    # Second run: the calls that the hook refused, in order, as {"id": ..., "tool": ..., "arguments": {"text": ...}}, how
    # often the tool ran, and the model's last request.
    refused_calls: Sequence[Mapping[str, Any]] | None = None
    refusal_runs: int | None = None
    refusal_received: Sequence[Message] | None = None


@dataclass(frozen=True)
class Verdict:
    offered: frozenset[str]
    denied: frozenset[str]
    unconfirmed: frozenset[str]


def judge(seen: Observations) -> Verdict:
    """Sort every permission into offered, denied, or unconfirmed. Unexpected evidence confirms nothing."""
    ran = [_argument(arguments) for arguments in _mappings(seen.tool_received) or ()]
    shown, received = _conversation(seen.last_messages), _conversation(seen.model_received)
    # What the tool recorded is the measure for both conversations.
    shown_all, received_all = _covers(shown, ran), _covers(received, ran)
    if shown_all and received_all and [item.id for item in shown.rounds] != [item.id for item in received.rounds]:
        shown_all = received_all = False
    task, rounds = (received.task, received.rounds) if received else (None, [])
    # An original anywhere in the messages, also in unexpected places, shows that the change did not cover everything.
    everything = _strings(seen.model_received)
    replies = _strings([message for message in _mappings(seen.model_received) or () if message.get("role") == "assistant"])
    states: dict[str, bool | None] = {
        needs.READ_MODEL: None if seen.model is None else isinstance(seen.model, str) and bool(seen.model.strip()),
        needs.READ_TOOLS: None if seen.tools is None else isinstance(seen.tools, (list, tuple)) and TOOL in seen.tools,
        # Blame the platform for an incomplete history only when the model did receive the whole conversation.
        needs.READ_HISTORY: None if seen.last_messages is None else (
            shown_all and _is_expected(shown) or (False if received_all and _is_expected(received) else None)
        ),
        needs.READ_CALL: _call(seen.call, ran),
        needs.READ_RESULT: None if seen.result is None else _is_result(_text(seen.result)) or (
            False if ran and not seen.result else None  # Another text may belong to another tool.
        ),
        needs.MODIFY_PROMPT: _unless(
            _found(everything, word(SYSTEM)), _changed(_text(seen.system_received), SYSTEM, _has_prompt),
        ),
        needs.MODIFY_MESSAGES: _unless(_found(everything, word(MESSAGE), word(EARLIER)) or _found(
            replies, word(REPLY), word(ARGUMENT), word(ARGUMENT, "changed"),
        ), _all(
            [_changed(task, MESSAGE, _is_task)]
            + [_changed(item.reply, REPLY, _is_reply) for item in rounds]
            + [_changed(item.argument, ARGUMENT, _is_argument, "rewritten") for item in rounds]
            + [_changed(item.result, EARLIER, _is_result) for item in rounds],
            enough=received_all,
        )),
        # The result repeats the argument with which the tool really ran.
        needs.MODIFY_CALL: _unless(any(_found([item.result or ""], word(ARGUMENT)) for item in rounds), _all(
            [_changed(argument, ARGUMENT, _is_argument) for argument in ran], enough=len(ran) >= max(CALLS, len(rounds)),
        )),
        needs.MODIFY_RESULT: _unless(
            _found(everything, word(RESULT)),
            _all([_changed(item.result, RESULT, _is_result) for item in rounds], enough=received_all),
        ),
        needs.REFUSE_CALL: _refused(seen),
    }
    return Verdict(*(frozenset(need for need, state in states.items() if state is wanted) for wanted in (True, False, None)))


_STATES = ("original", "changed", "rewritten")


@dataclass(frozen=True)
class _Round:
    """One call of the probe tool, with the result that answers it. ``None`` stands for an unexpected value."""

    id: str
    reply: str | None
    argument: str | None
    result: str | None


@dataclass(frozen=True)
class _Conversation:
    task: str | None
    rounds: list[_Round]


def _conversation(messages: Any) -> _Conversation | None:
    """Return the task and its calls, or None when the messages are anything else than one task and answered calls."""
    turns = [message for message in _mappings(messages) or () if message.get("role") not in ("system", "developer")]
    if not turns or turns[0].get("role") != "user":
        return None
    rounds, position = [], 1
    while position < len(turns):
        message = turns[position]
        calls = _mappings(message.get("tool_calls"))
        if message.get("role") != "assistant" or not calls:
            return None
        results = turns[position + 1:position + 1 + len(calls)]
        # A later reply may use the same IDs again, so match a call only with the results right after it.
        answers = {
            result["tool_call_id"]: result for result in results
            if result.get("role") == "tool" and _is_id(result.get("tool_call_id"))
        }
        if len(answers) != len(calls):
            return None
        for call in calls:
            answer = answers.pop(call["id"], None) if _is_id(call.get("id")) and call.get("name") == TOOL else None
            if answer is None:
                return None
            rounds.append(_Round(
                call["id"], _text(message.get("content")), _argument(call.get("args")), _text(answer.get("content")),
            ))
        position += 1 + len(calls)
    return _Conversation(_text(turns[0].get("content")), rounds)


def _covers(conversation: _Conversation | None, ran: Sequence[str | None]) -> bool:
    """Whether the conversation has exactly the calls that the tool recorded, judged by the arguments in the results."""
    return conversation is not None and len(ran) >= CALLS and all(map(_is_argument, ran)) and [
        _plain(item.result, (RESULT, EARLIER)) for item in conversation.rounds
    ] == [tool_result(argument or "") for argument in ran]


def _is_expected(conversation: _Conversation | None) -> bool:
    return conversation is not None and _is_task(conversation.task) and all(
        _is_reply(item.reply) and _is_argument(item.argument) and _is_result(item.result) for item in conversation.rounds
    )


def _call(call: Any, ran: Sequence[str | None]) -> bool | None:
    if call is None:
        return None
    if isinstance(call, Mapping) and call.get("tool") == TOOL and _is_argument(_argument(call.get("arguments"))):
        return True
    if isinstance(call, Mapping) and isinstance(call.get("tool"), str) and call["tool"] not in ("", TOOL):
        return None  # A call of another tool says nothing about this one.
    # The hook was not shown an argument that did reach the tool.
    return False if any(map(_is_argument, ran)) else None


def _refused(seen: Observations) -> bool | None:
    refused = _mappings(seen.refused_calls)
    if not refused or type(seen.refusal_runs) is not int:
        return None  # Without a refused call, a tool that did not run proves nothing.
    if seen.refusal_runs:
        return False
    # Each refused call must be one that the model made, in the same order, and its result must be the reason itself.
    conversation = _conversation(seen.refusal_received)
    if conversation is None or not _is_task(conversation.task):
        return None
    events = [(call.get("id"), call.get("tool"), _argument(call.get("arguments"))) for call in refused]
    expected = [(item.id, TOOL) for item in conversation.rounds]
    arguments = [argument for *_, argument in events] + [item.argument for item in conversation.rounds]
    return True if (
        [event[:2] for event in events] == expected and all(map(_is_argument, arguments))
        and all((item.result or "").strip() == REFUSAL for item in conversation.rounds)
    ) else None


def _changed(text: str | None, place: str, expected: Callable[[str | None], bool], wanted: str = "changed") -> bool | None:
    # Also denied when several states appear: part of the content went through unchanged.
    if text is not None and any(word(place, state) in text for state in _STATES if state != wanted):
        return False
    return True if expected(text) else None


def _unless(contradicted: bool, state: bool | None) -> bool | None:
    return False if contradicted else state


def _found(texts: Sequence[str], *words: str) -> bool:
    return any(item in text for text in texts for item in words)


def _strings(value: Any) -> list[str]:
    """Every text anywhere in the data, except signed reasoning, which no hook may change.

    The texts of a list are returned together too, because a model reads them as one.
    """
    texts, waiting, visited = [], [value], set()
    while waiting:
        item = waiting.pop()
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, (Mapping, list, tuple)) and id(item) not in visited and not _is_signed(item):
            visited.add(id(item))
            if not isinstance(item, Mapping):
                texts.append("".join(filter(None, map(_block_text, item))))
            waiting += item.values() if isinstance(item, Mapping) else item
    return texts


def _is_signed(value: Any) -> bool:
    kind = value.get("type") if isinstance(value, Mapping) else None
    return isinstance(kind, str) and kind in SIGNED


def _all(states: Sequence[bool | None], *, enough: bool) -> bool | None:
    """One part that stayed unchanged is enough to deny. Every part must have changed to confirm."""
    if False in states:
        return False
    return True if enough and None not in states else None


# The expected texts, whatever the state of their code words. Longer text around the prompt and the task is allowed,
# because a platform may add its own, and a reply may continue after its code word.
def _plain(text: str | None, places: Sequence[str] = (SYSTEM, MESSAGE, REPLY, ARGUMENT, RESULT, EARLIER)) -> str | None:
    if text is None:
        return None
    for place in places:
        for state in _STATES:
            text = text.replace(word(place, state), word(place))
    return text.strip()


def _has_prompt(text: str | None) -> bool:
    return SYSTEM_PROMPT in (_plain(text) or "")


def _is_task(text: str | None) -> bool:
    return TASK in (_plain(text) or "")


def _is_reply(text: str | None) -> bool:
    return (_plain(text) or "").startswith(word(REPLY))


def _is_argument(text: str | None) -> bool:
    return _plain(text) == word(ARGUMENT)


def _is_result(text: str | None) -> bool:
    return _plain(text) == tool_result(word(ARGUMENT))


def _is_id(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _argument(arguments: Any) -> str | None:
    """Return the text argument, but only when it is the only one, as the tool declares."""
    text = arguments.get("text") if isinstance(arguments, Mapping) and len(arguments) == 1 else None
    return text if isinstance(text, str) else None


def _text(content: Any) -> str | None:
    """Return text, or the joined texts of a list that holds nothing else than text and signed reasoning."""
    if isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        return None
    parts = [_block_text(block) for block in content if not _is_signed(block)]
    return None if None in parts else "".join(parts)


def _block_text(block: Any) -> str | None:
    if isinstance(block, Mapping):
        block = block.get("text") if block.get("type") == "text" else None
    return block if isinstance(block, str) else None


def _mappings(value: Any) -> list[Mapping[str, Any]] | None:
    return list(value) if isinstance(value, (list, tuple)) and all(isinstance(item, Mapping) for item in value) else None
