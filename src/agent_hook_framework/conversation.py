"""Capabilities whose state is the recorded conversation: compaction and a to-do list.

    assistant = agent.profile(**combine(compaction(trigger_tokens=50_000), todos(), tools=[lookup_order]))

The model passes the summary or the list as the arguments of a tool call. The runtime records that call like any
other, and a hook reads it back for each request. So the state survives a retry, another Worker, and a continued
run without a store of its own, and it ends with the run.

The Worker's ``--app`` module must import this module, which registers the hooks and the tools.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, TypedDict

from . import agent
from .capabilities import Capability, capability
from .core import ModelRequestContext

COMPACT = "compact_conversation"
WRITE_TODOS = "write_todos"
_NEEDS = ["before_model.history:read", "before_model.messages:modify", "agent.tools:register"]

Message = dict[str, Any]
Turn = list[Message]  # A model reply and everything that follows it, up to the next reply.


class Todo(TypedDict):
    content: str
    status: Literal["pending", "in_progress", "completed"]


def compaction(*, trigger_tokens: int = 50_000) -> Capability:
    """Let the model replace the older conversation with its own summary.

    When the conversation is estimated to exceed ``trigger_tokens``, the model is asked to do so. It may also decide
    to earlier, or ignore the request. The recorded conversation always stays complete.
    """
    return capability(
        "compaction", hooks=[CompactionHook(trigger_tokens)], tools=[compact_conversation],
        needs=[*_NEEDS, "before_model.tools:read"],
    )


def todos() -> Capability:
    """Give the model a to-do list that lasts for one run."""
    return capability("todos", hooks=[TodoHook()], tools=[write_todos], needs=_NEEDS)


@agent.tool(COMPACT, idempotent=True)
def compact_conversation(summary: str) -> str:
    """Replace the older conversation with your summary, to make room for more work.

    You will no longer see the older messages, including earlier summaries. Write down everything you still need:
    the goal, decisions, exact facts such as identifiers and numbers, what is done, and what comes next. The original
    task and the most recent results stay visible.
    """
    if not summary.strip():
        raise agent.ToolError("The summary is empty, so the conversation was left as it is.")
    return "The older conversation is now replaced by this summary. Continue the task."


@agent.tool(WRITE_TODOS, idempotent=True)
def write_todos(todos: list[Todo]) -> str:
    """Record the steps of a task that needs three or more, and keep their status up to date.

    Send the complete list each time; it replaces the previous one. Mark a step in_progress when you start it and
    completed as soon as it is done. Afterwards, give the answer itself in a normal message.
    """
    return "The to-do list is updated."


@agent.hook("conversation.compaction")
@dataclass(frozen=True)
class CompactionHook:
    """Leave out what the latest summary covers, and ask for a new summary when the rest grows too long."""

    trigger_tokens: int

    def __post_init__(self) -> None:
        if type(self.trigger_tokens) is not int or self.trigger_tokens < 1:
            raise ValueError("trigger_tokens must be a positive integer")

    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext | None:
        opening, turns = _split(context.messages)
        compacted = next((i for i in reversed(range(len(turns))) if _accepted(turns[i], COMPACT)), None)
        visible = turns
        if compacted is not None:
            # Keep the turn before the summary in full: its results are the freshest detail the model had.
            start = max(compacted - 1, 0)
            visible = _latest_list(turns, start) + turns[start:]
        messages = [*opening, *(message for turn in visible for message in turn)]
        # Right after a summary, or with a single turn, another summary would not remove anything worth a turn.
        useful = len(turns) > 1 if compacted is None else compacted < len(turns) - 1
        if useful and COMPACT in context.tool_names and estimate_tokens(messages) >= self.trigger_tokens:
            messages.append(_note(
                f"The conversation is getting long. Call `{COMPACT}` now, before you continue, unless you can "
                "already give the final answer."
            ))
        elif compacted is None:
            return None
        return replace(context, messages=tuple(messages))


@agent.hook("conversation.todos")
@dataclass(frozen=True)
class TodoHook:
    """Repeat the current list at the end of the request, once it is no longer the last thing that happened."""

    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext | None:
        _, turns = _split(context.messages)
        latest = next((turn for turn in reversed(turns) if _accepted(turn, WRITE_TODOS)), None)
        if latest is None or latest is turns[-1]:
            return None
        items = _accepted(latest, WRITE_TODOS)["args"]["todos"]
        if not items:
            return None
        lines = "\n".join(f"- [{item['status']}] {item['content']}" for item in items)
        return replace(context, messages=(*context.messages, _note(f"Your current to-do list:\n{lines}")))


def estimate_tokens(messages: Sequence[Message]) -> int:
    """Estimate from the text alone: four ASCII characters, or one other character, count as a token.

    Real tokenizers differ, and the system prompt and tool definitions are not included.
    """
    parts = [(item["data"].get("content"), [call["args"] for call in item["data"].get("tool_calls") or ()]) for item in messages]
    text = json.dumps(parts, ensure_ascii=False)
    ascii_length = sum(character.isascii() for character in text)
    return ascii_length // 4 + len(text) - ascii_length


def _split(messages: Sequence[Message]) -> tuple[list[Message], list[Turn]]:
    """Separate the task from the turns, so that a tool result never leaves the reply that requested it."""
    opening: list[Message] = []
    turns: list[Turn] = []
    for message in messages:
        if message["type"] == "ai":
            turns.append([message])
        else:
            (turns[-1] if turns else opening).append(message)
    return opening, turns


def _accepted(turn: Turn, name: str) -> dict[str, Any] | None:
    """Return the last call of a tool in this turn that did not fail. Call IDs are only unique within a turn."""
    results = {item["data"]["tool_call_id"]: item["data"].get("status") for item in turn if item["type"] == "tool"}
    calls = turn[0]["data"].get("tool_calls") or ()
    return next(
        (call for call in reversed(calls) if call["name"] == name and results.get(call["id"], "error") != "error"), None,
    )


def _latest_list(turns: list[Turn], start: int) -> list[Turn]:
    """Save the current to-do list when it was written before ``start``, as a turn with nothing else in it."""
    if any(_accepted(turn, WRITE_TODOS) for turn in turns[start:]):
        return []
    for turn in reversed(turns[:start]):
        if call := _accepted(turn, WRITE_TODOS):
            result = next(item for item in turn if item["type"] == "tool" and item["data"]["tool_call_id"] == call["id"])
            return [[{"type": "ai", "data": {"content": "", "tool_calls": [call]}}, result]]
    return []


def _note(text: str) -> Message:
    # At the end rather than in the system message, so that a provider can still reuse its cached prefix.
    return {"type": "human", "data": {"content": f"[Automatic note, not from the user]\n{text}"}}
