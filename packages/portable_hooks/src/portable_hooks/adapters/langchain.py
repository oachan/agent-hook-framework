"""Mount the same capabilities on LangChain's ``create_agent``. Used to compare both platforms.

LangChain lets middleware read, change, and refuse everything that the capabilities need.
"""

import copy
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool, ToolException
from langchain_core.tools.base import ToolOutputMixin
from langgraph.errors import GraphBubbleUp, ParentCommand
from langgraph.types import Command, Overwrite, Send

from .. import context, guards, needs, prompt, redaction, tool_rules
from ..needs import NotSupported
from . import _skills

if TYPE_CHECKING:
    from agent_hook_framework.skills import Skills

OFFERED = needs.ALL

# Fields that make a dictionary with a ``type`` a message, and not other data.
_MESSAGE_FIELDS = {"content", "data", "kwargs", "tool_calls", "function_call", "call_id", "tool_call_id"}
_ROLES = {"ai": "assistant", "human": "user"}


class _RequestMiddleware(AgentMiddleware):
    """Change a model request in one place for sync and async agents."""

    def edit(self, request):
        raise NotImplementedError

    def wrap_model_call(self, request, handler):
        return handler(self.edit(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self.edit(request))


class RedactMiddleware(_RequestMiddleware):
    def __init__(self, kinds: Sequence[str] = redaction.DEFAULT_KINDS, patterns: Mapping[str, str] | None = None) -> None:
        super().__init__()
        kinds = kinds if isinstance(kinds, str) else tuple(kinds)  # An iterator would be empty after the check.
        redaction.check_settings(kinds, patterns or {})
        self._settings = (kinds, patterns)

    def edit(self, request):
        return request.override(messages=[self._message(message) for message in request.messages])

    def wrap_tool_call(self, request, handler):
        try:
            return self._result(handler(request))
        except ParentCommand as exc:
            raise self._handoff(exc)

    async def awrap_tool_call(self, request, handler):
        try:
            return self._result(await handler(request))
        except ParentCommand as exc:
            raise self._handoff(exc)

    def _handoff(self, exc):
        """An agent that runs inside the tool hands a ``Command`` to this one by raising it."""
        exc.args = (self._result(exc.args[0]), *exc.args[1:])
        return exc

    def _result(self, result):
        """Redact the content of every message that a tool call saves: a message, a ``Command``, or a list of them."""
        if isinstance(result, list):
            return [self._result(item) for item in result]
        if isinstance(result, Command):
            goto = result.goto
            goto = _each(self._send, goto) if isinstance(goto, (list, tuple)) else self._send(goto)
            return replace(result, update=self._update(result.update), goto=goto)
        return self._form(result)

    def _send(self, target):
        """Redact the messages that a ``Send`` hands to another node, which may save them as its own."""
        if not isinstance(target, Send):
            return target
        target = copy.copy(target)
        if isinstance(target.arg, (list, tuple)):
            target.arg = _each(lambda item: self._message(item) if isinstance(item, BaseMessage) else item, target.arg)
        else:
            target.arg = self._message(target.arg) if isinstance(target.arg, BaseMessage) else self._update(target.arg)
        return target

    def _update(self, update):
        """Redact ``messages`` in each form of a state update that LangGraph accepts. Other fields stay the same."""
        if isinstance(update, dict):
            return {key: self._messages(item) if key == "messages" else item for key, item in update.items()}
        if isinstance(update, tuple) and "messages" in getattr(update, "_fields", ()):  # LangGraph reads its fields.
            return update._replace(messages=self._messages(update.messages))
        if isinstance(update, (list, tuple)):
            pairs = all(isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) for item in update)
            if pairs:
                return [(key, self._messages(item) if key == "messages" else item) for key, item in update]
            return self._messages(list(update))
        if getattr(update, "messages", None):  # A dataclass or a Pydantic model, which may be frozen.
            messages = self._messages(update.messages)
            update = copy.copy(update)
            object.__setattr__(update, "messages", messages)
        return update

    def _messages(self, value):
        """Redact one message or a list. Each keeps its form, since another graph may not use message objects."""
        if isinstance(value, Overwrite):
            return Overwrite(self._messages(value.value))
        if isinstance(value, dict):
            # The same, as plain data. LangGraph checks in this order, and takes any other dictionary as a message.
            if value.keys() == {"__overwrite__"}:
                return {"__overwrite__": self._messages(value["__overwrite__"])}
            if value.get("type") == "__overwrite__" and "value" in value:
                return {"type": "__overwrite__", "value": self._messages(value["value"])}
        if isinstance(value, (list, tuple)) and not _is_pair(value):
            return _each(self._form, value)
        return self._form(value)

    def _form(self, message):
        if isinstance(message, BaseMessage):
            return self._message(message)
        if isinstance(message, dict) and ("role" in message or "type" in message and _MESSAGE_FIELDS & message.keys()):
            return self._dictionary(message, message.get("role", message.get("type")))
        if _is_pair(message):
            return self._data(message[0]), self._content(message[1], message[0])
        return self._data(message)

    def _dictionary(self, message, kind):
        """Redact a message written as ``{"role", "content"}``, or in a form that LangChain writes with its fields nested."""
        result = {}
        for key, item in message.items():
            if key == "role" or key in redaction.FIXED:
                result[key] = item
            elif key == "name":
                if kind == "tool" or self._data(item) == item:  # An author's name that is personal data is left out.
                    result[key] = item
            elif key == "data" and isinstance(item, dict):
                result[key] = self._dictionary(item, kind)
            elif key == "kwargs" and isinstance(item, dict):  # The kind is in the class name.
                path = message.get("id")
                name = str(path[-1]) if isinstance(path, list) and path else ""
                result[key] = self._dictionary(item, {"T": "tool", "A": "ai"}.get(name[:1], kind))
            elif key == "content":
                result[key] = self._content(item, kind, message.get("tool_call_id"))
            elif key in ("tool_calls", "invalid_tool_calls", "function_call"):
                result[key] = redaction.redact_raw_calls(item, *self._settings)
            elif key == "additional_kwargs" and isinstance(item, dict):
                result[key] = redaction.redact_message({key: item}, *self._settings).get(key, item)
            else:
                result[key] = self._data(item)
        return result

    def _message(self, message):
        shown = message.model_dump(exclude={"artifact"})  # It stays as it is: only the content is covered.
        if isinstance(message, ToolMessage):
            del shown["name"]  # The tool, not a person.
        return message.model_copy(update=redaction.redact_message(shown, *self._settings))

    def _content(self, value, role, tool_call_id=None):
        """Redact content that is not in a message object yet. LangChain writes other objects in it as text later."""
        value = list(value) if isinstance(value, tuple) else value
        try:
            json.dumps(value)
        except (TypeError, ValueError, RecursionError):
            value = ToolMessage(value, tool_call_id="").model_dump()["content"]
        message = {"role": role, "content": value, "tool_call_id": tool_call_id}
        return redaction.redact_message(message, *self._settings)["content"]

    def _data(self, value):
        return redaction.redact(value, *self._settings)


def _each(change, values):
    """Keep a list a list and a tuple a tuple: LangGraph treats them differently."""
    return tuple(map(change, values)) if isinstance(values, tuple) else list(map(change, values))


def _is_pair(value):
    """Whether this is one message as ``(role, content)``."""
    return isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], str)


class ClearResultsMiddleware(_RequestMiddleware):
    def __init__(self, trigger_tokens: int = 100_000, keep: int = 3, exclude: Sequence[str] = ()) -> None:
        super().__init__()
        exclude = exclude if isinstance(exclude, str) else tuple(exclude)
        context.check_settings(trigger_tokens, keep, exclude)
        self._settings = {"trigger_tokens": trigger_tokens, "keep": keep, "exclude": exclude}

    def edit(self, request):
        plain = [
            {
                "role": _ROLES.get(message.type, message.type), "content": message.content,
                "tool_calls": getattr(message, "tool_calls", None), "tool_call_id": getattr(message, "tool_call_id", None),
            }
            for message in request.messages
        ]
        positions = set(context.results_to_clear(plain, **self._settings))
        return request.override(messages=[
            message.model_copy(update={"content": context.CLEARED}) if index in positions else message
            for index, message in enumerate(request.messages)
        ])


class ToolRulesMiddleware(AgentMiddleware):
    """Put it last, so that no other middleware changes the arguments afterwards."""

    def __init__(self, rules: Sequence[Mapping[str, Any]]) -> None:
        super().__init__()
        rules = tuple(rules)
        tool_rules.check_settings(rules)
        self._rules = rules

    def wrap_tool_call(self, request, handler):
        return self._refusal(request.tool_call) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return self._refusal(request.tool_call) or await handler(request)

    def _refusal(self, call):
        if reason := tool_rules.check_tool_call(call["name"], call["args"], self._rules):
            return ToolMessage(content=reason, name=call["name"], tool_call_id=call["id"], status="error")
        return None


class PromptMiddleware(_RequestMiddleware):
    def __init__(self, sections: Sequence[Mapping[str, Any]]) -> None:
        super().__init__()
        sections = tuple(sections)
        prompt.check_settings(sections)
        self._sections = sections

    def edit(self, request):
        system = request.system_message
        names = (getattr(request.model, name, None) for name in ("model_name", "model", "model_id"))
        model = next((name for name in names if isinstance(name, str) and name), None)
        if model is None and any("model" in section for section in self._sections):
            raise NotSupported("Dynamic prompt cannot use model conditions; this model does not give its name")
        content = prompt.compose_prompt(
            system.content if system else "", self._sections,
            model=model,
            tools=[_tool_name(tool) for tool in request.tools],
            tool_results=sum(isinstance(message, ToolMessage) for message in request.messages),
        )
        if not content:
            return request
        return request.override(system_message=system.model_copy(update={"content": content}) if system else SystemMessage(content))


class SkillsMiddleware(_RequestMiddleware):
    """Give an agent on-demand skills: the catalog in the prompt, and the tool that reads them.

    The rules are those of ``agent_hook_framework.skills``, which needs neither Temporal nor PostgreSQL.
    """

    def __init__(self, source: "Skills | str | Path", *, only: Sequence[str] | None = None) -> None:
        super().__init__()
        needs.require("On-demand skills", needs.SKILLS, OFFERED)
        # Imported here, so that the other middleware works without this package.
        from agent_hook_framework.skills import skills

        capability = skills(source, only=only)
        [self._catalog], [reader] = capability["hooks"], capability["tools"]

        self.tools = [_read_skill(reader, inspect.getdoc(type(reader).__call__))]

    def edit(self, request):
        [ours] = self.tools
        named = [tool for tool in request.tools if _tool_name(tool) == ours.name]
        if any(tool is not ours for tool in named):
            raise ValueError(f"Another tool is also called {ours.name!r}")
        text = self._catalog.text([_tool_name(tool) for tool in request.tools])
        if not text:
            return request
        system = request.system_message
        content = prompt.compose_prompt(system.content if system else "", [{"text": text}])
        return request.override(system_message=system.model_copy(update={"content": content}) if system else SystemMessage(content))


def _tool_name(tool: Any) -> str | None:
    return tool.get("function", tool).get("name") if isinstance(tool, dict) else tool.name


def skills_tool(source: "Skills | str | Path", *, only: Sequence[str] | None = None) -> StructuredTool:
    """Give an agent on-demand skills with a tool alone. Use it instead of ``SkillsMiddleware``, not next to it.

    The catalog is in the tool's description, for a platform whose hooks cannot change the prompt.
    """
    needs.require("On-demand skills in a tool", needs.SKILLS_TOOL, OFFERED)
    return _read_skill(*_skills.reader_and_description(source, only))


def _read_skill(reader: Any, description: str) -> StructuredTool:
    from agent_hook_framework.agent import ToolError
    from agent_hook_framework.skills import SKILL_FILE

    def read_skill(name: str, file: str = SKILL_FILE) -> str:
        try:
            return reader.read(name, file)
        except ToolError as exc:
            raise ToolException(str(exc)) from exc

    return StructuredTool.from_function(read_skill, name=_skills.name(), description=description, handle_tool_error=True)


def guarded_tool(
    function: Callable[..., Any],
    name: str,
    *,
    rules: Sequence[Mapping[str, Any]] = (),
    kinds: Sequence[str] = redaction.DEFAULT_KINDS,
    patterns: Mapping[str, str] | None = None,
) -> StructuredTool:
    """Build a tool that checks the rules and hides personal data itself, so that no middleware is needed.

    The settings are those of ``guard`` for ``agent.profile()``. ``ToolException`` reaches the model as an error.
    """
    kinds = kinds if isinstance(kinds, str) else tuple(kinds)
    # Copied, as in guards.wrap.
    messages = RedactMiddleware(kinds, dict(patterns or {})) if kinds or patterns else None

    def clean(value):
        # LangChain keeps only these as they are. It writes anything else as text, also in a list with one of these.
        items = value if isinstance(value, list) and value else [value]
        kept = all(isinstance(item, ToolOutputMixin) for item in items)
        return messages._result(value) if kept else messages._content(value, "tool")

    def control(error):
        """LangGraph raises these to pause or to hand over, not because the tool failed."""
        if messages and isinstance(error, ParentCommand):
            messages._handoff(error)
        return isinstance(error, GraphBubbleUp)

    guarded = guards.wrap(
        function, name, rules=rules, kinds=kinds, patterns=patterns, clean=clean, control=control,
        refusal=ToolException, keep=(ToolException,),
    )
    form = {"coroutine": guarded} if inspect.iscoroutinefunction(guarded) else {"func": guarded}
    return StructuredTool.from_function(**form, name=name, handle_tool_error=True)
