"""Mount the same capabilities on LangChain's ``create_agent``. Used to compare both platforms.

LangChain lets middleware read, change, and refuse everything that the capabilities need.
"""

import copy
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage, convert_to_messages
from langgraph.types import Command, Overwrite, Send

from .. import context, prompt, redaction, tool_rules
from ..needs import NotSupported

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
        return self._result(handler(request))

    async def awrap_tool_call(self, request, handler):
        return self._result(await handler(request))

    def _result(self, result):
        """Redact every message that a tool call saves: a message, a ``Command``, or a list of them."""
        if isinstance(result, list):
            return [self._result(item) for item in result]
        if isinstance(result, Command):
            goto = result.goto
            goto = type(goto)(map(self._send, goto)) if isinstance(goto, (list, tuple)) else self._send(goto)
            return replace(result, update=self._update(result.update), goto=goto)
        return self._messages(result)

    def _send(self, target):
        """Redact the messages that a ``Send`` hands to another node, which may save them as its own."""
        if isinstance(target, Send) and not isinstance(target.arg, (list, tuple)):
            target = copy.copy(target)
            target.arg = self._message(target.arg) if isinstance(target.arg, BaseMessage) else self._update(target.arg)
        return target

    def _update(self, update):
        """Redact ``messages`` in each form of a state update that LangGraph accepts. Other fields stay the same."""
        if isinstance(update, dict):
            return {key: self._messages(item) if key == "messages" else item for key, item in update.items()}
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
        """Redact one message or a list, in any form that LangChain turns into messages, such as a dictionary."""
        if value is None:
            return None
        if isinstance(value, Overwrite):
            return Overwrite(self._messages(value.value))
        if isinstance(value, dict) and "__overwrite__" in (*value, value.get("type")):  # The same, as plain data.
            key = "__overwrite__" if "__overwrite__" in value else "value"
            return {**value, key: self._messages(value[key])}
        if isinstance(value, list):
            return [self._message(message) for message in convert_to_messages(value)]
        return self._message(convert_to_messages([value])[0])

    def _message(self, message):
        shown = message.model_dump(exclude={"artifact"})
        if isinstance(message, ToolMessage):
            del shown["name"]  # The tool, not a person.
        changed = redaction.redact_message(shown, *self._settings)
        if getattr(message, "artifact", None) is not None:  # The model does not see it, but the state keeps it.
            changed["artifact"] = self._artifact(message.artifact)
        return message.model_copy(update=changed)

    def _artifact(self, value):
        if isinstance(value, Document):  # What a retriever returns.
            fields = {"page_content": value.page_content, "metadata": value.metadata}
            return value.model_copy(update=redaction.redact(fields, *self._settings))
        if isinstance(value, (list, tuple)) and any(isinstance(item, Document) for item in value):
            return [self._artifact(item) for item in value]
        return redaction.redact(value, *self._settings)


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
            tools=[tool.get("function", tool).get("name") if isinstance(tool, dict) else tool.name for tool in request.tools],
            tool_results=sum(isinstance(message, ToolMessage) for message in request.messages),
        )
        if not content:
            return request
        return request.override(system_message=system.model_copy(update={"content": content}) if system else SystemMessage(content))
