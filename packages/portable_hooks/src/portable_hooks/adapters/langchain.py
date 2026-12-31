"""Mount the same capabilities on LangChain's ``create_agent``. Used to compare both platforms.

LangChain lets middleware read, change, and refuse everything that the capabilities need.
"""

import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool, ToolException
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command

from .. import context, guards, prompt, redaction, tool_rules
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
        if isinstance(result, Command) and isinstance(result.update, dict) and isinstance(result.update.get("messages"), list):
            messages = [self._message(item) if isinstance(item, BaseMessage) else item for item in result.update["messages"]]
            return replace(result, update={**result.update, "messages": messages})
        return self._message(result) if isinstance(result, ToolMessage) else result

    def _message(self, message):
        shown = message.model_dump()
        if isinstance(message, ToolMessage):
            del shown["name"]  # The tool, not a person.
        return message.model_copy(update=redaction.redact_message(shown, *self._settings))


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
    messages = RedactMiddleware(kinds, patterns) if kinds or patterns else None

    def clean(value):
        if isinstance(value, list) and any(isinstance(item, (BaseMessage, Command)) for item in value):
            return [clean(item) for item in value]
        if isinstance(value, (BaseMessage, Command)):
            return messages._result(value)
        try:
            json.dumps(value)
        except (TypeError, ValueError, RecursionError):
            value = str(value)  # As LangChain would write it later, where it could not be checked any more.
        return redaction.redact_content(value, *messages._settings)

    guarded = guards.wrap(
        function, name, rules=rules, kinds=kinds, patterns=patterns, clean=clean,
        # LangGraph raises GraphBubbleUp to pause or to hand over, not because the tool failed.
        refusal=ToolException, keep=(ToolException,), ignore=(GraphBubbleUp,),
    )
    form = {"coroutine": guarded} if inspect.iscoroutinefunction(guarded) else {"func": guarded}
    return StructuredTool.from_function(**form, name=name, handle_tool_error=True)
