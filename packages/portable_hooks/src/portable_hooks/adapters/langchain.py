"""Mount the same capabilities on LangChain's ``create_agent``. Used to compare both platforms.

LangChain lets middleware read, change, and refuse everything that the capabilities need.
"""

import inspect
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool, ToolException
from langgraph.types import Command

from .. import context, needs, prompt, redaction, tool_rules
from ..needs import NotSupported

if TYPE_CHECKING:
    from agent_hook_framework.skills import Skills

OFFERED = needs.ALL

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
        from agent_hook_framework.agent import ToolError
        from agent_hook_framework.skills import READ_SKILL, SKILL_FILE, skills

        capability = skills(source, only=only)
        [self._catalog], [reader] = capability["hooks"], capability["tools"]

        def read_skill(name: str, file: str = SKILL_FILE) -> str:
            try:
                return reader.read(name, file)
            except ToolError as exc:
                raise ToolException(str(exc)) from exc

        self.tools = [StructuredTool.from_function(
            read_skill, name=READ_SKILL, description=inspect.getdoc(type(reader).__call__), handle_tool_error=True,
        )]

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
