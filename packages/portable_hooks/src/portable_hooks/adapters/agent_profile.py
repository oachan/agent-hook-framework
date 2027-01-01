"""Mount the capabilities on ``agent.profile()``, this repository's stand-in for the platform.

    assistant = agent.profile(hooks=[RedactHook(), ToolRulesHook([{"tool": "delete_order"}])])

The Worker's ``--app`` module must import this module, which registers the hooks. For ``skills()``, it must import
``agent_hook_framework.skills`` too.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent_hook_framework import agent
from agent_hook_framework.capabilities import Capability

from .. import context, needs, prompt, redaction, tool_rules

if TYPE_CHECKING:
    from agent_hook_framework.skills import Skills

# Each one has an effect in tests/test_portable_hooks_runtime.py, against the real runtime.
OFFERED = needs.ALL

_ROLES = {"ai": "assistant", "human": "user"}


@agent.hook("portable.redact")
@dataclass(frozen=True)
class RedactHook:
    """Hide personal data from the model and in recorded tool results. The task itself is recorded as given."""

    kinds: list[str] = field(default_factory=lambda: list(redaction.DEFAULT_KINDS))
    patterns: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        redaction.check_settings(self.kinds, self.patterns)
        needs.require("Redaction", needs.REDACTION, OFFERED)

    async def before_model(self, request):
        return replace(request, messages=tuple(self._message(message) for message in request.messages))

    async def after_tool(self, response):
        return replace(response, result=redaction.redact(response.result, self.kinds, self.patterns))

    def _message(self, message: dict[str, Any]) -> dict[str, Any]:
        data = message["data"]
        # A tool message's name is the tool, not a person.
        shown = {key: value for key, value in data.items() if key != "name"} if message["type"] == "tool" else data
        shown = {**shown, "type": message["type"]}
        return {**message, "data": {**data, **redaction.redact_message(shown, self.kinds, self.patterns)}}


@agent.hook("portable.clear_results")
@dataclass(frozen=True)
class ClearResultsHook:
    """Leave old tool results out of long requests. The recorded conversation stays complete."""

    trigger_tokens: int = 100_000
    keep: int = 3
    exclude: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        context.check_settings(self.trigger_tokens, self.keep, self.exclude)
        needs.require("Clearing old results", needs.CLEARING, OFFERED)

    async def before_model(self, request):
        plain = [{**item["data"], "role": _ROLES.get(item["type"], item["type"])} for item in request.messages]
        positions = set(context.results_to_clear(
            plain, trigger_tokens=self.trigger_tokens, keep=self.keep, exclude=self.exclude,
        ))
        return replace(request, messages=tuple(
            {**item, "data": {**item["data"], "content": context.CLEARED}} if index in positions else item
            for index, item in enumerate(request.messages)
        ))


@agent.hook("portable.tool_rules", stage="check")
@dataclass(frozen=True)
class ToolRulesHook:
    """Refuse calls that break a rule. Put it after any hook that changes arguments."""

    rules: list[dict[str, Any]]

    def __post_init__(self) -> None:
        tool_rules.check_settings(self.rules)
        needs.require("Tool rules", needs.TOOL_RULES, OFFERED)

    @property
    def applies_to(self) -> list[str]:
        return [rule["tool"] for rule in self.rules]

    async def before_tool(self, request):
        if reason := tool_rules.check_tool_call(request.tool_name, request.arguments, self.rules):
            raise agent.ToolError(reason)


@agent.hook("portable.prompt")
@dataclass(frozen=True)
class PromptHook:
    """Add the sections of the system prompt that apply to this request."""

    sections: list[dict[str, Any]]

    def __post_init__(self) -> None:
        prompt.check_settings(self.sections)
        needs.require("Dynamic prompt", prompt.prompt_needs(self.sections), OFFERED)

    async def before_model(self, request):
        system = request.system_message or {"type": "system", "data": {"content": ""}}
        content = prompt.compose_prompt(
            system["data"]["content"], self.sections, model=request.model,
            tools=request.tool_names,
            tool_results=sum(message["type"] == "tool" for message in request.messages),
        )
        if not content:
            return None
        return replace(request, system_message={**system, "data": {**system["data"], "content": content}})


def skills(source: "Skills | str | Path", *, only: Sequence[str] | None = None) -> Capability:
    """Give an agent on-demand skills: ``agent.profile(**skills("skills", only=["order_summary"]))``."""
    needs.require("On-demand skills", needs.SKILLS, OFFERED)
    # Imported here, because it takes the tool name read_skill, which agents without skills may use for their own.
    from agent_hook_framework import skills as framework_skills

    return framework_skills.skills(source, only=only)
