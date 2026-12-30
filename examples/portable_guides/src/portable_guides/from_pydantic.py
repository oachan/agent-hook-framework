"""Mount the unchanged Pydantic AI toolset, or the whole agent, as a tool."""

from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import Field, ValidationError
from pydantic_ai import ModelRetry, RunContext, UnexpectedModelBehavior
from pydantic_ai.exceptions import ToolFailed
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from agent_hook_framework import agent
from agent_hook_framework.capabilities import Capability

from .hooks import with_instructions
from .native_pydantic import Deps, guide_agent, toolset

# Models for the packaged agent, by the name used in settings. The Worker's application fills this in.
AGENT_MODELS: dict[str, Any] = {}


def _context(policy_ref: str) -> RunContext[Deps]:
    # Outside a Pydantic AI run there is no real model, message history, or retry count to offer.
    return RunContext(deps=Deps(policy_ref), model=TestModel(), usage=RunUsage())


@agent.tool("read_guide_with_toolset", idempotent=True)
@dataclass(frozen=True)
class ReadGuideWithToolset:
    policy_ref: str

    async def __call__(
        self,
        name: Annotated[str, Field(description="Name of the guide", min_length=3)],
        section: Annotated[int, Field(ge=1, le=9)] = 1,
    ) -> str:
        """Read one section of a guide."""
        context = _context(self.policy_ref)
        async with await toolset.for_run(context) as tools:
            tool = (await tools.get_tools(context))["read_guide"]
            try:
                arguments = tool.args_validator.validate_python({"name": name, "section": section})
                return await tools.call_tool("read_guide", arguments, context, tool)
            except ValidationError as exc:
                raise agent.ToolError(f"Invalid arguments: {exc.errors()[0]['msg']}") from exc
            except (ModelRetry, ToolFailed) as exc:
                raise agent.ToolError(exc.message) from exc


@agent.hook("guides.toolset_instructions")
@dataclass(frozen=True)
class ToolsetInstructions:
    policy_ref: str

    async def before_model(self, request):
        parts = await toolset.get_instructions(_context(self.policy_ref))
        return with_instructions(request, "\n\n".join(part.content for part in parts or ()))


@agent.tool("ask_guide_agent")
@dataclass(frozen=True)
class AskGuideAgent:
    policy_ref: str
    model_ref: str

    async def __call__(self, question: str) -> str:
        """Ask the guide specialist a question."""
        try:
            result = await guide_agent.run(question, deps=Deps(self.policy_ref), model=AGENT_MODELS[self.model_ref])
        except UnexpectedModelBehavior as exc:  # Includes a tool that used up its retries.
            raise agent.ToolError(f"The guide specialist gave up: {exc}") from exc
        return result.output


def guides(policy_ref: str) -> Capability:
    return {"hooks": [ToolsetInstructions(policy_ref)], "tools": [ReadGuideWithToolset(policy_ref)]}


def guide_specialist(policy_ref: str, model_ref: str) -> Capability:
    return {"tools": [AskGuideAgent(policy_ref, model_ref)]}
