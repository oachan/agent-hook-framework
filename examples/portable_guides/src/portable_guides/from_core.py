"""Mount the extracted rules. Neither Pydantic AI nor LangGraph has to be installed."""

from dataclasses import dataclass
from typing import Annotated

from pydantic import Field

from agent_hook_framework import agent
from agent_hook_framework.capabilities import Capability

from . import core
from .hooks import with_instructions


@agent.tool("read_guide", idempotent=True)
@dataclass(frozen=True)
class ReadGuide:
    policy_ref: str

    async def __call__(
        self,
        name: Annotated[str, Field(description="Name of the guide", min_length=3)],
        section: Annotated[int, Field(ge=1, le=9)] = 1,
    ) -> str:
        """Read one section of a guide."""
        try:
            return core.read_guide(self.policy_ref, name, section)
        except core.GuideError as exc:
            raise agent.ToolError(str(exc)) from exc


@agent.hook("guides.core_instructions")
@dataclass(frozen=True)
class Instructions:
    policy_ref: str

    async def before_model(self, request):
        return with_instructions(request, core.allowed_guides(self.policy_ref))


def guides(policy_ref: str) -> Capability:
    return {"hooks": [Instructions(policy_ref)], "tools": [ReadGuide(policy_ref)]}
