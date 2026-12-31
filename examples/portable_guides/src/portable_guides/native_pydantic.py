"""What the Pydantic AI author already had: a toolset with typed dependencies, instructions, and a resource."""

from dataclasses import dataclass
from typing import Annotated

from pydantic import Field
from pydantic_ai import Agent, FunctionToolset, ModelRetry, RunContext
from pydantic_ai.exceptions import ToolFailed

from .data import EVENTS, GUIDES, NEEDS_APPROVAL, POLICIES, read_text


@dataclass
class Deps:
    policy: str


class GuideToolset(FunctionToolset[Deps]):
    """Opens a connection for as long as the toolset is in use."""

    async def __aenter__(self):
        EVENTS.append(("open",))
        return await super().__aenter__()

    async def __aexit__(self, *args):
        EVENTS.append(("close",))
        return await super().__aexit__(*args)


toolset = GuideToolset(id="guides", max_retries=1)


@toolset.instructions
def allowed_guides(ctx: RunContext[Deps]) -> str:
    return f"Guides you may read: {', '.join(POLICIES[ctx.deps.policy])}."


@toolset.tool
async def read_guide(
    ctx: RunContext[Deps],
    name: Annotated[str, Field(description="Name of the guide", min_length=3)],
    section: Annotated[int, Field(ge=1, le=9)] = 1,
) -> str:
    """Read one section of a guide."""
    EVENTS.append(("enter", ctx.deps.policy, name))
    if name not in GUIDES:
        raise ModelRetry(f"There is no guide {name}. Check the name.")
    if name not in POLICIES[ctx.deps.policy]:
        raise ToolFailed(f"This agent may not read {name}.")
    if section > len(GUIDES[name]):
        raise ModelRetry(f"{name} has {len(GUIDES[name])} sections.")
    if name in NEEDS_APPROVAL:
        raise ToolFailed(f"{name} needs approval by a person. It was not read.")
    return read_text(ctx.deps.policy, name, section)


guide_agent = Agent(deps_type=Deps, toolsets=[toolset])
