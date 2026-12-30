"""Capabilities for test_portability_runtime. ``OFFLOADED`` stands in for a storage service that all runs share."""

from dataclasses import dataclass, replace

import runtime_app as app

from agent_hook_framework import agent

OFFLOADED = {}
CONTEXTS = []


@agent.tool("delegate")
async def delegate(task: str) -> str:
    """Run a child agent and return its answer."""
    app.EVENTS.append(f"start {task}")
    result = await agent.profile(name="child", tools=[app.lookup]).run(task)
    app.EVENTS.append(f"end {task}")
    return result.text


@agent.tool("report")
def report(owner: str) -> str:
    """Return a long report."""
    return f"report of {owner}"


@agent.tool("fetch", idempotent=True)
async def fetch(ref: str, scope: str = "") -> str:
    """Read a stored result."""
    try:
        return OFFLOADED[scope, ref]
    except KeyError:
        raise agent.ToolError(f"{ref} is not available") from None


@agent.hook("test.offload")
@dataclass(frozen=True)
class Offload:
    """Store results outside the conversation, optionally in a scope that the model cannot choose."""

    scoped: bool

    async def before_tool(self, context):
        if context.tool_name == "fetch" and self.scoped:
            return replace(context, arguments={**context.arguments, "scope": context.execution_id})

    async def after_tool(self, context):
        if context.tool_name == "report":
            OFFLOADED[context.execution_id if self.scoped else "", context.tool_call_id] = context.result
            return replace(context, result=f"stored as {context.tool_call_id}")


@agent.hook("test.contexts")
@dataclass(frozen=True)
class RecordContexts:
    async def before_model(self, context):
        CONTEXTS.append(context)

    async def before_tool(self, context):
        CONTEXTS.append(context)
