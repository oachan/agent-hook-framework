"""Capabilities for test_portability_runtime. ``OFFLOADED`` stands in for a storage service that all runs share."""

from dataclasses import dataclass, replace

import runtime_app as app

from agent_hook_framework import agent

OFFLOADED = {}
CONTEXTS = []
TOOL_CONTEXTS = []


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
async def fetch(ref: str) -> str:
    """Read a stored result, without looking at who stored it."""
    return _read("", ref)


@agent.tool("fetch_own", idempotent=True)
async def fetch_own(ref: str, context: agent.ToolContext, limit: int = 100) -> str:
    """Read a result stored by this run."""
    TOOL_CONTEXTS.append(context)
    return _read(context.run_id, ref)[:limit]


@agent.tool("keep")
@dataclass(frozen=True)
class Keep:
    prefix: str

    def __call__(self, ref: str, text: str, context: agent.ToolContext) -> str:
        """Store a text for this run."""
        TOOL_CONTEXTS.append(context)
        OFFLOADED[context.run_id, ref] = self.prefix + text
        return "kept"


@agent.tool("unstable", idempotent=True)
async def unstable(context: agent.ToolContext) -> str:
    """Fail once, then succeed."""
    TOOL_CONTEXTS.append(context)
    if len(TOOL_CONTEXTS) == 1:
        raise ConnectionError("try again")
    return "recovered"


def _read(scope, ref):
    try:
        return OFFLOADED[scope, ref]
    except KeyError:
        raise agent.ToolError(f"{ref} is not available") from None


@agent.hook("test.offload")
@dataclass(frozen=True)
class Offload:
    """Store results outside the conversation, optionally apart for each run."""

    scoped: bool

    async def after_tool(self, context):
        if context.tool_name == "report":
            OFFLOADED[context.run_id if self.scoped else "", context.tool_call_id] = context.result
            return replace(context, result=f"stored as {context.tool_call_id}")


@agent.hook("test.contexts")
@dataclass(frozen=True)
class RecordContexts:
    async def before_model(self, context):
        CONTEXTS.append(context)

    async def before_tool(self, context):
        CONTEXTS.append(context)


@agent.hook("test.all_contexts")
@dataclass(frozen=True)
class RecordAllContexts(RecordContexts):
    async def after_model(self, context):
        CONTEXTS.append(context)

    async def after_tool(self, context):
        CONTEXTS.append(context)


@agent.hook("test.change_run")
@dataclass(frozen=True)
class ChangeRun:
    async def before_tool(self, context):
        return replace(context, run_id="another-run")
