"""Small capabilities that depend on each other's order, for the tests of ``combine()``."""

from dataclasses import dataclass, replace

import portable_hooks_app as app

from agent_hook_framework import agent
from agent_hook_framework import conversation, skills as _skills  # noqa: F401  Registers their hooks and tools.
from agent_hook_framework.capabilities import capability

CACHE = {}
SEEN = []


def _key(context):
    return context.run_id, context.tool_name, str(sorted(context.arguments.items()))


@agent.hook("compose.round_amount", stage="rewrite")
@dataclass(frozen=True)
class RoundAmount:
    applies_to = ("pay",)

    async def before_tool(self, context):
        if context.tool_name == "pay":
            return replace(context, arguments={**context.arguments, "amount": round(context.arguments["amount"], -1)})


@agent.hook("compose.limit", stage="check")
@dataclass(frozen=True)
class Limit:
    tool: str = "pay"
    limit: int = 100

    @property
    def applies_to(self):
        return [self.tool]

    async def before_tool(self, context):
        if context.tool_name == self.tool and context.arguments["amount"] > self.limit:
            raise agent.ToolError(f"At most {self.limit}")


@agent.hook("compose.check_all", stage="check")
@dataclass(frozen=True)
class CheckAll:
    async def before_tool(self, context): ...


@agent.hook("compose.cache", stage="answer")
@dataclass(frozen=True)
class Cache:
    """Repeat an earlier result. Storing it needs the arguments in ``after_tool``."""

    tools: list[str] | None = None

    @property
    def applies_to(self):
        return self.tools

    async def before_tool(self, context):
        if (self.tools is None or context.tool_name in self.tools) and _key(context) in CACHE:
            return context.respond(CACHE[_key(context)])

    async def after_tool(self, context):
        if context.result_metadata["status"] == "success" and (self.tools is None or context.tool_name in self.tools):
            CACHE[_key(context)] = context.result


@agent.hook("compose.record")
@dataclass(frozen=True)
class Record:
    async def after_tool(self, context):
        executed = (context.result_metadata or {}).get("tool_executed", True)
        SEEN.append((context.tool_name, context.arguments, executed))


RECEIVED = []


@agent.tool("add_up", idempotent=True)
def add_up(x: int = 1, y: int = 7) -> str:
    """Add two numbers."""
    RECEIVED.append((x, y))
    return str(x + y)


@agent.hook("compose.fill", stage="rewrite")
@dataclass(frozen=True)
class Fill:
    """Supply an argument that the model left out."""

    x: str

    async def before_tool(self, context):
        return replace(context, arguments={"x": self.x, **context.arguments})


def payment(limit=100):
    return capability(
        "payment", hooks=[RoundAmount(), Limit("pay", limit)], tools=[app.pay],
        needs=["before_tool.call:read", "before_tool.arguments:modify", "before_tool.call:refuse", "agent.tools:register"],
    )


def transfers():
    return capability("transfers", hooks=[Limit("transfer")], tools=[app.transfer])


def cache(tools=None):
    return capability("cache", hooks=[Cache(tools)])
