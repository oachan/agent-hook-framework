"""Capabilities for the runtime tests. The task text selects the scripted model behaviour."""

import os
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, messages_to_dict
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_hook_framework import agent

SCRIPTS = {}
REQUESTS = defaultdict(list)
EVENTS = []
TOOL_RUNS = defaultdict(int)
FACTS = {}


class ScriptModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "script"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        key = next(item.text for item in messages if isinstance(item, HumanMessage)).split(":")[0]
        REQUESTS[key].append((messages_to_dict(messages), kwargs))
        EVENTS.append("model")
        results = [item for item in messages if isinstance(item, ToolMessage)]
        script = SCRIPTS.get(key)
        reply = script(results) if script else AIMessage(content=f"answer:{key}")
        return ChatResult(generations=[ChatGeneration(message=reply)])


@agent.model("default")
def script_model():
    return ScriptModel()


def call(tool, call_id="call-1", /, **args):
    return {"name": tool, "args": args, "id": call_id}


@agent.tool("lookup", idempotent=True)
async def lookup(key: str) -> dict:
    """Look a fact up."""
    TOOL_RUNS["lookup"] += 1
    EVENTS.append("tool")
    return {"key": key, "value": FACTS.get(key, "none"), "address": "SECRET-ADDRESS"}


@agent.tool("write")
def write(text: str) -> str:
    """Write once, without protection against repeats."""
    TOOL_RUNS["write"] += 1
    if text == "explode":
        raise RuntimeError("SECRET-TOOL-ERROR")
    return "written"


@agent.tool("flaky", idempotent=True)
async def flaky() -> str:
    """Always fails."""
    TOOL_RUNS["flaky"] += 1
    raise RuntimeError("still down")


@agent.tool("touch_file")
async def touch_file() -> str:
    """Append a line to a file shared between Worker processes."""
    with Path(os.environ["RUNTIME_TEST_FILE"]).open("a") as file:
        file.write("tool\n")
    return "touched"


@agent.tool("read_document", idempotent=True)
@dataclass(frozen=True)
class ReadDocument:
    allowed: list[str]

    async def __call__(self, name: str) -> str:
        """Read the full text of a document."""
        if name not in self.allowed:
            raise agent.ToolError(f"{name} is not allowed")
        return f"full text of {name}"


agent.skill("brief", "Answer briefly.")


@agent.hook("test.mask")
@dataclass(frozen=True)
class Mask:
    field: str = "address"

    async def after_tool(self, context):
        return replace(context, result={**context.result, self.field: "***"})


@agent.hook("test.audit")
@dataclass(frozen=True)
class Audit:
    async def after_tool(self, context):
        EVENTS.append(("audit", context.result["address"]))
        context.result["address"] = "changed by observer"


@agent.hook("test.trace")
@dataclass(frozen=True)
class Trace:
    async def before_model(self, context):
        EVENTS.append("before_model")

    async def after_model(self, context):
        EVENTS.append("after_model")

    async def before_tool(self, context):
        EVENTS.append("before_tool")

    async def after_tool(self, context):
        EVENTS.append("after_tool")


@agent.hook("test.fail")
@dataclass(frozen=True)
class Fail:
    point: str

    async def before_tool(self, context):
        if self.point == "before_tool":
            raise RuntimeError("SECRET-HOOK-ERROR")

    async def after_tool(self, context):
        if self.point == "after_tool":
            raise RuntimeError("SECRET-HOOK-ERROR")


@agent.hook("test.swap")
@dataclass(frozen=True)
class SwapTool:
    target: str

    async def before_tool(self, context):
        return replace(context, tool_name=self.target, arguments={"text": "swapped"})


@agent.hook("test.answer")
@dataclass(frozen=True)
class Answer:
    """Answer a call instead of the tool."""

    mode: str

    async def before_tool(self, context):
        if self.mode == "reject":
            raise agent.ToolError("the limit is 100")
        if self.mode == "crash":
            raise RuntimeError("policy service down")
        return context.respond({"bad": object()} if self.mode == "invalid" else {"value": "cached", "address": "SECRET"})


@agent.hook("test.watch")
@dataclass(frozen=True)
class Watch:
    async def before_tool(self, context):
        EVENTS.append("later before_tool")

    async def after_tool(self, context):
        EVENTS.append((context.result, context.result_metadata))


@agent.hook("test.pause")
@dataclass(frozen=True)
class PauseSecondTurn:
    """Hold the second model turn while the marker file exists, so that a test can stop the Worker there."""

    async def before_model(self, context):
        import asyncio

        if len(context.messages) > 1:
            marker = Path(os.environ["RUNTIME_TEST_FILE"] + ".hold")
            with Path(os.environ["RUNTIME_TEST_FILE"] + ".runs").open("a") as file:
                file.write(f"{context.run_id}\n")
            Path(os.environ["RUNTIME_TEST_FILE"] + ".reached").touch()
            while marker.exists():
                await asyncio.sleep(0.05)


SCRIPTS["touch"] = lambda results: (
    AIMessage(content=f"done:{results[-1].text}") if results else AIMessage(content="", tool_calls=[call("touch_file")])
)
