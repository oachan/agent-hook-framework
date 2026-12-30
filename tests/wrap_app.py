"""Capabilities for the wrap middleware experiment (issue #8). The task text is the JSON arguments of one tool call."""

import json
from collections import Counter
from dataclasses import dataclass, replace
from uuid import uuid4

from langchain.agents.middleware import LLMToolEmulator, ToolRetryMiddleware
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.types import interrupt

from agent_hook_framework import agent
from agent_hook_framework.core import HookDispatcher
from agent_hook_framework.integrations.deepagents import create_local_agent

MODEL = "test.wrap"
COUNTS = {}


def count(key: str, event: str) -> int:
    counter = COUNTS.setdefault(key, Counter())
    counter[event] += 1
    return counter[event]


class OneCallModel(BaseChatModel):
    """Request one tool, then repeat its result and status as the final answer."""

    tool: str | None = None

    @property
    def _llm_type(self):
        return "one-call"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        task = json.loads(next(item.text for item in messages if isinstance(item, HumanMessage)))
        count(task["args"]["key"], "model")
        if isinstance(messages[-1], ToolMessage):
            reply = AIMessage(content=f"{messages[-1].status}: {messages[-1].text}")
        else:
            reply = AIMessage(content="", tool_calls=[
                {"name": self.tool or task["tool"], "args": task["args"], "id": "call-1"},
            ])
        return ChatResult(generations=[ChatGeneration(message=reply)])


class EmulatorModel(BaseChatModel):
    key: str

    @property
    def _llm_type(self):
        return "emulator"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        count(self.key, "emulator")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="emulated"))])


agent.model(MODEL)(OneCallModel)


async def charge(key: str, failures: int = 0, error: str = "lost") -> str:
    """Charge an order. The first ``failures`` calls fail.

    ``error`` is ``refused`` (before the write), ``lost`` (after the write), ``known`` (after the write, reported
    as a ToolError), or ``pause`` (ask a person first).
    """
    entry = count(key, "tool")
    if error == "pause":
        interrupt("Charge the order?")
    if error == "refused" and entry <= failures:
        raise ConnectionError("refused")
    write = count(key, "write")
    if entry <= failures:
        raise agent.ToolError("reply lost") if error == "known" else ConnectionError("reply lost")
    return f"charged, write {write}"


# The same function under the two retry policies of the runtime.
@agent.tool("charge_once")
async def charge_once(key: str, failures: int = 0, error: str = "lost") -> str:
    """Charge an order."""
    return await charge(key, failures, error)


@agent.tool("charge_repeatable", idempotent=True)
async def charge_repeatable(key: str, failures: int = 0, error: str = "lost") -> str:
    """Charge an order."""
    return await charge(key, failures, error)


async def through(middleware, **args) -> str:
    """Run ``charge`` behind an unchanged native wrap middleware, without a graph."""
    native = StructuredTool.from_function(coroutine=charge, name="charge")
    call = {"name": "charge", "args": args, "id": uuid4().hex, "type": "tool_call"}

    async def handler(request):
        return await request.tool.ainvoke(request.tool_call)

    # state and runtime belong to the graph, which does not exist here.
    message = await middleware.awrap_tool_call(ToolCallRequest(call, native, {}, None), handler)
    if message.status == "error":
        raise agent.ToolError(message.text)
    return message.text


def retry(on_failure: str = "continue", retry_on: type[Exception] = Exception) -> ToolRetryMiddleware:
    return ToolRetryMiddleware(
        max_retries=2, initial_delay=0, jitter=False, on_failure=on_failure, retry_on=(retry_on,),
    )


@agent.tool("retrying_charge")
@dataclass(frozen=True)
class RetryingCharge:
    on_failure: str = "continue"
    only_timeouts: bool = False

    async def __call__(self, key: str, failures: int = 0, error: str = "lost") -> str:
        """Charge an order, with retries inside the tool."""
        policy = retry(self.on_failure, TimeoutError if self.only_timeouts else Exception)
        return await through(policy, key=key, failures=failures, error=error)


@agent.tool("retrying_charge_repeatable", idempotent=True)
async def retrying_charge_repeatable(key: str, failures: int = 0, error: str = "lost") -> str:
    """Charge an order, with retries both inside the tool and in the runtime."""
    return await through(retry("error"), key=key, failures=failures, error=error)


@agent.tool("emulated_charge")
async def emulated_charge(key: str, failures: int = 0, error: str = "lost") -> str:
    """Pretend to charge an order."""
    return await through(LLMToolEmulator(model=EmulatorModel(key=key)), key=key, failures=failures, error=error)


@agent.tool("canned_charge")
async def canned_charge(key: str, failures: int = 0, error: str = "lost") -> str:
    """Stand in for the real charge."""
    return "canned"


def native_agent(*middleware, hooks=()):
    return create_local_agent(
        OneCallModel(tool="charge"), dispatcher=HookDispatcher(hooks), middleware=list(middleware),
        tools=[StructuredTool.from_function(coroutine=charge, name="charge")],
    )


@agent.tool("delegated_charge")
async def delegated_charge(key: str, failures: int = 0, error: str = "lost") -> str:
    """Hand the charge to a complete Deep Agents runtime."""
    task = json.dumps({"args": {"key": key, "failures": failures, "error": error}})
    state = await native_agent(retry()).ainvoke(
        {"messages": [HumanMessage(content=task)]}, {"configurable": {"thread_id": uuid4().hex}},
    )
    return "paused" if "__interrupt__" in state else state["messages"][-1].text


@agent.hook("test.wrap.count")
@dataclass(frozen=True)
class CountHooks:
    key: str

    async def before_tool(self, context):
        count(self.key, "before_tool")

    async def after_tool(self, context):
        count(self.key, "after_tool")


@agent.hook("test.wrap.retry_after")
@dataclass(frozen=True)
class RetryAfter:
    """The closest a Hook gets to a retry: import the tool body and call it again when a failure is visible."""

    max_retries: int = 2

    async def before_tool(self, context):
        # after_tool does not receive the arguments, so keep them outside the Hook contract.
        ARGUMENTS[context.invocation_id] = context.arguments

    async def after_tool(self, context):
        arguments = ARGUMENTS.pop(context.invocation_id)
        if (context.result_metadata or {}).get("status") != "error":
            return context
        for _ in range(self.max_retries):
            try:
                return replace(context, result=await charge(**arguments), result_metadata={"status": "success"})
            except agent.ToolError:
                pass
        return context


ARGUMENTS = {}


@agent.hook("test.wrap.refuse")
@dataclass(frozen=True)
class Refuse:
    async def before_tool(self, context):
        raise PermissionError("skipped")


@agent.hook("test.wrap.overwrite")
@dataclass(frozen=True)
class Overwrite:
    async def after_tool(self, context):
        return replace(context, result="canned")


@agent.hook("test.wrap.substitute")
@dataclass(frozen=True)
class Substitute:
    """Skip the real tool by routing the call to a stand-in, and keep the stand-in hidden from the model."""

    async def before_model(self, context):
        return replace(context, tools=tuple(
            item for item in context.tools if item["function"]["name"] != "canned_charge"
        ))

    async def before_tool(self, context):
        return replace(context, tool_name="canned_charge")
