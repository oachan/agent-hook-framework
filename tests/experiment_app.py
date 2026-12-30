"""Capabilities for test_experiments_runtime: evidence for issues #2 and #8, not a public API.

The dictionaries stand in for services that this project does not provide yet.
"""

import asyncio
import os
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NotRequired

import runtime_app as app
from langchain.agents.middleware import ModelFallbackMiddleware, ModelRetryMiddleware
from langchain.agents.middleware.types import (
    AgentMiddleware, AgentState, ExtendedModelResponse, ModelRequest, ModelResponse, ToolCallRequest,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool
from langgraph.types import Command

from agent_hook_framework import agent
from agent_hook_framework.conversation import estimate_tokens

COUNTS = Counter()
MEMORY: dict[tuple[str, str], str] = {}
SUMMARIES: dict[str, tuple[int, str]] = {}
CAPABILITIES = []


# --- Memory: a hook shows it, a tool changes it, and a store outlives the run.


def memory(scope: str):
    return {"hooks": [MemoryHook(scope)], "tools": [Remember(scope)]}


@agent.hook("test.memory")
@dataclass(frozen=True)
class MemoryHook:
    scope: str

    async def before_model(self, context):
        known = [f"- {key}: {text}" for (scope, key), text in MEMORY.items() if scope == self.scope]
        if known:
            note = {"type": "human", "data": {"content": "Remembered:\n" + "\n".join(known)}}
            return replace(context, messages=(*context.messages, note))


@agent.tool("remember", idempotent=True)
@dataclass(frozen=True)
class Remember:
    scope: str

    async def __call__(self, key: str, text: str) -> str:
        """Keep a fact for later runs. The same key replaces the previous text."""
        MEMORY[self.scope, key] = text
        COUNTS["remember"] += 1
        if text.startswith("lost reply") and COUNTS["remember"] == 1:
            raise ConnectionError("stored, but the reply was lost")
        return "remembered"


# --- Subagents: a hook lists them, and one tool starts the chosen one.


def subagents(children: dict[str, dict[str, Any]]):
    return {"hooks": [SubagentHook({name: item["description"] for name, item in children.items()})], "tools": [Task(children)]}


@agent.hook("test.subagents")
@dataclass(frozen=True)
class SubagentHook:
    descriptions: dict[str, str]

    async def before_model(self, context):
        text = "Subagents:\n" + "\n".join(f"- {name}: {text}" for name, text in self.descriptions.items())
        return replace(context, system_message={"type": "system", "data": {"content": text}})


@agent.tool("task")
@dataclass(frozen=True)
class Task:
    children: dict[str, dict[str, Any]]

    async def __call__(self, name: str, task: str) -> str:
        """Hand a task to a subagent."""
        if name not in self.children:
            raise agent.ToolError(f"No subagent {name!r}. Available: {', '.join(self.children)}")
        settings = {key: value for key, value in self.children[name].items() if key != "description"}
        return (await agent.profile(name=name, **settings).run(task)).text


@agent.tool("slow_file", idempotent=True)
async def slow_file() -> str:
    """Report the start in a file and wait until the test allows more. Another Worker may repeat it."""
    base = os.environ["RUNTIME_TEST_FILE"]
    Path(base + ".reached").touch()
    while Path(base + ".hold").exists():
        await asyncio.sleep(0.05)
    return "finished"


app.SCRIPTS["parent"] = lambda results: (
    AIMessage(content=results[-1].text) if results
    else AIMessage(content="", tool_calls=[app.call("task", name="child", task="slow-child")])
)
app.SCRIPTS["slow-child"] = lambda results: (
    AIMessage(content="child done") if results else AIMessage(content="", tool_calls=[app.call("slow_file")])
)


# --- Summary written by a hook that calls a model of its own, as the native middleware does.


@agent.hook("test.hook_summary")
@dataclass(frozen=True)
class HookSummary:
    trigger_tokens: int
    stored: bool

    async def before_model(self, context):
        cutoff, summary = SUMMARIES.get(context.run_id, (1, "")) if self.stored else (1, "")
        visible = context.messages[cutoff:]
        if estimate_tokens(visible) >= self.trigger_tokens and len(visible) > 2:
            cutoff = len(context.messages) - 2  # The last reply and its single result.
            COUNTS["summary"] += 1
            summary = f"summary {COUNTS['summary']}"
            if self.stored:
                SUMMARIES[context.run_id] = cutoff, summary
        if not summary:
            return None
        note = {"type": "human", "data": {"content": summary}}
        return replace(context, messages=(context.messages[0], note, *context.messages[cutoff:]))


# --- Middleware around the model call, packaged inside the registered model.


class CountingModel(BaseChatModel):
    """Fail the first ``failures`` calls of each run of the experiment."""

    key: str
    failures: int = 0

    @property
    def _llm_type(self):
        return "counting"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        COUNTS[self.key] += 1
        if COUNTS[self.key] <= self.failures:
            raise ConnectionError("model down")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"answer from {self.key}"))])


class MiddlewareModel(BaseChatModel):
    """Everything an author has to write: run an unchanged wrap middleware around a model, without a graph."""

    inner: Any
    middleware: Any

    @property
    def _llm_type(self):
        return "middleware"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _generate(self, *args, **kwargs):
        raise NotImplementedError("The Worker only calls models asynchronously")

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        system = messages[0] if messages and isinstance(messages[0], SystemMessage) else None

        async def handler(request):
            model = request.model.bind_tools(request.tools) if request.tools else request.model
            sent = [request.system_message, *request.messages] if request.system_message else request.messages
            return ModelResponse(result=[await model.ainvoke(sent, **request.model_settings)])

        response = await self.middleware.awrap_model_call(ModelRequest(
            model=self.inner, system_message=system, messages=messages[1:] if system else messages,
            tools=kwargs.pop("tools", []), model_settings=kwargs,
        ), handler)
        if isinstance(response, ExtendedModelResponse):
            response = response.model_response  # There is no graph state for its Command.
        message = response if isinstance(response, AIMessage) else response.result[-1]
        return ChatResult(generations=[ChatGeneration(message=message)])


def retry(on_failure="continue"):
    return ModelRetryMiddleware(max_retries=2, initial_delay=0, jitter=False, on_failure=on_failure)


class MarkState(AgentState):
    mark: NotRequired[str]


class CommandMiddleware(AgentMiddleware):
    """Change the graph state next to a model reply and a tool result."""

    state_schema = MarkState

    async def awrap_model_call(self, request, handler):
        return ExtendedModelResponse(await handler(request), Command(update={"mark": "from model"}))

    async def awrap_tool_call(self, request, handler):
        return Command(update={"messages": [await handler(request)], "mark": "from tool"})


FAILURES = {"primary": 0}


def primary():
    return CountingModel(key="primary", failures=FAILURES["primary"], profile={"image_inputs": True})


def backup():
    return CountingModel(key="backup", profile={"image_inputs": False})


@agent.model("plain")
def plain_model():
    return primary()


def _packaged(middleware):
    inner = primary()
    return MiddlewareModel(inner=inner, middleware=middleware, profile=inner.profile)


@agent.model("retry")
def retry_model():
    return _packaged(retry())


@agent.model("retry_error")
def retry_error_model():
    return _packaged(retry("error"))


@agent.model("fallback")
def fallback_model():
    return _packaged(ModelFallbackMiddleware(backup()))


@agent.model("command")
def command_model():
    return _packaged(CommandMiddleware())


@agent.tool("commanded")
async def commanded() -> str:
    """Run a tool behind a middleware that returns a Command."""
    async def body() -> str:
        """Do the work."""
        COUNTS["body"] += 1
        return "worked"

    async def handler(request):
        return await request.tool.ainvoke(request.tool_call)

    native = StructuredTool.from_function(coroutine=body, name="body")
    call = {"name": "body", "args": {}, "id": "c", "type": "tool_call"}
    command = await CommandMiddleware().awrap_tool_call(ToolCallRequest(call, native, {}, None), handler)
    return command.update["messages"][-1].text


@agent.hook("test.count_model")
@dataclass(frozen=True)
class CountModelHooks:
    async def before_model(self, context):
        COUNTS["before_model"] += 1
        CAPABILITIES.append((context.model, context.capability_profile))

    async def after_model(self, context):
        COUNTS["after_model"] += 1
