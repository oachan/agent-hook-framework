"""A frozen stand-in for a platform that owns the agent loop. Cases may change only ``hooks`` and ``tools``.

The contract: at most three model turns, tool calls run in order, and a call that a Hook or tool rejects
returns an error under the same call ID. Hooks see the serialized request and response of each call.
"""

import inspect
import re
from copy import deepcopy
from dataclasses import dataclass, field, replace

from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from agent_hook_framework import (
    HookDispatcher,
    ModelRequestContext,
    ModelResponseContext,
    ToolRequestContext,
    ToolResponseContext,
)

MAX_TURNS = 3


@dataclass
class Trace:
    requests: list[ModelRequestContext] = field(default_factory=list)
    tool_entries: list[tuple[str, dict]] = field(default_factory=list)
    raw_results: list = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    answer: str | None = None


class ProfileDouble:
    def __init__(
        self, model, *, hooks=(), tools=(), system_prompt="Answer briefly.", model_name="stub", capabilities=None,
    ):
        self._model = model
        self._model_name, self._capabilities = model_name, capabilities or {}
        self._dispatcher = HookDispatcher(hooks)
        self._tools = {_name(tool): tool for tool in tools}
        self._schemas = tuple(_schema(name, tool) for name, tool in self._tools.items())
        self._system = {"type": "system", "data": {"content": system_prompt}}

    async def run(self, task: str | list) -> Trace:
        trace = Trace(history=[{"type": "human", "data": {"content": task}}])
        for turn in range(MAX_TURNS):
            request = await self._dispatcher.before_model(ModelRequestContext(
                self._model_name, self._capabilities, tuple(trace.history), system_message=self._system, tools=self._schemas,
                invocation_id=f"model-{turn}",
            ))
            trace.requests.append(deepcopy(request))
            text, calls = self._model(request)
            response = await self._dispatcher.after_model(ModelResponseContext(
                {"type": "ai", "data": {"content": text, "tool_calls": calls}}, tuple(calls),
                invocation_id=request.invocation_id, model=request.model,
            ))
            trace.history.append(response.response)
            if not response.tool_calls:
                trace.answer = response.response["data"]["content"]
                return trace
            if turn + 1 == MAX_TURNS:
                return trace
            for call in response.tool_calls:
                content, status = await self._call_tool(trace, call, response.model)
                trace.history.append({"type": "tool", "data": {
                    "content": content, "name": call["name"], "tool_call_id": call["id"], "status": status,
                }})
        return trace

    async def _call_tool(self, trace, call, model):
        if call["name"] not in self._tools:
            return f"Error: {call['name']} is not a valid tool.", "error"
        try:
            request = await self._dispatcher.before_tool(ToolRequestContext(
                call["args"], tool_name=call["name"], tool_call_id=call["id"], invocation_id=call["id"],
                model=model,
            ))
            trace.tool_entries.append((request.tool_name, request.arguments))
            result = self._tools[request.tool_name](**request.arguments)
            result = await result if inspect.isawaitable(result) else result
            trace.raw_results.append(result)
            response = await self._dispatcher.after_tool(ToolResponseContext(
                result, arguments=request.arguments, tool_name=request.tool_name, tool_call_id=request.tool_call_id,
                invocation_id=request.invocation_id, model=model,
            ))
        except Exception as exc:
            return f"Error: {exc}", "error"
        return response.result, "success"


def _name(tool) -> str:
    """A function's name, or the class name of a configured tool in snake case."""
    return getattr(tool, "__name__", None) or re.sub(r"(?<!^)(?=[A-Z])", "_", type(tool).__name__).lower()


def _schema(name, tool):
    call = tool if inspect.isfunction(tool) else tool.__call__
    return convert_to_openai_tool(StructuredTool.from_function(call, name=name, description=inspect.getdoc(call)))
