"""Run the Hook Core with Deep Agents' native lifecycle in a local harness."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from deepagents import create_deep_agent
from deepagents.middleware._fs_interrupt import _build_interrupt_on_from_permissions
from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware, TodoListMiddleware
from langchain.agents.middleware.types import ExtendedModelResponse, ModelResponse
from langchain_core.messages import AIMessage, ToolMessage, message_to_dict, messages_from_dict, messages_to_dict
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_config
from langgraph.types import Command

from ..core import HookDispatcher, ModelRequestContext, ModelResponseContext, ToolRequestContext, ToolResponseContext
from ..middleware._compat import require_supported_deepagents
from ..middleware.tool_exclusion import ToolExcludedError

_MODEL_METADATA = "agent_hook_framework.model"


class DeepAgentsHooks(AgentMiddleware):
    """Map native model/tool calls into Hook contexts while retaining native state and handlers."""

    def __init__(
        self, dispatcher: HookDispatcher, models: Mapping, *, agent_id: str,
        reviewed_tools: frozenset[str] = frozenset(),
    ) -> None:
        self._dispatcher = dispatcher
        self._models = dict(models)
        self._agent_id = agent_id
        self._reviewed_tools = reviewed_tools

    def _model_key(self, model) -> str:
        for key, instance in self._models.items():
            if model is instance:
                return key
        raise ValueError("The selected Deep Agents model is absent from the Hook registry")

    async def awrap_model_call(self, request, handler):
        config = get_config()
        session_id = config.get("configurable", {}).get("thread_id")
        metadata = config.get("metadata", {})
        model_key = self._model_key(request.model)
        schemas = tuple(tool if isinstance(tool, dict) else convert_to_openai_tool(tool) for tool in request.tools)
        context = ModelRequestContext(
            model_key, request.model.profile or {}, tuple(messages_to_dict(request.messages)),
            system_message=message_to_dict(request.system_message) if request.system_message is not None else None,
            tools=schemas, parameters=request.model_settings, session_id=session_id, agent_id=self._agent_id,
            invocation_id=f"{session_id}:{metadata.get('langgraph_step')}",
        )
        prepared = await self._dispatcher.before_model(context)
        model = self._models[prepared.model]
        if (model.profile or {}) != prepared.capability_profile:
            raise ValueError("Hook capabilities must match the selected model")
        system = None
        if prepared.system_message is not None:
            (system,) = messages_from_dict([prepared.system_message])
        projected_tools = [
            request.tools[schemas.index(schema)] if schema in schemas else schema
            for schema in prepared.tools
        ]
        native_response = await handler(request.override(
            model=model, messages=messages_from_dict(prepared.messages), system_message=system,
            tools=projected_tools, model_settings=prepared.parameters or {},
        ))
        response = native_response.model_response if isinstance(native_response, ExtendedModelResponse) else native_response
        if isinstance(response, AIMessage):
            response = ModelResponse(result=[response])
        if not response.result or not isinstance(response.result[-1], AIMessage):
            return native_response
        message = response.result[-1]
        result = await self._dispatcher.after_model(ModelResponseContext(
            message_to_dict(message), tuple(message.tool_calls), message.usage_metadata,
            message.response_metadata, agent_id=self._agent_id,
            invocation_id=prepared.invocation_id, model=prepared.model,
        ))
        if result.response is None:
            raise ValueError("A native model response requires an AI message")
        (transformed,) = messages_from_dict([result.response])
        if not isinstance(transformed, AIMessage):
            raise TypeError("A native model response requires an AI message")
        transformed = transformed.model_copy(update={
            "tool_calls": list(result.tool_calls), "usage_metadata": result.usage,
            "response_metadata": {**(result.provider_metadata or {}), _MODEL_METADATA: prepared.model},
        })
        response = replace(response, result=[*response.result[:-1], transformed])
        if isinstance(native_response, ExtendedModelResponse):
            return replace(native_response, model_response=response)
        return transformed if isinstance(native_response, AIMessage) else response

    async def awrap_tool_call(self, request, handler):
        call = request.tool_call
        session_id = request.runtime.config.get("configurable", {}).get("thread_id")
        call_id = call["id"]
        model = next((
            message.response_metadata.get(_MODEL_METADATA)
            for message in reversed(request.state["messages"])
            if isinstance(message, AIMessage) and any(item["id"] == call_id for item in message.tool_calls)
        ), None)
        context = ToolRequestContext(
            call["args"], tool_name=call["name"], tool_call_id=call_id,
            invocation_id=f"{session_id}:{call_id}", agent_id=self._agent_id, model=model,
        )
        try:
            prepared = await self._dispatcher.before_tool(context)
        except ToolExcludedError as exc:
            return exc.to_tool_message()
        if isinstance(prepared, ToolResponseContext):
            answer = await self._dispatcher.after_tool(prepared)
            content = answer.result if isinstance(answer.result, str) else json.dumps(answer.result, ensure_ascii=False)
            status = (answer.result_metadata or {}).get("status")
            return ToolMessage(
                content=content, name=call["name"], tool_call_id=call_id, status="error" if status == "error" else "success",
            )
        if prepared.tool_name != call["name"]:
            raise ValueError("A native tool Hook cannot replace the registered tool")
        if call["name"] in self._reviewed_tools and prepared.arguments != call["args"]:
            return ToolMessage(
                content="Tool arguments changed after the review boundary. Set arguments before review.",
                name=call["name"], tool_call_id=call_id, status="error",
            )
        result = await handler(request.override(tool_call={**call, "args": prepared.arguments}))
        if isinstance(result, ToolMessage):
            return await self._tool_result(prepared, result)
        if isinstance(result, Command) and isinstance(result.update, dict):
            messages = result.update.get("messages")
            if isinstance(messages, (list, tuple)):
                transformed = [
                    await self._tool_result(prepared, message)
                    if isinstance(message, ToolMessage) and message.tool_call_id == call_id else message
                    for message in messages
                ]
                return replace(result, update={**result.update, "messages": transformed})
        return result

    async def _tool_result(self, context: ToolRequestContext, message: ToolMessage) -> ToolMessage:
        response = await self._dispatcher.after_tool(ToolResponseContext(
            message.content, arguments=context.arguments, tool_name=context.tool_name, tool_call_id=context.tool_call_id,
            invocation_id=context.invocation_id, agent_id=context.agent_id, model=context.model,
            result_metadata={"status": message.status, "artifact": message.artifact},
        ))
        metadata = response.result_metadata or {}
        return message.model_copy(update={
            "content": response.result, "status": metadata.get("status", message.status),
            "artifact": metadata.get("artifact", message.artifact),
        })


def create_local_agent(
    model, *, dispatcher: HookDispatcher, model_registry: Mapping | None = None,
    agent_id: str = "agent", checkpointer=None, todo: bool = False,
    middleware: Sequence[AgentMiddleware] = (), **options: Any,
):
    """Compose the async Hook bridge and native Deep Agents runtime for local simulation."""
    require_supported_deepagents()
    registry = {"default": model} if model_registry is None else model_registry
    reviews = dict(_build_interrupt_on_from_permissions(options.get("permissions") or [], options.get("backend")))
    reviews.update(options.get("interrupt_on") or {})
    for item in middleware:
        if isinstance(item, HumanInTheLoopMiddleware):
            reviews.update(item.interrupt_on)
    reviewed_tools = frozenset(name for name, review in reviews.items() if review)
    bridge = DeepAgentsHooks(dispatcher, registry, agent_id=agent_id, reviewed_tools=reviewed_tools)
    stack = [*middleware, bridge]
    if todo:
        stack.append(TodoListMiddleware())
    return create_deep_agent(
        model, name=agent_id, middleware=stack,
        checkpointer=InMemorySaver() if checkpointer is None else checkpointer,
        **options,
    )
