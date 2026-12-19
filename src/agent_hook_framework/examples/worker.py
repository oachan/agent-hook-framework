"""Reference Worker with injectable model and tool Activity implementations."""

import asyncio
import json
import sqlite3
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path

from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import message_to_dict, messages_from_dict
from temporalio import activity
from temporalio.client import Client
from temporalio.exceptions import ApplicationError
from temporalio.worker import Worker

from ..core import HookDispatcher, ModelRequestContext, ModelResponseContext, ToolRequestContext, ToolResponseContext
from ..middleware.tool_exclusion import ToolExcludedError
from ..integrations.temporal import ActivityHooks
from .workflow import (
    MODEL_ACTIVITY,
    TOOL_ACTIVITY,
    ExampleWorkflow,
    ModelCall,
    ModelOutput,
    ToolCall,
    ToolOutput,
)


class SqliteNoteTool:
    """A local example whose write and idempotency record share a transaction."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS notes "
                "(invocation_id TEXT PRIMARY KEY, arguments TEXT NOT NULL, result TEXT NOT NULL)"
            )

    async def __call__(self, request: ToolRequestContext) -> ToolResponseContext:
        if request.tool_name != "save_note":
            raise ApplicationError("Unknown tool", type="UnknownTool", non_retryable=True)
        text = request.arguments.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ApplicationError("A note needs text", type="InvalidToolArguments", non_retryable=True)
        result = await asyncio.to_thread(self._save, request.invocation_id, request.arguments, text)
        return ToolResponseContext(
            result,
            tool_name=request.tool_name,
            tool_call_id=request.tool_call_id,
            invocation_id=request.invocation_id,
            result_metadata={"tool": request.tool_name},
        )

    def _save(self, invocation_id: str, arguments: dict, text: str) -> dict:
        encoded = json.dumps(arguments, sort_keys=True, separators=(",", ":"), allow_nan=False)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT arguments, result FROM notes WHERE invocation_id = ?", (invocation_id,)
            ).fetchone()
            if existing is not None:
                if existing[0] != encoded:
                    raise ApplicationError(
                        "Logical invocation already used with different arguments",
                        type="ToolInvocationConflict",
                        non_retryable=True,
                    )
                return json.loads(existing[1])

            result = {"saved": text}
            connection.execute(
                "INSERT INTO notes (invocation_id, arguments, result) VALUES (?, ?, ?)",
                (invocation_id, encoded, json.dumps(result)),
            )
            return result


class ExampleActivities:
    def __init__(self, models: Mapping[str, BaseChatModel], tool: SqliteNoteTool, dispatcher: HookDispatcher) -> None:
        self._models = dict(models)
        self._tool = tool
        self._hooks = ActivityHooks(dispatcher)

    @activity.defn(name=MODEL_ACTIVITY)
    async def model(self, call: ModelCall) -> ModelOutput:
        context = ModelRequestContext(
            call.model,
            self._models[call.model].profile or {},
            tuple(call.messages),
            agent_id=call.agent_id,
            system_message=call.system_message,
            tools=tuple(call.tools or ()),
            parameters=call.parameters,
            session_id=call.session_id,
        )
        try:
            response = await self._hooks.run_model(
                context, self._invoke_model,
                fallbacks={name: self._models[name].profile or {} for name in call.fallback_models or ()},
            )
        except ModelRefusalError as exc:
            raise ApplicationError(str(exc), type="ModelRefusal", non_retryable=True) from exc
        return ModelOutput(
            response.response, list(response.tool_calls), response.usage,
            response.provider_metadata, response.refusal, response.error, response.model,
        )

    async def _invoke_model(self, request: ModelRequestContext) -> ModelResponseContext:
        model = self._models[request.model]
        messages = messages_from_dict(request.messages)
        if request.system_message is not None:
            messages[:0] = messages_from_dict((request.system_message,))
        if request.tools:
            model = model.bind_tools(list(request.tools))
        response = await model.ainvoke(messages, **(request.parameters or {}))
        refusal = response.additional_kwargs.get("refusal")
        return ModelResponseContext(
            message_to_dict(response),
            tuple(response.tool_calls),
            response.usage_metadata,
            response.response_metadata,
            {"provider_refusal": refusal} if refusal is not None else None,
        )

    @activity.defn(name=TOOL_ACTIVITY)
    async def tool(self, call: ToolCall) -> ToolOutput:
        try:
            response = await self._hooks.run_tool(
                self._tool, tool_name=call.tool_name, tool_call_id=call.tool_call_id,
                arguments=call.arguments, agent_id=call.agent_id, model=call.model,
            )
        except ToolExcludedError as exc:
            return ToolOutput(message_to_dict(exc.to_tool_message()), {"status": "error"})
        return ToolOutput(response.result, response.result_metadata)


def create_worker(
    client: Client,
    task_queue: str,
    models: Mapping[str, BaseChatModel],
    tool: SqliteNoteTool,
    dispatcher: HookDispatcher,
) -> Worker:
    activities = ExampleActivities(models, tool, dispatcher)
    return Worker(client, task_queue=task_queue, workflows=[ExampleWorkflow], activities=[activities.model, activities.tool])
