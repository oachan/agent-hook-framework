"""Model and tool steps. Content stays in the store; Temporal receives control data and error types only."""

import asyncio
import json
import logging
from typing import Any

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_to_dict,
    messages_from_dict,
)
from pydantic import ValidationError
from temporalio import activity
from temporalio.exceptions import ApplicationError

from ..core import ModelRequestContext, ModelResponseContext, ToolRequestContext, ToolResponseContext
from ..errors import (
    AgentError,
    CapabilityUnavailable,
    HookFailed,
    ModelFailed,
    RunOutcomeUnknown,
    ToolError,
    ToolFailed,
)
from ..integrations.temporal import ActivityHooks
from .catalog import Catalog, ResolvedProfile
from .store import RunStore, Step
from .workflow import HEARTBEAT_INTERVAL, MODEL_ACTIVITY, TOOL_ACTIVITY, ModelDecision, ModelStep, ToolStep

logger = logging.getLogger(__name__)

MAX_TOOL_CALLS = 32
# Repeating these cannot help, or could repeat a side effect.
_FINAL = (CapabilityUnavailable, HookFailed, RunOutcomeUnknown)


class _Rejected(Exception):
    """A tool call that was refused before the tool ran. The model may correct it."""


async def _heartbeat() -> None:
    while True:
        activity.heartbeat()
        await asyncio.sleep(HEARTBEAT_INTERVAL.total_seconds())


class AgentActivities:
    def __init__(self, store: RunStore, catalog: Catalog) -> None:
        self._store = store
        self._catalog = catalog

    @activity.defn(name=MODEL_ACTIVITY)
    async def model(self, step: ModelStep) -> ModelDecision:
        return await self._guard(step.run_id, self._model(step))

    @activity.defn(name=TOOL_ACTIVITY)
    async def tool(self, step: ToolStep) -> None:
        await self._guard(step.run_id, self._tool(step))

    async def _guard(self, run_id: str, work) -> Any:
        """Replace every failure with a content-free one, keeping the detail in the store."""
        beat = asyncio.create_task(_heartbeat())
        try:
            return await work
        except AgentError as exc:
            kind, final, detail = type(exc).__name__, isinstance(exc, _FINAL), str(exc)
            details = (exc.hook, exc.point) if isinstance(exc, HookFailed) else ()
        except Exception as exc:
            kind, final, detail, details = "RuntimeFailed", False, f"{type(exc).__name__}: {exc}", ()
        finally:
            beat.cancel()
        try:
            await self._store.record_error(run_id, detail)
        except Exception as exc:
            logger.error("Could not record the failure of run %s: %s", run_id, type(exc).__name__)
        # Raised outside the except blocks so that Temporal cannot follow the original exception.
        raise ApplicationError(f"{kind} in run {run_id}", *details, type=kind, non_retryable=final)

    async def _model(self, step: ModelStep) -> ModelDecision:
        run = await self._store.read_run(step.run_id)
        profile = self._catalog.resolve(run.spec, step.run_id)
        committed = await self._store.read_step(step.run_id, step.turn, 0)
        if committed is not None:
            # A previous attempt committed the reply but could not report it.
            return self._decide(profile, committed.message)

        history = [message_to_dict(HumanMessage(content=run.task))]
        history += [item.message for item in await self._store.read_steps(step.run_id, before_turn=step.turn)]
        request = ModelRequestContext(
            profile.model,
            self._catalog.models[profile.model].profile or {},
            tuple(history),
            agent_id=run.spec["name"],
            session_id=step.run_id,
            run_id=step.run_id,
            system_message=message_to_dict(SystemMessage(content=profile.instructions)) if profile.instructions else None,
            tools=tuple(tool.schema for tool in profile.tools.values()),
            parameters=profile.parameters,
        )
        response = await ActivityHooks(profile.hooks).run_model(request, self._invoke_model)
        message = _final_message(response, step.turn)
        await self._store.append_step(step.run_id, Step(step.turn, 0, message))
        return self._decide(profile, message)

    @staticmethod
    def _decide(profile: ResolvedProfile, message: dict[str, Any]) -> ModelDecision:
        names = [call["name"] for call in message["data"]["tool_calls"]]
        # A tool outside the profile is refused without running, so repeating that step is safe.
        return ModelDecision([name not in profile.tools or profile.tools[name].idempotent for name in names])

    async def _invoke_model(self, request: ModelRequestContext) -> ModelResponseContext:
        model = self._catalog.models.get(request.model)
        if model is None:
            raise CapabilityUnavailable(f"model {request.model}, selected by a hook, is not installed on the Worker")
        messages = messages_from_dict(list(request.messages))
        if request.system_message is not None:
            messages[:0] = messages_from_dict([request.system_message])
        try:
            bound = model.bind_tools(list(request.tools)) if request.tools else model
            reply = await bound.ainvoke(messages, **(request.parameters or {}))
        except Exception as exc:
            raise ModelFailed(f"Model {request.model} failed: {type(exc).__name__}: {exc}") from exc
        if reply.invalid_tool_calls:
            raise ModelFailed(f"Model {request.model} returned a malformed tool call")
        return ModelResponseContext(
            message_to_dict(reply), tuple(reply.tool_calls), reply.usage_metadata, reply.response_metadata,
        )

    async def _tool(self, step: ToolStep) -> None:
        if await self._store.read_step(step.run_id, step.turn, step.call) is not None:
            return
        run = await self._store.read_run(step.run_id)
        profile = self._catalog.resolve(run.spec, step.run_id)
        reply = await self._store.read_step(step.run_id, step.turn, 0)
        if reply is None:
            raise LookupError("The model reply for this tool call is absent from the store")
        call = reply.message["data"]["tool_calls"][step.call - 1]
        executed = False

        async def invoke(request: ToolRequestContext) -> ToolResponseContext:
            nonlocal executed
            executed = True
            return await self._invoke_tool(profile, request, step.repeatable)

        try:
            if call["name"] not in profile.tools:
                raise _Rejected(f"Error: {call['name']} is not available.")
            response = await ActivityHooks(profile.hooks).run_tool(
                invoke, tool_name=call["name"], tool_call_id=call["id"], arguments=call["args"],
                agent_id=run.spec["name"], model=profile.model, run_id=step.run_id,
            )
            content, status = response.result, (response.result_metadata or {}).get("status", "success")
        except _Rejected as exc:
            content, status = str(exc), "error"
        if not isinstance(content, str):
            try:
                content = json.dumps(content, ensure_ascii=False, allow_nan=False)
            except (TypeError, ValueError) as exc:
                if not executed:
                    raise HookFailed(f"A hook left a result that is not plain data: {exc}", point="after_tool") from exc
                raise RunOutcomeUnknown(f"Tool {call['name']} ran, but its result is not plain data: {exc}") from exc
        message = ToolMessage(
            content=content, name=call["name"], tool_call_id=call["id"], status="error" if status == "error" else "success",
        )
        await self._store.append_step(step.run_id, Step(step.turn, step.call, message_to_dict(message)))

    @staticmethod
    async def _invoke_tool(
        profile: ResolvedProfile, request: ToolRequestContext, repeatable: bool,
    ) -> ToolResponseContext:
        tool = profile.tools.get(request.tool_name)
        if tool is None:
            raise HookFailed(
                f"A hook replaced the tool with {request.tool_name}, which the profile does not allow", point="before_tool",
            )
        if repeatable and not tool.idempotent:
            raise HookFailed(
                f"A hook replaced a repeatable tool with {tool.name}, which is not safe to repeat", point="before_tool",
            )
        unknown = set(request.arguments) - set(tool.native.args)
        if unknown:
            raise _Rejected(f"Error: {tool.name} does not accept {', '.join(sorted(unknown))}.")
        try:
            tool.native.args_schema.model_validate(request.arguments)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in exc.errors())
            raise _Rejected(f"Error: invalid arguments for {tool.name}. {problems}") from exc

        metadata = {"status": "success"}
        try:
            result = await tool.native.ainvoke(request.arguments)
        except ToolError as exc:
            result, metadata = str(exc), {"status": "error"}
        except Exception as exc:
            detail = f"Tool {tool.name} failed: {type(exc).__name__}: {exc}"
            raise (ToolFailed if tool.idempotent else RunOutcomeUnknown)(detail) from exc
        return ToolResponseContext(
            result, tool_name=request.tool_name, tool_call_id=request.tool_call_id,
            invocation_id=request.invocation_id, result_metadata=metadata,
        )


def _final_message(response: ModelResponseContext, turn: int) -> dict[str, Any]:
    """Apply after_model changes and give every tool call a unique ID."""
    try:
        (message,) = messages_from_dict([response.response])
    except Exception as exc:
        raise ModelFailed(f"after_model left an unusable response: {type(exc).__name__}") from exc
    if not isinstance(message, AIMessage):
        raise ModelFailed("after_model must keep an AI message")
    calls = [
        {**call, "id": call.get("id") or f"call_{turn}_{index}"}
        for index, call in enumerate(response.tool_calls, start=1)
    ]
    if len({call["id"] for call in calls}) != len(calls):
        raise ModelFailed("The model repeated a tool call ID")
    if len(calls) > MAX_TOOL_CALLS:
        raise ModelFailed(f"The model requested {len(calls)} tools in one turn; the limit is {MAX_TOOL_CALLS}")
    return message_to_dict(message.model_copy(update={"tool_calls": calls}))
