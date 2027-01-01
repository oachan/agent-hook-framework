"""Call the Hook dispatcher from inside an existing Temporal Activity."""

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from typing import Any

from temporalio import activity

from ..core import (
    HookDispatcher,
    ModelRequestContext,
    ModelResponseContext,
    ToolRequestContext,
    ToolResponseContext,
)


def _activity_identity() -> dict[str, str]:
    info = activity.info()
    if info.workflow_run_id is None:
        raise RuntimeError("The Activity must be scheduled by a Workflow")
    # Activity ID is stable across Activity attempts. Run and namespace scope it
    # to a single Workflow run, even when queues or databases are shared.
    invocation_id = json.dumps(
        [info.workflow_namespace, info.workflow_id, info.workflow_run_id, info.activity_id],
        separators=(",", ":"),
    )
    return {"execution_id": info.workflow_run_id, "invocation_id": invocation_id}


class ActivityHooks:
    def __init__(self, dispatcher: HookDispatcher) -> None:
        self._dispatcher = dispatcher

    async def run_model(
        self,
        request: ModelRequestContext,
        invoke: Callable[[ModelRequestContext], Awaitable[ModelResponseContext]],
        *,
        fallbacks: Mapping[str, dict[str, Any]] | None = None,
    ) -> ModelResponseContext:
        from langchain_core.exceptions import ModelRefusalError

        identity = _activity_identity()
        model_profiles = dict(fallbacks or {})
        model_profiles.pop(request.model, None)
        candidates = [(request.model, request.capability_profile), *model_profiles.items()]
        attempted = set()
        refusal = None
        for model, profile in candidates:
            prepared = await self._dispatcher.before_model(
                replace(request, model=model, capability_profile=profile, **identity)
            )
            if prepared.model in attempted:
                continue
            attempted.add(prepared.model)
            try:
                response = await invoke(prepared)
                return await self._dispatcher.after_model(
                    replace(
                        response, agent_id=prepared.agent_id, run_id=prepared.run_id, model=prepared.model, **identity,
                    )
                )
            except ModelRefusalError as exc:
                refusal = exc
        assert refusal is not None
        raise refusal

    async def run_tool(
        self,
        invoke: Callable[[ToolRequestContext], Awaitable[ToolResponseContext]],
        *,
        tool_name: str,
        tool_call_id: str,
        arguments: dict[str, Any],
        agent_id: str | None = None,
        model: str | None = None,
        run_id: str | None = None,
    ) -> ToolResponseContext:
        identity = _activity_identity()
        request = ToolRequestContext(
            arguments,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            invocation_id=identity["invocation_id"],
            execution_id=identity["execution_id"],
            agent_id=agent_id,
            model=model,
            run_id=run_id,
        )
        prepared = await self._dispatcher.before_tool(request)
        response = prepared if isinstance(prepared, ToolResponseContext) else await invoke(prepared)
        return await self._dispatcher.after_tool(
            replace(
                response,
                agent_id=prepared.agent_id,
                tool_name=prepared.tool_name,
                tool_call_id=prepared.tool_call_id,
                arguments=prepared.arguments,
                model=prepared.model,
                run_id=prepared.run_id,
                **identity,
            )
        )
