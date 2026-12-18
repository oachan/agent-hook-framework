"""Local reference Workflow and its serialized Activity contracts."""

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from temporalio import workflow
from temporalio.common import RetryPolicy

MODEL_ACTIVITY = "agent.model"
TOOL_ACTIVITY = "agent.tool"


@dataclass
class ModelCall:
    model: str
    messages: list[dict[str, Any]]
    agent_id: str
    system_message: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    parameters: dict[str, Any] | None = None


@dataclass
class ModelOutput:
    response: dict[str, Any] | None
    tool_calls: list[dict[str, Any]]
    usage: dict[str, Any] | None
    provider_metadata: dict[str, Any] | None
    refusal: dict[str, Any] | None
    error: dict[str, Any] | None


@dataclass
class ToolCall:
    tool_name: str
    tool_call_id: str
    arguments: dict[str, Any]
    agent_id: str


@dataclass
class ToolOutput:
    result: Any
    result_metadata: dict[str, Any] | None


@dataclass
class ExampleInput:
    models: list[ModelCall]
    tool: ToolCall | None = None


@dataclass
class ExampleOutput:
    models: list[ModelOutput]
    tool: ToolOutput | None


@workflow.defn
class ExampleWorkflow:
    @workflow.run
    async def run(self, request: ExampleInput) -> ExampleOutput:
        options = {
            "start_to_close_timeout": timedelta(seconds=10),
            "retry_policy": RetryPolicy(initial_interval=timedelta(milliseconds=100), maximum_attempts=2),
        }
        results = []
        for call in request.models:
            results.append(await workflow.execute_activity(MODEL_ACTIVITY, call, result_type=ModelOutput, **options))
        tool = None
        if request.tool is not None:
            tool = await workflow.execute_activity(TOOL_ACTIVITY, request.tool, result_type=ToolOutput, **options)
        return ExampleOutput(results, tool)
