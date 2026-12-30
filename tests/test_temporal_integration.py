import asyncio
import os
import sqlite3
import unittest
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

try:
    from deepagents.middleware import UnsupportedContentMiddleware
    from temporalio import activity
except ModuleNotFoundError as exc:
    if exc.name not in {"deepagents", "temporalio"}:
        raise
    raise unittest.SkipTest("Install the deepagents and temporal extras for Worker integration tests") from exc

from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, message_to_dict, messages_to_dict
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr
from temporalio.client import Client, WorkflowFailureError
from temporalio.exceptions import ApplicationError
from temporalio.testing import WorkflowEnvironment

from agent_hook_framework.core import HookDispatcher, ToolRequestContext
from agent_hook_framework.middleware import from_middleware
from agent_hook_framework.examples.hooks import NoteGuardrail, ObserveCompletion, RetrievalHook
from agent_hook_framework.examples.worker import SqliteNoteTool, create_worker
from agent_hook_framework.examples.workflow import ExampleInput, ExampleWorkflow, ModelCall, ToolCall


class RecordingModel(BaseChatModel):
    _requests: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self):
        return "temporal-test-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._requests.append((messages_to_dict(messages), kwargs))
        response = AIMessage(id="model-response", content="recorded", response_metadata={"finish_reason": "stop"})
        return ChatResult(generations=[ChatGeneration(message=response)])


class WorkerIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.tool = SqliteNoteTool(Path(folder) / "notes.sqlite3")
        self.models = {
            "text": RecordingModel(profile={"image_inputs": False}),
            "vision": RecordingModel(profile={"image_inputs": True}),
        }
        # Use the running service when there is one. Otherwise the SDK downloads a development server.
        address = os.environ.get("TEMPORAL_ADDRESS")
        env = (
            WorkflowEnvironment.from_client(await Client.connect(address)) if address
            else await WorkflowEnvironment.start_local()
        )
        self.env = await self.enterAsyncContext(env)
        self.note = ToolCall("save_note", "call-note", {"text": "hello"}, "agent")

    async def execute(self, request, hooks=()):
        queue = f"hooks-{uuid4().hex}"
        async with create_worker(self.env.client, queue, self.models, self.tool, HookDispatcher(hooks)):
            handle = await self.env.client.start_workflow(
                ExampleWorkflow.run, request, task_queue=queue, id=queue, execution_timeout=timedelta(seconds=20),
            )
            return await handle.result(), await handle.fetch_history()

    def saved_notes(self):
        with closing(sqlite3.connect(self.tool.path)) as connection:
            return connection.execute("SELECT invocation_id, result FROM notes ORDER BY invocation_id").fetchall()

    async def test_zero_hooks_preserve_activity_contract_and_payloads(self):
        messages = [HumanMessage(content="hello")]
        call = ModelCall("text", messages_to_dict(messages), "agent", parameters={"temperature": 0})
        baseline = await self.models["text"].ainvoke(messages, temperature=0)
        result, history = await self.execute(ExampleInput([call], self.note))
        self.assertEqual(result.models[0].response, message_to_dict(baseline))
        self.assertEqual(result.models[0].provider_metadata, {"finish_reason": "stop"})
        self.assertEqual(self.models["text"]._requests[0], self.models["text"]._requests[1])
        self.assertEqual(result.tool.result, {"saved": "hello"})
        self.assertEqual(result.tool.result_metadata, {"tool": "save_note"})
        names = [
            event.activity_task_scheduled_event_attributes.activity_type.name
            for event in history.events if event.HasField("activity_task_scheduled_event_attributes")
        ]
        self.assertEqual(names, ["agent.model", "agent.tool"])

    async def test_after_tool_failure_retries_with_the_same_id_and_one_write(self):
        attempts = []

        class FailOnce:
            async def after_tool(self, context):
                attempts.append((activity.info().attempt, context.invocation_id, context.result))
                if activity.info().attempt == 1:
                    raise ApplicationError("retry after committed write", type="TransientHookFailure")

        result, _ = await self.execute(ExampleInput([], self.note), [FailOnce()])
        self.assertEqual(result.tool.result, {"saved": "hello"})
        self.assertEqual([record[0] for record in attempts], [1, 2])
        self.assertEqual(attempts[0][1:], attempts[1][1:])
        self.assertEqual(self.saved_notes(), [(attempts[0][1], '{"saved": "hello"}')])

    async def test_independent_tool_instances_share_the_deduplication_record(self):
        replay = SqliteNoteTool(self.tool.path)
        request = ToolRequestContext(
            {"text": "once"}, tool_name="save_note", tool_call_id="call", invocation_id="stable",
        )
        first, second = await asyncio.gather(self.tool(request), replay(request))
        self.assertEqual(first, second)
        self.assertEqual(self.saved_notes(), [("stable", '{"saved": "once"}')])
        with self.assertRaises(ApplicationError) as conflict:
            await replay(replace(request, arguments={"text": "different"}))
        self.assertEqual(conflict.exception.type, "ToolInvocationConflict")
        self.assertTrue(conflict.exception.non_retryable)
        self.assertEqual(self.saved_notes(), [("stable", '{"saved": "once"}')])

    async def test_worker_composes_retrieval_guardrail_and_best_effort_observation(self):
        observed = []

        async def retrieve(messages):
            self.assertEqual(messages[-1]["data"]["content"], "Find an example")
            return ["Reference material"]

        async def observe(point, invocation_id):
            observed.append((point, activity.info().attempt, invocation_id))
            raise RuntimeError("observability sink unavailable")

        guard_attempts = []

        class CountingGuardrail(NoteGuardrail):
            async def before_tool(self, context):
                guard_attempts.append(activity.info().attempt)
                await super().before_tool(context)

        hooks = [
            RetrievalHook(retrieve),
            CountingGuardrail(max_length=8),
            ObserveCompletion(observe),
            from_middleware(UnsupportedContentMiddleware(), models=self.models),
        ]
        call = ModelCall(
            "text", messages_to_dict([HumanMessage(content="Find an example")]), "agent",
            system_message=message_to_dict(SystemMessage(content="Existing instructions")),
        )
        with self.assertLogs("agent_hook_framework.examples.hooks", "WARNING") as logs:
            result, _ = await self.execute(ExampleInput([call], self.note), hooks)
        blocks = self.models["text"]._requests[0][0][0]["data"]["content"]
        self.assertEqual([block["text"] for block in blocks], ["Existing instructions", "Retrieved references:\nReference material"])
        self.assertEqual(result.tool.result, {"saved": "hello"})
        self.assertEqual([(point, attempt) for point, attempt, _ in observed], [("after_model", 1), ("after_tool", 1)])
        self.assertEqual(len(logs.records), 2)

        prohibited = replace(self.note, arguments={"text": "too long for note policy"})
        with self.assertRaises(WorkflowFailureError) as failure:
            await self.execute(ExampleInput([], prohibited), hooks)
        self.assertIsInstance(failure.exception.cause.cause, ApplicationError)
        self.assertEqual(failure.exception.cause.cause.type, "NotePolicyRejected")
        self.assertEqual(guard_attempts, [1, 1])
        self.assertEqual(len(self.saved_notes()), 1)

    async def test_registered_adapter_matches_native_requests_after_final_model_selection(self):
        original_image = {"type": "image", "url": "https://example.test/chart.png"}
        messages = [HumanMessage(content=[{"type": "text", "text": "Read this"}, original_image])]
        history = messages_to_dict(messages)
        selected_models = []
        models = self.models

        class SwitchModel:
            async def before_model(self, context):
                selected = {"vision": "text", "text": "vision"}[context.model]
                selected_models.append(selected)
                return replace(context, model=selected, capability_profile=models[selected].profile)

        native = UnsupportedContentMiddleware()
        adapter = from_middleware(native, models=self.models)
        request = ExampleInput([
            ModelCall("vision", history, "agent"), ModelCall("text", history, "agent"),
        ])
        with patch.object(native, "_filter_request", wraps=native._filter_request) as filtering:
            result, _ = await self.execute(request, [SwitchModel(), adapter])
        self.assertEqual(filtering.call_count, 2)
        self.assertEqual(selected_models, ["text", "vision"])
        self.assertEqual(len(result.models), 2)

        async def invoke(request):
            return ModelResponse(result=[await request.model.ainvoke(request.messages)])

        for name, model in models.items():
            with self.subTest(profile=name):
                await native.awrap_model_call(ModelRequest(model=model, messages=messages), invoke)
                observed, expected = model._requests
                self.assertEqual(observed, expected)
                block = observed[0][0]["data"]["content"][1]
                if name == "vision":
                    self.assertEqual(block, original_image)
                else:
                    self.assertIn("does not support image", block["text"])
        self.assertEqual(history[0]["data"]["content"][1], original_image)
