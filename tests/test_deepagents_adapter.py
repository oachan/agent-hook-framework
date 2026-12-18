import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from deepagents.middleware import UnsupportedContentMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    message_to_dict,
    messages_from_dict,
    messages_to_dict,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from agent_hook_framework.core import HookDispatcher, ModelRequestContext
from agent_hook_framework.deepagents_adapter import from_middleware


IMAGE = {"type": "image", "url": "https://example.test/plot.png"}
TEXT_BEFORE = {"type": "text", "text": "Read the chart."}
TEXT_AFTER = {"type": "text", "text": "Keep this note."}


class RecordingModel(BaseChatModel):
    _requests: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self):
        return "poc-recording-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self._requests.append((messages_to_dict(messages), kwargs))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Recorded"))])


class UnsupportedContentPoCTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.models = {
            "text": RecordingModel(profile={"image_inputs": False}),
            "vision": RecordingModel(profile={"image_inputs": True, "image_tool_message": False}),
            "unknown": RecordingModel(),
        }
        self.messages = [
            HumanMessage(id="human-1", content=[TEXT_BEFORE, IMAGE, TEXT_AFTER]),
            AIMessage(content="A tool returned another image."),
            ToolMessage(
                content=[IMAGE],
                tool_call_id="read-1",
                additional_kwargs={"read_file_path": "chart.png"},
            ),
        ]
        self.history = tuple(messages_to_dict(self.messages))
        self.system = SystemMessage(content=[{"type": "text", "text": "Be brief."}])
        self.tools = ({"type": "function", "function": {"name": "read_chart"}},)
        self.parameters = {"temperature": 0}

    def context(self, selected):
        return ModelRequestContext(
            selected,
            self.models[selected].profile or {},
            self.history,
            system_message=message_to_dict(self.system),
            tools=self.tools,
            parameters=self.parameters,
            provider_extensions={"test": {"trace": "example"}},
        )

    async def record_native(self, selected):
        async def invoke(request):
            response = request.model.invoke(
                [request.system_message, *request.messages],
                tools=request.tools,
                **request.model_settings,
            )
            return ModelResponse(result=[response])

        model = self.models[selected]
        await UnsupportedContentMiddleware().awrap_model_call(
            ModelRequest(
                model=model,
                messages=self.messages,
                system_message=self.system,
                tools=list(self.tools),
                model_settings=self.parameters,
            ),
            invoke,
        )
        return model._requests[-1]

    def record_projection(self, context):
        model = self.models[context.model]
        model.invoke(
            messages_from_dict((context.system_message, *context.messages)),
            tools=list(context.tools),
            **context.parameters,
        )
        return model._requests[-1]

    async def test_native_parity_and_history_reuse_across_profiles(self):
        dispatcher = HookDispatcher([
            from_middleware(UnsupportedContentMiddleware(), models=self.models)
        ])
        original = deepcopy(self.history)
        for selected in ("text", "vision", "unknown"):
            with self.subTest(selected=selected):
                context = self.context(selected)
                projection = await dispatcher.before_model(context)
                self.assertEqual(self.record_projection(projection), await self.record_native(selected))
                self.assertEqual(replace(projection, messages=context.messages), context)
                self.assertEqual(self.history, original)
                self.assertEqual(tuple(messages_to_dict(self.messages)), original)
                human, _, tool = projection.messages
                blocks = human["data"]["content"]
                self.assertEqual([blocks[0], blocks[2]], [TEXT_BEFORE, TEXT_AFTER])
                self.assertEqual(human["data"]["id"], "human-1")
                self.assertEqual(tool["data"]["tool_call_id"], "read-1")
                if selected == "text":
                    self.assertEqual(blocks[1]["type"], "text")
                    self.assertIn("does not support image", blocks[1]["text"])
                else:
                    self.assertEqual(blocks[1], IMAGE)
                tool_block = tool["data"]["content"][0]
                if selected == "unknown":
                    self.assertEqual(tool_block, IMAGE)
                else:
                    self.assertIn("chart.png", tool_block["text"])

    async def test_adapter_runs_once_after_model_selection(self):
        vision = self.models["vision"]

        class SelectVision:
            async def before_model(self, context):
                return replace(context, model="vision", capability_profile=vision.profile)

        middleware = UnsupportedContentMiddleware()
        dispatcher = HookDispatcher([SelectVision(), from_middleware(middleware, models=self.models)])
        with patch.object(middleware, "_filter_request", wraps=middleware._filter_request) as native_filter:
            result = await dispatcher.before_model(self.context("text"))
        native_filter.assert_called_once()
        self.assertIs(native_filter.call_args.args[0].model, vision)
        self.assertEqual(result.messages[0]["data"]["content"][1], IMAGE)

    async def test_registry_rejects_missing_model_and_stale_profile(self):
        dispatcher = HookDispatcher([
            from_middleware(UnsupportedContentMiddleware(), models=self.models)
        ])
        with self.assertRaisesRegex(ValueError, "absent"):
            await dispatcher.before_model(replace(self.context("text"), model="missing"))
        with self.assertRaisesRegex(ValueError, "differs"):
            await dispatcher.before_model(replace(self.context("text"), capability_profile={}))

    def test_registration_rejects_unsupported_class_and_version(self):
        class CustomMiddleware(UnsupportedContentMiddleware):
            pass

        with self.assertRaisesRegex(TypeError, "CustomMiddleware"):
            from_middleware(CustomMiddleware(), models=self.models)
        with patch("agent_hook_framework.deepagents_adapter.version", return_value="0.8.0"):
            with self.assertRaisesRegex(ValueError, "0.8.0"):
                from_middleware(UnsupportedContentMiddleware(), models=self.models)
