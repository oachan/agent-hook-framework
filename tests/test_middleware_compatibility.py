import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from deepagents.middleware._prompt_caching import _LazyAnthropicPromptCachingMiddleware
from deepagents.middleware._tool_exclusion import _ToolExclusionMiddleware
from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, message_to_dict, messages_to_dict
from langgraph.prebuilt.tool_node import ToolCallRequest

from agent_hook_framework.core import HookDispatcher, ModelRequestContext, ToolRequestContext
from agent_hook_framework.deepagents_adapter import ToolExcludedError, from_middleware


async def observe_native_request(middleware, request):
    observed = []

    async def capture(projected):
        observed.append(projected)
        return ModelResponse(result=[AIMessage(content="recorded")])

    await middleware.awrap_model_call(request, capture)
    (projection,) = observed
    return projection


class PromptCachingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.anthropic = ChatAnthropic(model="claude-sonnet-4-5", api_key="test-key")
        self.stub = FakeListChatModel(responses=["recorded"])
        self.models = {"anthropic": self.anthropic, "stub": self.stub}
        self.messages = [HumanMessage(content="prompt")]
        self.system = SystemMessage(content="prefix")
        self.context = ModelRequestContext(
            "anthropic",
            self.anthropic.profile or {},
            tuple(messages_to_dict(self.messages)),
            system_message=message_to_dict(self.system),
            tools=({"name": "read", "input_schema": {"type": "object"}},),
            parameters={"temperature": 0},
        )

    async def test_native_parity_after_prompt_injection_and_final_model_selection(self):
        system = SystemMessage(
            id="system-original", additional_kwargs={"source": "application"},
            content=[{"type": "text", "text": "prefix"}, {"type": "text", "text": "added"}],
        )
        middleware = AnthropicPromptCachingMiddleware(ttl="1h", min_messages_to_cache=2)
        native = await observe_native_request(
            middleware,
            ModelRequest(
                model=self.anthropic, messages=self.messages, system_message=system,
                model_settings=self.context.parameters, tools=list(self.context.tools),
            ),
        )
        profile = self.anthropic.profile or {}

        class SelectClaudeAndAppendContext:
            async def before_model(self, context):
                return replace(context, model="anthropic", capability_profile=profile, system_message=message_to_dict(system))

        dispatcher = HookDispatcher([SelectClaudeAndAppendContext(), from_middleware(middleware, models=self.models)])
        original = deepcopy(self.context)
        stub_request = replace(self.context, model="stub", capability_profile=self.stub.profile or {})
        result = await dispatcher.before_model(stub_request)

        self.assertEqual(result.parameters, native.model_settings)
        self.assertEqual(result.tools, tuple(native.tools))
        blocks = result.system_message["data"]["content"]
        self.assertEqual(blocks, native.system_message.content)
        self.assertEqual(result.system_message["data"]["id"], "system-original")
        self.assertEqual(result.system_message["data"]["additional_kwargs"], {"source": "application"})
        self.assertNotIn("cache_control", blocks[0])
        self.assertEqual(blocks[-1]["cache_control"], {"type": "ephemeral", "ttl": "1h"})
        self.assertEqual(self.context, original)
        self.assertEqual(system.content[-1], {"type": "text", "text": "added"})

    async def test_below_threshold_and_non_anthropic_behaviors(self):
        middleware = AnthropicPromptCachingMiddleware(min_messages_to_cache=3, unsupported_model_behavior="raise")
        dispatcher = HookDispatcher([from_middleware(middleware, models=self.models)])
        self.assertEqual(await dispatcher.before_model(self.context), self.context)
        stub_request = replace(self.context, model="stub", capability_profile=self.stub.profile or {})
        with self.assertRaisesRegex(ValueError, "only supports Anthropic"):
            await dispatcher.before_model(stub_request)

        warn = AnthropicPromptCachingMiddleware(unsupported_model_behavior="warn")
        with self.assertWarnsRegex(UserWarning, "only supports Anthropic"):
            self.assertEqual(await HookDispatcher([from_middleware(warn, models=self.models)]).before_model(stub_request), stub_request)
        lazy = _LazyAnthropicPromptCachingMiddleware()
        lazy_hook = HookDispatcher([from_middleware(lazy, models=self.models)])
        self.assertEqual(await lazy_hook.before_model(stub_request), stub_request)
        native = await observe_native_request(lazy, ModelRequest(model=self.anthropic, messages=self.messages))
        result = await lazy_hook.before_model(replace(self.context, system_message=None, parameters=None))
        self.assertEqual(result.parameters, native.model_settings)
        self.assertIsNone(result.system_message)

    def test_rejects_wrong_provider_version_and_lifecycle_middleware(self):
        versions = {"deepagents": "0.7.53", "langchain-anthropic": "1.9.2"}
        with patch("agent_hook_framework.deepagents_adapter.version", side_effect=versions.__getitem__):
            with self.assertRaisesRegex(ValueError, "langchain-anthropic version 1.9.2"):
                from_middleware(AnthropicPromptCachingMiddleware(), models=self.models)
        with self.assertRaisesRegex(TypeError, "PatchToolCallsMiddleware"):
            from_middleware(PatchToolCallsMiddleware(), models=self.models)


class ToolExclusionTests(unittest.IsolatedAsyncioTestCase):
    async def test_filters_injected_schemas_and_blocks_execution_with_native_error_result(self):
        middleware = _ToolExclusionMiddleware(excluded=frozenset({"blocked"}))
        model = FakeListChatModel(responses=["recorded"])
        models = {"model": model}
        keep = {"name": "keep", "input_schema": {"type": "object"}}
        blocked = {"name": "blocked", "input_schema": {"type": "object"}}
        nested = {"type": "function", "function": {"name": "blocked"}}

        class InjectTools:
            async def before_model(self, context):
                return replace(context, tools=(*context.tools, blocked, nested))

        dispatcher = HookDispatcher([InjectTools(), from_middleware(middleware, models=models)])
        context = ModelRequestContext("model", {}, (), tools=(keep,))
        projected = await dispatcher.before_model(context)
        native = await observe_native_request(middleware, ModelRequest(model=model, messages=[], tools=[keep, blocked]))
        self.assertEqual(projected.tools, tuple(native.tools))
        self.assertEqual(context.tools, (keep,))

        async def fail_if_called(request):
            self.fail("Excluded tool reached the executor")

        request = ToolRequestContext({}, tool_name="blocked", tool_call_id="tool-1", invocation_id="run-1")
        native_error = await middleware.awrap_tool_call(
            ToolCallRequest(tool_call={"name": "blocked", "id": "tool-1", "args": {}}, tool=None, state={}, runtime=None),
            fail_if_called,
        )
        with self.assertRaises(ToolExcludedError) as caught:
            await dispatcher.before_tool(request)
            await fail_if_called(request)
        self.assertEqual(caught.exception.to_tool_message(), native_error)
        allowed = replace(request, tool_name="keep")
        self.assertEqual(await dispatcher.before_tool(allowed), allowed)
