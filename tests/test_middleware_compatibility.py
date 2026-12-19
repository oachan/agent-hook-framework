import unittest
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

from deepagents import HarnessProfile
from deepagents.middleware._prompt_caching import _LazyAnthropicPromptCachingMiddleware
from deepagents.middleware._tool_exclusion import _ToolExclusionMiddleware
from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from langchain.agents.middleware import ModelRefusalMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.chat_models import convert_to_anthropic_tool
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.exceptions import ModelRefusalError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, message_to_dict, messages_to_dict
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.prebuilt.tool_node import ToolCallRequest

from agent_hook_framework.core import HookDispatcher, ModelRequestContext, ModelResponseContext, ToolRequestContext
from agent_hook_framework.middleware import ToolExcludedError, from_middleware, from_tool_exclusion_profiles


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
        with patch("agent_hook_framework.middleware._compat.version", side_effect=versions.__getitem__):
            with self.assertRaisesRegex(ValueError, "langchain-anthropic version 1.9.2"):
                from_middleware(AnthropicPromptCachingMiddleware(), models=self.models)
        with self.assertRaisesRegex(TypeError, "PatchToolCallsMiddleware"):
            from_middleware(PatchToolCallsMiddleware(), models=self.models)

    async def test_registered_tool_cache_matches_native_base_tool_wire_schema(self):
        @tool
        def lookup(query: str) -> str:
            """Look up a local query."""
            return query

        schemas = (*self.context.tools, convert_to_openai_tool(lookup))
        middleware = AnthropicPromptCachingMiddleware(ttl="1h")
        request = ModelRequest(model=self.anthropic, messages=self.messages, tools=[schemas[0], lookup])
        native = await observe_native_request(middleware, request)
        hook = from_middleware(middleware, models=self.models, registered_tools={lookup.name: lookup})
        result = await HookDispatcher([hook]).before_model(replace(self.context, tools=schemas))
        self.assertEqual(result.tools[0], schemas[0])
        self.assertEqual(result.tools[-1], convert_to_anthropic_tool(native.tools[-1]))
        self.assertEqual(result.tools[-1]["cache_control"], {"type": "ephemeral", "ttl": "1h"})
        self.assertNotIn("cache_control", lookup.extras or {})
        self.assertNotIn("cache_control", schemas[-1])

        plain = replace(self.context, model="stub", capability_profile=self.stub.profile or {}, tools=schemas)
        with self.assertWarns(UserWarning):
            self.assertEqual(await HookDispatcher([hook]).before_model(plain), plain)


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

    async def test_selected_model_profile_is_used_for_advertising_and_execution(self):
        class SelectModel:
            async def before_model(self, context):
                return replace(context, model="b")

        profile_hook = from_tool_exclusion_profiles({
            "a": HarnessProfile(excluded_tools=frozenset({"a-only-block"})),
            "b": HarnessProfile(excluded_tools=frozenset({"b-only-block"})),
        })
        dispatcher = HookDispatcher([SelectModel(), profile_hook])
        context = ModelRequestContext("a", {}, (), tools=({"name": "a-only-block"}, {"name": "b-only-block"}))
        selected = await dispatcher.before_model(context)
        self.assertEqual(selected.tools, ({"name": "a-only-block"},))
        request = ToolRequestContext({}, tool_name="b-only-block", tool_call_id="call", invocation_id="tool", model=selected.model)
        with self.assertRaises(ToolExcludedError):
            await dispatcher.before_tool(request)
        self.assertEqual(await dispatcher.before_tool(replace(request, model="a")), replace(request, model="a"))
        with self.assertRaisesRegex(ValueError, "final model identity"):
            await dispatcher.before_tool(replace(request, model=None))


class ModelRefusalTests(unittest.IsolatedAsyncioTestCase):
    async def test_matches_native_refusal_reason_and_leaves_normal_responses_alone(self):
        model = FakeListChatModel(responses=["stub"])
        middleware = ModelRefusalMiddleware()
        message = AIMessage(content_blocks=[{"type": "refusal", "refusal": "cannot provide this output"}])

        async def refuse(request):
            return ModelResponse(result=[message])

        with self.assertRaises(ModelRefusalError) as native:
            await middleware.awrap_model_call(ModelRequest(model=model, messages=[]), refuse)
        dispatcher = HookDispatcher([from_middleware(middleware, models={"model": model})])
        with self.assertRaises(ModelRefusalError) as adapted:
            await dispatcher.after_model(ModelResponseContext(message_to_dict(message)))
        self.assertEqual(str(adapted.exception), str(native.exception))
        self.assertEqual(adapted.exception.raw_message, native.exception.raw_message)
        ordinary = ModelResponseContext(message_to_dict(AIMessage(content="I cannot infer it from that information.")))
        self.assertEqual(await dispatcher.after_model(ordinary), ordinary)

    async def test_simulated_activity_falls_back_and_returns_final_refusal_non_retryably(self):
        try:
            from temporalio.exceptions import ApplicationError
            from temporalio.testing import ActivityEnvironment
        except ModuleNotFoundError as exc:
            if exc.name != "temporalio":
                raise
            self.skipTest("Install the temporal extra for the simulated Activity test")

        from agent_hook_framework.examples.worker import ExampleActivities
        from agent_hook_framework.examples.workflow import ModelCall
        from test_local_agent import ScriptedModel

        refused = AIMessage(content_blocks=[{"type": "refusal", "refusal": "refused by the primary model"}])
        models = {
            "primary": ScriptedModel(answers=[refused, refused]),
            "fallback": ScriptedModel(answers=[AIMessage(content="backup result")]),
        }
        dispatcher = HookDispatcher([from_middleware(ModelRefusalMiddleware(), models=models)])
        activities = ExampleActivities(models, None, dispatcher)
        env = ActivityEnvironment()
        call = ModelCall("primary", [], "agent", fallback_models=["fallback"])
        result = await env.run(activities.model, call)
        self.assertEqual(result.model, "fallback")
        self.assertEqual(result.response["data"]["content"], "backup result")
        with self.assertRaises(ApplicationError) as refusal:
            await env.run(activities.model, replace(call, fallback_models=None))
        self.assertEqual(refusal.exception.type, "ModelRefusal")
        self.assertTrue(refusal.exception.non_retryable)
        self.assertIn("refused by the primary model", str(refusal.exception))
