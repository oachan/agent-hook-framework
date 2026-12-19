import asyncio
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from deepagents.backends.store import StoreBackend
from deepagents.backends.utils import create_file_data
from deepagents.middleware.memory import MemoryMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_anthropic import ChatAnthropic
from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, message_to_dict, messages_from_dict
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore

from agent_hook_framework.core import HookDispatcher, ModelRequestContext
from agent_hook_framework.middleware import from_middleware
from agent_hook_framework.middleware import load_session_memory


class SessionMemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = InMemoryStore()
        self.models = {"test": FakeListChatModel(responses=["response"])}

    def seed(self, session_id, path, text):
        self.store.put(("memory", session_id), path, create_file_data(text))

    def middleware(self, session_id, sources=None, **options):
        backend = StoreBackend(store=self.store, namespace=lambda _: ("memory", session_id))
        return MemoryMiddleware(backend=backend, sources=sources or ["/AGENTS.md"], **options)

    def context(self, session_id="session-a", model="test", system=None):
        return ModelRequestContext(
            model, self.models[model].profile or {}, (message_to_dict(HumanMessage(content="Hello")),),
            system_message=message_to_dict(system) if system is not None else None,
            session_id=session_id,
        )

    async def native_system(self, middleware, context):
        state = await middleware.abefore_agent({}, Runtime(), {})
        (system,) = messages_from_dict([context.system_message]) if context.system_message is not None else (None,)
        request = ModelRequest(model=self.models[context.model], messages=[], system_message=system, state=state)
        observed = []

        async def capture(projected):
            observed.append(projected.system_message)
            return ModelResponse(result=[AIMessage(content="stub")])

        await middleware.awrap_model_call(request, capture)
        (actual,) = observed
        return actual

    async def test_loads_sources_in_order_once_with_native_prompt_and_no_duplicate(self):
        self.seed("session-a", "/first.md", "one <!-- remove-this-author-note -->")
        self.seed("session-a", "/last.md", "two `<!-- literal -->`")
        middleware = self.middleware("session-a", ["/first.md", "/missing.md", "/last.md"])
        system = SystemMessage(content="Base instructions", id="system-id", additional_kwargs={"origin": "app"})
        base = self.context(system=system)
        original = deepcopy(base)
        native = await self.native_system(middleware, base)

        with patch.object(middleware._backend, "adownload_files", wraps=middleware._backend.adownload_files) as load:
            hook = await load_session_memory(middleware, session_id="session-a", models=self.models)
            dispatcher = HookDispatcher([hook])
            first = await dispatcher.before_model(base)
            second = await dispatcher.before_model(base)
            repeated = await dispatcher.before_model(first)
        load.assert_awaited_once_with(["/first.md", "/missing.md", "/last.md"])
        self.assertEqual(first.system_message, second.system_message)
        self.assertEqual(first, repeated)
        self.assertEqual(base, original)
        self.assertEqual(first.messages, original.messages)
        self.assertEqual(first.system_message["data"]["id"], "system-id")
        self.assertEqual(first.system_message["data"]["additional_kwargs"], {"origin": "app"})
        (projected,) = messages_from_dict([first.system_message])
        self.assertEqual(projected.content_blocks, native.content_blocks)
        text = projected.content_blocks[-1]["text"]
        self.assertLess(text.index("/first.md"), text.index("/last.md"))
        self.assertNotIn("remove-this-author-note", text)
        self.assertIn("<!-- literal -->", text)
        self.assertNotIn("/missing.md", text)

    async def test_concurrent_sessions_use_distinct_namespaces_and_reject_cross_routing(self):
        self.seed("session-a", "/AGENTS.md", "only-session-a")
        self.seed("session-b", "/AGENTS.md", "only-session-b")
        session_ids = ("session-a", "session-b")
        a, b = await asyncio.gather(*(
            load_session_memory(self.middleware(session_id), session_id=session_id, models=self.models)
            for session_id in session_ids
        ))
        projected = await asyncio.gather(*(
            HookDispatcher([hook]).before_model(self.context(session_id))
            for session_id, hook in zip(session_ids, (a, b), strict=True)
        ))
        for result, own, foreign in zip(projected, session_ids, reversed(session_ids), strict=True):
            (system,) = messages_from_dict([result.system_message])
            self.assertIn(f"only-{own}", system.content_blocks[-1]["text"])
            self.assertNotIn(f"only-{foreign}", system.content_blocks[-1]["text"])

        with self.assertRaisesRegex(ValueError, "does not belong"):
            await HookDispatcher([a]).before_model(self.context("session-b"))
        with self.assertRaisesRegex(ValueError, "does not belong"):
            await HookDispatcher([a]).before_model(self.context(None))

        class RewriteSession:
            async def before_model(self, context):
                return replace(context, session_id="session-a")

        with self.assertRaisesRegex(ValueError, "cannot change call identifiers"):
            await HookDispatcher([RewriteSession(), a]).before_model(self.context("session-b"))

    async def test_new_session_snapshot_observes_backend_updates(self):
        self.seed("session-a", "/AGENTS.md", "old snapshot")
        middleware = self.middleware("session-a")
        old = await load_session_memory(middleware, session_id="session-a", models=self.models)
        self.seed("session-a", "/AGENTS.md", "new snapshot")
        new = await load_session_memory(middleware, session_id="session-a", models=self.models)
        for hook, expected in ((old, "old snapshot"), (new, "new snapshot")):
            projected = await HookDispatcher([hook]).before_model(self.context())
            self.assertIn(expected, str(projected.system_message))

    async def test_dynamic_memory_appends_after_stable_anthropic_cache_prefix(self):
        self.models["claude"] = ChatAnthropic(model="claude-sonnet-4-5", api_key="test-key")
        self.seed("session-a", "/AGENTS.md", "session content")
        hook = await load_session_memory(
            self.middleware("session-a", add_cache_control=True), session_id="session-a", models=self.models,
        )
        caching = from_middleware(AnthropicPromptCachingMiddleware(ttl="1h"), models=self.models)
        base = self.context(model="claude", system=SystemMessage(content="stable prompt"))
        result = await HookDispatcher([caching, hook]).before_model(base)
        prefix, memory = result.system_message["data"]["content"]
        self.assertEqual(prefix["text"], "stable prompt")
        self.assertEqual(prefix["cache_control"], {"type": "ephemeral", "ttl": "1h"})
        self.assertEqual(memory["cache_control"], {"type": "ephemeral"})
        self.assertEqual(result.parameters["cache_control"]["ttl"], "1h")
        plain = await HookDispatcher([hook]).before_model(self.context())
        self.assertNotIn("cache_control", plain.system_message["data"]["content"][-1])

    async def test_native_optional_template_and_backend_failures(self):
        middleware = self.middleware("session-a", system_prompt=None)
        base = self.context(system=SystemMessage(content="unchanged"))
        hook = await load_session_memory(middleware, session_id="session-a", models=self.models)
        self.assertEqual(await HookDispatcher([hook]).before_model(base), base)
        with patch.object(middleware._backend, "adownload_files", side_effect=OSError("read failed")):
            with self.assertRaisesRegex(OSError, "read failed"):
                await load_session_memory(middleware, session_id="session-a", models=self.models)

    async def test_reference_activity_propagates_session_id_to_hook(self):
        try:
            from temporalio.testing import ActivityEnvironment
        except ModuleNotFoundError as exc:
            if exc.name != "temporalio":
                raise
            self.skipTest("Install the temporal extra for the simulated Activity test")

        from agent_hook_framework.examples.worker import ExampleActivities, SqliteNoteTool
        from agent_hook_framework.examples.workflow import ModelCall

        class EchoSystem(FakeListChatModel):
            def _call(self, messages, stop=None, run_manager=None, **kwargs):
                return messages[0].content_blocks[-1]["text"]

        self.models["test"] = EchoSystem(responses=["stub"])
        self.seed("session-a", "/AGENTS.md", "activity-only-session-a")
        hook = await load_session_memory(
            self.middleware("session-a"), session_id="session-a", models=self.models,
        )
        with TemporaryDirectory() as folder:
            activities = ExampleActivities(
                self.models, SqliteNoteTool(Path(folder) / "notes.sqlite3"), HookDispatcher([hook]),
            )
            env = ActivityEnvironment()
            call = ModelCall("test", list(self.context().messages), "agent", session_id="session-a")
            output = await env.run(activities.model, call)
            self.assertIn("activity-only-session-a", output.response["data"]["content"])
            with self.assertRaisesRegex(ValueError, "does not belong"):
                await env.run(activities.model, replace(call, session_id="session-b"))
