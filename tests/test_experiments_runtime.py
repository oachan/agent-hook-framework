"""Experiments for issues #2 and #8 on real Temporal and PostgreSQL: memory, subagents, hook-made summaries, and
middleware around the model call. Native runs use Deep Agents in this process. Models are scripts."""

import asyncio
import json
import os
import unittest
from uuid import uuid4

import asyncpg
import experiment_app as extra
import runtime_app as app
from langchain.agents.middleware import ModelFallbackMiddleware
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool

from agent_hook_framework import agent
from agent_hook_framework.core import HookDispatcher
from agent_hook_framework.integrations.deepagents import create_local_agent
from test_agent_runtime import SeparateWorkerCase
from test_local_agent import ScriptedModel, action
from test_portability_runtime import PortabilityRuntimeCase, calls


class ExperimentCase(PortabilityRuntimeCase):
    apps = ["runtime_app", "experiment_app"]

    async def asyncSetUp(self):
        for state in (extra.COUNTS, extra.MEMORY, extra.SUMMARIES, extra.CAPABILITIES):
            state.clear()
        await super().asyncSetUp()

    def requests(self, key):
        return [str(messages) for messages, _ in app.REQUESTS[key]]


class MemoryExperiment(ExperimentCase):
    def remember(self, text):
        return self.script(lambda results: AIMessage(content="done") if results else calls(app.call("remember", key="city", text=text)))

    async def test_memory_reaches_the_next_turn_and_the_next_run_but_not_another_scope(self):
        left, right = (agent.profile(**extra.memory(scope)) for scope in ("user-a", "user-b"))
        writer = self.remember("Taipei")
        await left.run(writer)
        self.assertNotIn("Taipei", self.requests(writer)[0])
        self.assertIn("Remembered:", self.requests(writer)[1])
        reader, other = (self.script(lambda results: AIMessage(content="read")) for _ in range(2))
        await left.run(reader)
        await right.run(other)
        self.assertIn("city: Taipei", self.requests(reader)[0])
        self.assertNotIn("Taipei", self.requests(other)[0])

    async def test_a_repeated_write_is_harmless_only_because_the_key_is_fixed(self):
        await agent.profile(**extra.memory("user-a")).run(self.remember("lost reply"))
        self.assertEqual((extra.COUNTS["remember"], extra.MEMORY), (2, {("user-a", "city"): "lost reply"}))


class SubagentExperiment(ExperimentCase):
    async def test_two_children_from_one_mount_keep_their_context_and_tools_apart(self):
        answer = lambda name: lambda results: (
            AIMessage(content=f"{name}: {results[-1].text}") if results else calls(app.call("lookup", key=name)))
        first, second = self.script(answer("first")), self.script(answer("second"))
        parent = self.script(lambda results: AIMessage(content=" / ".join(item.text for item in results)) if results else calls(
            app.call("task", "one", name="finder", task=f"{first}:x"), app.call("task", "two", name="writer", task=f"{second}:y"),
            app.call("task", "three", name="nobody", task="z"),
        ))
        result = await agent.profile(**extra.subagents({
            "finder": {"description": "finds facts", "tools": ["lookup"]}, "writer": {"description": "writes", "system_prompt": "WRITE"},
        })).run(f"{parent}: private text")
        one, two, three = result.text.split(" / ")
        self.assertIn('"key": "first"', one)
        self.assertEqual(two, "second: Error: lookup is not available.")
        self.assertIn("Available: finder, writer", three)
        self.assertIn("finds facts", self.requests(parent)[0])
        self.assertNotIn("private text", str(self.requests(first) + self.requests(second)))
        self.assertIn("WRITE", self.requests(second)[0])
        self.assertNotIn("WRITE", self.requests(first)[0])


class SubagentInterruption(SeparateWorkerCase):
    async def test_the_parent_ends_unknown_while_the_child_finishes_unnoticed(self):
        hold, reached = self.folder / "calls.hold", self.folder / "calls.reached"
        hold.touch()
        first = self.start_worker("experiment_app")
        marker = uuid4().hex  # Finds the child of this test in the shared database.
        children = {"child": {"description": "slow", "system_prompt": marker, "tools": ["slow_file"]}}
        run = asyncio.create_task(agent.profile(tools=[extra.Task(children)]).run("parent"))
        async with asyncio.timeout(30):
            while not reached.exists():
                await asyncio.sleep(0.05)
        first.kill()
        first.wait()
        hold.unlink()
        self.start_worker("experiment_app")
        with self.assertRaises(agent.RunOutcomeUnknown):
            async with asyncio.timeout(60):
                await run
        database = await asyncpg.connect(os.environ["AGENT_HOOK_STORE"])
        self.addAsyncCleanup(database.close)
        async with asyncio.timeout(40):
            while not await database.fetchval(
                "SELECT count(*) FROM agent_steps s JOIN agent_runs r USING (run_id) "
                "WHERE r.task::text = $1 AND r.spec::text LIKE $2 AND s.message::text LIKE '%child done%'",
                json.dumps("slow-child"), f"%{marker}%",
            ):
                await asyncio.sleep(0.2)


class HookSummaryExperiment(ExperimentCase):
    async def run_script(self, stored, *, fail_at=None):
        extra.COUNTS.clear()
        turn = iter(range(100))

        def reply(results):
            number = next(turn)
            if number == fail_at:
                raise ConnectionError("try again")
            done = number >= (4 if fail_at is None else 5)
            return AIMessage(content="done") if done else calls(app.call("lookup", key="x" * 400))

        key = self.script(reply)
        result = await agent.profile(tools=[app.lookup], hooks=[extra.HookSummary(600, stored)]).run(key)
        self.assertEqual(result.text, "done")
        return extra.COUNTS["summary"]

    async def test_without_a_store_the_hook_pays_again_for_every_request(self):
        without, with_store = await self.run_script(False), await self.run_script(True)
        self.assertEqual((without, with_store), (2, 1))
        # A failed model call after the summary repeats the hook.
        self.assertEqual((await self.run_script(False, fail_at=4), await self.run_script(True, fail_at=4)), (3, 1))


class ModelMiddlewareExperiment(ExperimentCase):
    names = ("primary", "backup", "before_model", "after_model")

    async def asyncSetUp(self):
        extra.FAILURES["primary"] = 2 if "recovers" in self.id() else 9 if "down" in self.id() else 0
        await super().asyncSetUp()

    def counts(self):
        return tuple(extra.COUNTS[name] for name in self.names)

    async def native(self, *middleware, models=None):
        extra.COUNTS.clear()
        model = extra.primary()
        return await create_local_agent(
            model, dispatcher=HookDispatcher([extra.CountModelHooks()]), middleware=list(middleware),
            model_registry={"primary": model, **(models or {})},
        ).ainvoke({"messages": [HumanMessage(content="hello")]}, {"configurable": {"thread_id": "t"}})

    async def packaged(self, model):
        extra.COUNTS.clear()
        try:
            return (await agent.profile(model=model, hooks=[extra.CountModelHooks()]).run("hello")).text
        except agent.AgentError as exc:
            return type(exc).__name__

    async def test_a_model_that_recovers(self):
        state = await self.native(extra.retry())
        self.assertEqual((state["messages"][-1].text, self.counts()), ("answer from primary", (3, 0, 3, 1)))
        self.assertEqual((await self.packaged("retry"), self.counts()), ("answer from primary", (3, 0, 1, 1)))
        # The runtime already retries a model step, and runs the hooks for each attempt.
        self.assertEqual((await self.packaged("plain"), self.counts()), ("answer from primary", (3, 0, 3, 1)))

    async def test_a_model_that_stays_down(self):
        failure = "Model call failed after 3 attempts with ConnectionError: model down"
        state = await self.native(extra.retry())
        self.assertIn(failure, state["messages"][-1].text)
        self.assertEqual(self.counts(), (3, 0, 3, 0))
        # Both sides present the failure as an answer; packaged, it also passes after_model like a real reply.
        self.assertIn(failure, await self.packaged("retry"))
        self.assertEqual(self.counts(), (3, 0, 1, 1))
        self.assertEqual((await self.packaged("retry_error"), self.counts()), ("ModelFailed", (9, 0, 3, 0)))
        self.assertEqual((await self.packaged("plain"), self.counts()), ("ModelFailed", (3, 0, 3, 0)))

    async def test_fallback_when_the_model_is_down(self):
        backup = extra.backup()
        state = await self.native(ModelFallbackMiddleware(backup), models={"backup": backup})
        self.assertEqual((state["messages"][-1].text, self.counts()), ("answer from backup", (1, 1, 2, 1)))
        self.assertEqual([profile["image_inputs"] for _, profile in extra.CAPABILITIES], [True, False])
        extra.CAPABILITIES.clear()
        self.assertEqual((await self.packaged("fallback"), self.counts()), ("answer from backup", (1, 1, 1, 1)))
        # The hooks prepare the request for the primary model and never hear about the backup.
        self.assertEqual([profile["image_inputs"] for _, profile in extra.CAPABILITIES], [True])

    async def test_a_command_changes_native_state_and_is_lost_after_packaging(self):
        def body() -> str:
            """Do the work."""
            return "worked"

        model = ScriptedModel(answers=[action("body", "b"), AIMessage(content="done")])
        state = await create_local_agent(
            model, dispatcher=HookDispatcher(), middleware=[extra.CommandMiddleware()],
            tools=[StructuredTool.from_function(body)],
        ).ainvoke({"messages": [HumanMessage(content="go")]}, {"configurable": {"thread_id": "c"}})
        self.assertEqual((state["messages"][-1].text, state["mark"]), ("done", "from model"))
        self.assertEqual(await self.packaged("command"), "answer from primary")
        key = self.script(lambda results: AIMessage(content=results[-1].text) if results else calls(app.call("commanded")))
        result = await agent.profile(tools=[extra.commanded]).run(key)
        self.assertEqual((result.text, extra.COUNTS["body"]), ("worked", 1))
        self.assertNotIn("from tool", str(result.messages))


if __name__ == "__main__":
    unittest.main()
