"""Issue #8 inventory on real Temporal and PostgreSQL: what agent.profile() offers in place of the native runtime."""

import asyncio
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

if not {"TEMPORAL_ADDRESS", "AGENT_HOOK_STORE"} <= set(os.environ):
    raise unittest.SkipTest("Set TEMPORAL_ADDRESS and AGENT_HOOK_STORE for runtime tests; see dev.env")

import portability_app as extra
import runtime_app as app
from langchain_core.messages import AIMessage

from agent_hook_framework import agent
from agent_hook_framework.runtime.client import connect
from agent_hook_framework.runtime.config import RuntimeConfig
from agent_hook_framework.runtime.workflow import WORKFLOW, LoopResult, LoopState
from agent_hook_framework.worker import serve


def calls(*items):
    return AIMessage(content="", tool_calls=list(items))


class PortabilityRuntimeCase(unittest.IsolatedAsyncioTestCase):
    apps = ["runtime_app", "portability_app"]

    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ, {"AGENT_HOOK_QUEUE": f"test-{uuid4().hex}"}))
        for state in (app.REQUESTS, app.EVENTS, extra.OFFLOADED, extra.CONTEXTS, extra.TOOL_CONTEXTS):
            state.clear()
        self.stop, ready = asyncio.Event(), asyncio.Event()
        self.worker = asyncio.create_task(serve(self.apps, self.stop, ready))
        started = asyncio.create_task(ready.wait())
        await asyncio.wait({self.worker, started}, return_when=asyncio.FIRST_COMPLETED)
        if self.worker.done():
            self.worker.result()

    async def asyncTearDown(self):
        self.stop.set()
        await self.worker

    def script(self, reply):
        key = uuid4().hex
        app.SCRIPTS[key] = reply
        self.addCleanup(app.SCRIPTS.pop, key)
        return key


class PortabilityRuntimeTests(PortabilityRuntimeCase):
    async def test_history_a_second_run_does_not_continue_the_first(self):
        assistant = agent.profile(hooks=[extra.RecordContexts()])
        await assistant.run("first: remember blue")
        await assistant.run("second: which colour?")
        first, second = extra.CONTEXTS
        self.assertNotEqual(first.session_id, second.session_id)
        self.assertEqual(len(second.messages), 1)
        self.assertNotIn("blue", str(second.messages))

    async def test_subagent_a_tool_can_run_a_child_agent_which_is_a_second_runtime(self):
        child = self.script(lambda results: AIMessage(content="child answer") if results else calls(app.call("lookup", key="k")))
        parent = self.script(lambda results: AIMessage(content="parent answer") if results else calls(
            app.call("delegate", "one", task=f"{child}:1"), app.call("delegate", "two", task=f"{child}:2"),
        ))
        result = await agent.profile(tools=[extra.delegate], hooks=[extra.RecordContexts()]).run(f"{parent}: private text")
        replies = {m["data"]["tool_call_id"]: m["data"]["content"] for m in result.messages if m["type"] == "tool"}
        self.assertEqual(replies, {"one": "child answer", "two": "child answer"})
        self.assertNotIn("private text", str(app.REQUESTS[child]))
        self.assertNotIn("SECRET-ADDRESS", str(result.messages))
        # The hooks of the parent do not follow into the child, and calls of one turn do not overlap.
        self.assertEqual([c.tool_name for c in extra.CONTEXTS if hasattr(c, "tool_name")], ["delegate", "delegate"])
        self.assertEqual([e for e in app.EVENTS if str(e).startswith(("start", "end"))],
                         [f"start {child}:1", f"end {child}:1", f"start {child}:2", f"end {child}:2"])

    async def test_backend_a_shared_store_leaks_between_runs_unless_the_tool_uses_its_run(self):
        for scoped, tool, expected in ((False, extra.fetch, "report of a"), (True, extra.fetch_own, "same-id is not available")):
            with self.subTest(scoped=scoped):
                extra.OFFLOADED.clear()
                owner = self.script(lambda results: AIMessage(content="kept") if results else calls(
                    app.call("report", "same-id", owner="a")))
                other = self.script(lambda results: AIMessage(content=results[-1].text) if results else calls(
                    app.call(tool.__name__, "f", ref="same-id")))
                assistant = agent.profile(tools=[extra.report, tool], hooks=[extra.Offload(scoped)])
                await assistant.run(f"{owner}: a")
                stolen = await assistant.run(f"{other}: b")
                self.assertEqual(stolen.text, expected)

    async def test_backend_a_scoped_store_still_serves_its_own_run(self):
        own = self.script(lambda results: (
            calls(app.call("report", "r", owner="a")) if not results
            else calls(app.call("fetch_own", "f", ref="r")) if len(results) == 1 else AIMessage(content=results[-1].text)
        ))
        result = await agent.profile(tools=[extra.report, extra.fetch_own], hooks=[extra.Offload(True)]).run(f"{own}: a")
        self.assertEqual(result.text, "report of a")
        self.assertIn("stored as r", str(result.messages))


class RunIdentityTests(PortabilityRuntimeCase):
    def keep_then_fetch(self, text):
        return self.script(lambda results: (
            calls(app.call("keep", "k", ref="same", text=text)) if not results
            else calls(app.call("fetch_own", "f", ref="same")) if len(results) == 1 else AIMessage(content=results[-1].text)
        ))

    async def test_concurrent_runs_stay_apart_without_any_hook(self):
        assistant = agent.profile(tools=[extra.Keep("own "), extra.fetch_own])
        reader = self.script(lambda results: AIMessage(content=results[-1].text) if results else calls(
            app.call("fetch_own", "f", ref="same")))
        left, right = await asyncio.gather(assistant.run(self.keep_then_fetch("a")), assistant.run(self.keep_then_fetch("b")))
        self.assertEqual((left.text, right.text), ("own a", "own b"))
        self.assertEqual((await assistant.run(reader)).text, "same is not available")
        self.assertEqual(set(extra.OFFLOADED), {(left.run_id, "same"), (right.run_id, "same")})

    async def test_hooks_tools_and_the_result_share_one_id_that_the_model_never_sees(self):
        key = self.keep_then_fetch("a")
        result = await agent.profile(tools=[extra.Keep(""), extra.fetch_own], hooks=[extra.RecordAllContexts()]).run(key)
        self.assertEqual(len({type(item) for item in extra.CONTEXTS}), 4)
        self.assertEqual({item.run_id for item in extra.CONTEXTS + extra.TOOL_CONTEXTS}, {result.run_id})
        self.assertNotIn(result.run_id, str((app.REQUESTS[key], result.messages)))
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in app.REQUESTS[key][0][1]["tools"]}
        self.assertEqual(set(schemas["keep"]["properties"]), {"ref", "text"})
        self.assertEqual(set(schemas["fetch_own"]["properties"]), {"ref", "limit"})

    async def test_neither_the_model_nor_a_hook_can_choose_the_run(self):
        forged = self.script(lambda results: AIMessage(content=results[-1].text) if results else calls(
            app.call("fetch_own", "f", ref="same", context={"run_id": "another-run"})))
        result = await agent.profile(tools=[extra.fetch_own]).run(forged)
        self.assertEqual(result.text, "Error: fetch_own does not accept context.")
        with self.assertRaisesRegex(agent.HookFailed, "test.change_run@1 .* cannot change call identifiers"):
            await agent.profile(tools=[extra.fetch_own], hooks=[extra.ChangeRun()]).run(forged)
        self.assertEqual(extra.TOOL_CONTEXTS, [])

    async def test_the_id_survives_a_retry(self):
        key = self.script(lambda results: AIMessage(content=results[-1].text) if results else calls(app.call("unstable")))
        result = await agent.profile(tools=[extra.unstable]).run(key)
        self.assertEqual(result.text, "recovered")
        self.assertEqual([item.run_id for item in extra.TOOL_CONTEXTS], [result.run_id] * 2)

    async def test_a_continued_run_finds_its_data_although_the_execution_changed(self):
        replies = iter([
            calls(app.call("keep", "k", ref="same", text="a")), AIMessage(content="first part"),
            calls(app.call("fetch_own", "f", ref="same")), AIMessage(content="second part"),
        ])
        key = self.script(lambda results: next(replies))
        hooks = [extra.RecordAllContexts()]
        result = await agent.profile(tools=[extra.Keep(""), extra.fetch_own], hooks=hooks).run(key)
        # Continue at the next turn under a new execution, as the loop does when its history grows long.
        client = await connect(RuntimeConfig.from_env())
        continued = await client.execute_workflow(
            WORKFLOW, LoopState(result.run_id, 8, next_turn=2), id=uuid4().hex,
            task_queue=os.environ["AGENT_HOOK_QUEUE"], result_type=LoopResult,
        )
        self.assertEqual(continued, LoopResult(3, True))
        fetched = [item.result for item in extra.CONTEXTS if getattr(item, "tool_call_id", "") == "f" and hasattr(item, "result")]
        self.assertEqual(fetched, ["a"])
        self.assertGreater(len({item.execution_id for item in extra.CONTEXTS}), 1)
        self.assertEqual({item.run_id for item in extra.CONTEXTS}, {result.run_id})


if __name__ == "__main__":
    unittest.main()
