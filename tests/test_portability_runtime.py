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
from agent_hook_framework.worker import serve


def calls(*items):
    return AIMessage(content="", tool_calls=list(items))


class PortabilityRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ, {"AGENT_HOOK_QUEUE": f"test-{uuid4().hex}"}))
        for state in (app.REQUESTS, app.EVENTS, extra.OFFLOADED, extra.CONTEXTS):
            state.clear()
        self.stop, ready = asyncio.Event(), asyncio.Event()
        self.worker = asyncio.create_task(serve(["runtime_app", "portability_app"], self.stop, ready))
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

    async def test_backend_a_shared_store_leaks_between_runs_unless_a_hook_sets_the_scope(self):
        for scoped, expected in ((False, "report of a"), (True, "same-id is not available")):
            with self.subTest(scoped=scoped):
                extra.OFFLOADED.clear()
                owner = self.script(lambda results: AIMessage(content="kept") if results else calls(
                    app.call("report", "same-id", owner="a")))
                other = self.script(lambda results: AIMessage(content=results[-1].text) if results else calls(
                    app.call("fetch", "f", ref="same-id", scope="guessed" if scoped else "")))
                assistant = agent.profile(tools=[extra.report, extra.fetch], hooks=[extra.Offload(scoped)])
                await assistant.run(f"{owner}: a")
                stolen = await assistant.run(f"{other}: b")
                self.assertEqual(stolen.text, expected)

    async def test_backend_a_scoped_store_still_serves_its_own_run(self):
        own = self.script(lambda results: (
            calls(app.call("report", "r", owner="a")) if not results
            else calls(app.call("fetch", "f", ref="r")) if len(results) == 1 else AIMessage(content=results[-1].text)
        ))
        result = await agent.profile(tools=[extra.report, extra.fetch], hooks=[extra.Offload(True)]).run(f"{own}: a")
        self.assertEqual(result.text, "report of a")
        self.assertIn("stored as r", str(result.messages))


if __name__ == "__main__":
    unittest.main()
