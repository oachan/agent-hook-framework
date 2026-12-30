"""Issue #8, wrap middleware: handler calls, errors, and side effects before and after packaging.

Native runs use Deep Agents in this process. Packaged runs use agent.profile() on real Temporal and PostgreSQL.
"""

import asyncio
import json
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

if not {"TEMPORAL_ADDRESS", "AGENT_HOOK_STORE"} <= set(os.environ):
    raise unittest.SkipTest("Set TEMPORAL_ADDRESS and AGENT_HOOK_STORE for runtime tests; see dev.env")

import wrap_app as app
from langchain.agents.middleware import LLMToolEmulator
from langchain_core.messages import HumanMessage

from agent_hook_framework import agent
from agent_hook_framework.worker import serve

EXHAUSTED = "error: Tool 'charge' failed after 3 attempts with ConnectionError: reply lost. Please try again."


class WrapTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ, {"AGENT_HOOK_QUEUE": f"test-{uuid4().hex}"}))
        app.COUNTS.clear()
        self.stop, ready = asyncio.Event(), asyncio.Event()
        self.worker = asyncio.create_task(serve(["wrap_app"], self.stop, ready))
        started = asyncio.create_task(ready.wait())
        await asyncio.wait({self.worker, started}, return_when=asyncio.FIRST_COMPLETED)
        if self.worker.done():
            self.worker.result()

    async def asyncTearDown(self):
        self.stop.set()
        await self.worker

    def counts(self, key):
        """(outer and inner model calls, tool entries, writes)"""
        return tuple(app.COUNTS[key][name] for name in ("model", "tool", "write"))

    def hook_counts(self, key):
        return tuple(app.COUNTS[key][name] for name in ("before_tool", "after_tool"))

    async def native(self, *middleware, **args):
        key = uuid4().hex
        state = await app.native_agent(*middleware, hooks=[app.CountHooks(key)]).ainvoke(
            {"messages": [HumanMessage(content=json.dumps({"args": {"key": key, **args}}))]},
            {"configurable": {"thread_id": key}},
        )
        return key, "paused" if "__interrupt__" in state else state["messages"][-1].text

    async def packaged(self, tool, *hooks, extra=(), **args):
        """Return the answer, or the error that ended the run."""
        name = getattr(tool, "__agent_tool__")
        key = uuid4().hex
        profile = agent.profile(model=app.MODEL, tools=[tool, *extra], hooks=[app.CountHooks(key), *hooks])
        try:
            result = await profile.run(json.dumps({"tool": name, "args": {"key": key, **args}}))
        except agent.AgentError as exc:
            return key, exc
        self.assertEqual(len(result.messages), 4)
        return key, result.text

    async def test_retry_until_success(self):
        for error, writes in (("lost", 3), ("refused", 1)):
            with self.subTest(error=error):
                answer = f"success: charged, write {writes}"
                key, text = await self.native(app.retry(), failures=2, error=error)
                self.assertEqual((text, self.counts(key), self.hook_counts(key)), (answer, (2, 3, writes), (3, 1)))

                # The unchanged middleware inside a tool: same calls and writes, but Hooks see one call.
                key, text = await self.packaged(app.RetryingCharge(), failures=2, error=error)
                self.assertEqual((text, self.counts(key), self.hook_counts(key)), (answer, (2, 3, writes), (1, 1)))

                # Without a wrapper the runtime decides: an ordinary tool gets one attempt and the run ends.
                key, failure = await self.packaged(app.charge_once, failures=2, error=error)
                self.assertIsInstance(failure, agent.RunOutcomeUnknown)
                self.assertEqual((self.counts(key), self.hook_counts(key)), ((1, 1, writes // 3), (1, 0)))
                key, text = await self.packaged(app.charge_repeatable, failures=2, error=error)
                self.assertEqual((text, self.counts(key), self.hook_counts(key)), (answer, (2, 3, writes), (3, 1)))

    async def test_retries_exhausted(self):
        key, text = await self.native(app.retry(), failures=9)
        self.assertEqual((text, self.counts(key), self.hook_counts(key)), (EXHAUSTED, (2, 3, 3), (3, 0)))
        key, text = await self.packaged(app.RetryingCharge(), failures=9)
        self.assertEqual((text, self.counts(key), self.hook_counts(key)), (EXHAUSTED, (2, 3, 3), (1, 1)))
        # The runtime's own retry never gives the model a chance to react.
        key, failure = await self.packaged(app.charge_repeatable, failures=9)
        self.assertIsInstance(failure, agent.ToolFailed)
        self.assertEqual((self.counts(key), self.hook_counts(key)), ((1, 3, 3), (3, 0)))

    async def test_errors_outside_the_retry_policy_propagate_after_one_call(self):
        with self.assertRaisesRegex(ConnectionError, "reply lost"):
            await self.native(app.retry(retry_on=TimeoutError), failures=9)
        (counts,) = app.COUNTS.values()
        self.assertEqual((counts["tool"], counts["write"]), (1, 1))
        key, failure = await self.packaged(app.RetryingCharge(only_timeouts=True), failures=9)
        self.assertIsInstance(failure, agent.RunOutcomeUnknown)
        self.assertEqual(self.counts(key), (1, 1, 1))

    async def test_two_retry_layers_multiply(self):
        with self.assertRaisesRegex(ConnectionError, "reply lost"):
            await self.native(app.retry("error"), failures=99)
        (counts,) = app.COUNTS.values()
        self.assertEqual((counts["tool"], counts["write"]), (3, 3))
        key, failure = await self.packaged(app.RetryingCharge("error"), failures=99)
        self.assertIsInstance(failure, agent.RunOutcomeUnknown)
        self.assertEqual(self.counts(key), (1, 3, 3))
        key, failure = await self.packaged(app.retrying_charge_repeatable, failures=99)
        self.assertIsInstance(failure, agent.ToolFailed)
        self.assertEqual(self.counts(key), (1, 9, 9))

    async def test_a_hook_cannot_retry_what_it_does_not_see(self):
        # An exception skips after_tool, so the Hook never learns about it.
        key, failure = await self.packaged(app.charge_once, app.RetryAfter(), failures=2)
        self.assertIsInstance(failure, agent.RunOutcomeUnknown)
        self.assertEqual((self.counts(key), self.hook_counts(key)), ((1, 1, 1), (1, 0)))
        # A failure the tool reports itself is visible. The Hook repeats it only by importing the tool body.
        key, text = await self.packaged(app.charge_once, app.RetryAfter(), failures=2, error="known")
        self.assertEqual((text, self.counts(key)), ("success: charged, write 3", (2, 3, 3)))
        self.assertEqual(self.hook_counts(key), (1, 1))

    async def test_skipping_the_handler(self):
        key = uuid4().hex
        emulator = LLMToolEmulator(model=app.EmulatorModel(key=key))
        native_key, text = await self.native(emulator)
        self.assertEqual((text, self.counts(native_key)), ("success: emulated", (2, 0, 0)))
        self.assertEqual((app.COUNTS[key]["emulator"], self.hook_counts(native_key)), (1, (0, 0)))

        key, text = await self.packaged(app.emulated_charge)
        self.assertEqual((text, self.counts(key)), ("success: emulated", (2, 0, 0)))
        self.assertEqual((app.COUNTS[key]["emulator"], self.hook_counts(key)), (1, (1, 1)))

        # Hooks alone: refusing ends the run, and replacing the result comes after the write.
        key, failure = await self.packaged(app.charge_once, app.Refuse())
        self.assertIsInstance(failure, agent.HookFailed)
        self.assertEqual(self.counts(key), (1, 0, 0))
        key, text = await self.packaged(app.charge_once, app.Overwrite())
        self.assertEqual((text, self.counts(key)), ("success: canned", (2, 1, 1)))
        # A Hook plus a stand-in tool does skip it.
        key, text = await self.packaged(app.charge_once, app.Substitute(), extra=[app.canned_charge])
        self.assertEqual((text, self.counts(key)), ("success: canned", (2, 0, 0)))

    async def test_a_tool_that_pauses_needs_the_native_runtime(self):
        key, text = await self.native(app.retry(), error="pause")
        self.assertEqual((text, self.counts(key)), ("paused", (1, 1, 0)))
        # Outside a graph the pause is an ordinary error, so the middleware retries it.
        key, text = await self.packaged(app.RetryingCharge(), error="pause")
        self.assertRegex(text, "^error: Tool 'charge' failed after 3 attempts")
        self.assertEqual(self.counts(key), (2, 3, 0))
        # A complete runtime inside the tool does pause, but the run goes on and nobody can resume it.
        key, text = await self.packaged(app.delegated_charge, error="pause")
        self.assertEqual((text, self.counts(key)), ("success: paused", (3, 1, 0)))

    async def test_keeping_the_native_runtime_inside_a_tool_costs_model_calls(self):
        for failures, answer in ((2, "success: success: charged, write 3"), (9, f"success: {EXHAUSTED}")):
            with self.subTest(failures=failures):
                key, text = await self.packaged(app.delegated_charge, failures=failures)
                self.assertEqual((text, self.counts(key), self.hook_counts(key)), (answer, (4, 3, 3), (1, 1)))


if __name__ == "__main__":
    unittest.main()
