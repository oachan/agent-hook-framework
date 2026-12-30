"""End-to-end runs against real Temporal and PostgreSQL services (see compose.yaml and dev.env)."""

import asyncio
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

if not {"TEMPORAL_ADDRESS", "AGENT_HOOK_STORE"} <= set(os.environ):
    raise unittest.SkipTest("Set TEMPORAL_ADDRESS and AGENT_HOOK_STORE for runtime tests; see dev.env")

import runtime_app as app
from langchain_core.messages import AIMessage
from temporalio.client import WorkflowExecutionStatus

from agent_hook_framework import agent
from agent_hook_framework.runtime.client import connect
from agent_hook_framework.runtime.config import RuntimeConfig
from agent_hook_framework.runtime.postgres import ensure_schema
from agent_hook_framework.runtime.workflow import WORKFLOW, LoopResult, LoopState
from agent_hook_framework.worker import serve


class RuntimeTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ, {"AGENT_HOOK_QUEUE": f"test-{uuid4().hex}"}))
        for state in (app.REQUESTS, app.EVENTS, app.TOOL_RUNS):
            state.clear()

    async def handle(self, run_id):
        return (await connect(RuntimeConfig.from_env())).get_workflow_handle(f"agent-run-{run_id}")

    async def activities(self, run_id):
        history = await (await self.handle(run_id)).fetch_history()
        return [
            event.activity_task_scheduled_event_attributes.activity_type.name.rpartition(".")[2]
            for event in history.events if event.HasField("activity_task_scheduled_event_attributes")
        ]


class HostedRunTests(RuntimeTestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.stop, ready = asyncio.Event(), asyncio.Event()
        self.worker = asyncio.create_task(serve(["runtime_app"], self.stop, ready))
        started = asyncio.create_task(ready.wait())
        await asyncio.wait({self.worker, started}, return_when=asyncio.FIRST_COMPLETED)
        if self.worker.done():
            self.worker.result()

    async def asyncTearDown(self):
        self.stop.set()
        await self.worker

    def script(self, *replies):
        """Reply by the number of tool results seen so far; the last reply repeats."""
        key = uuid4().hex
        app.SCRIPTS[key] = lambda results: replies[min(len(results), len(replies) - 1)]
        self.addCleanup(app.SCRIPTS.pop, key)
        return key

    async def test_direct_answer_uses_one_model_call(self):
        result = await agent.profile().run("hello: there")
        self.assertEqual((result.text, result.turns), ("answer:hello", 1))
        self.assertEqual(await self.activities(result.run_id), ["model"])
        self.assertEqual([item["type"] for item in result.messages], ["human", "ai"])

    async def test_tool_result_reaches_the_next_turn_with_the_same_call_id(self):
        app.FACTS["A123"] = fact = uuid4().hex
        key = uuid4().hex
        app.SCRIPTS[key] = lambda results: (
            AIMessage(content=results[-1].text) if results
            else AIMessage(content="", tool_calls=[app.call("lookup", "call-A", key="A123")])
        )
        result = await agent.profile(system_prompt="Be exact.", skills=["brief"], tools=[app.lookup]).run(key)
        self.assertIn(fact, result.text)
        self.assertEqual(await self.activities(result.run_id), ["model", "tool", "model"])
        for messages, options in app.REQUESTS[key]:
            self.assertEqual([m["data"]["content"] for m in messages if m["type"] == "system"], ["Be exact.\n\nAnswer briefly."])
            self.assertEqual([tool["function"]["name"] for tool in options["tools"]], ["lookup"])
        self.assertEqual(app.REQUESTS[key][1][0][-1]["data"]["tool_call_id"], "call-A")

    async def test_hooks_run_in_order_and_profiles_stay_separate(self):
        lookup = AIMessage(content="", tool_calls=[app.call("lookup", key="x")])
        traced = self.script(lookup, AIMessage(content="ok"))
        await agent.profile(tools=[app.lookup], hooks=[app.Trace()]).run(traced)
        self.assertEqual(app.EVENTS, [
            "before_model", "model", "after_model", "before_tool", "tool", "after_tool",
            "before_model", "model", "after_model",
        ])
        app.EVENTS.clear()
        masked, plain = self.script(lookup, AIMessage(content="ok")), self.script(lookup, AIMessage(content="ok"))
        await asyncio.gather(
            agent.profile(tools=[app.lookup], hooks=[app.Mask(), app.Audit()]).run(masked),
            agent.profile(tools=[app.lookup]).run(plain),
        )
        self.assertEqual([item for item in app.EVENTS if isinstance(item, tuple)], [("audit", "***")])
        seen = {key: app.REQUESTS[key][1][0][-1]["data"]["content"] for key in (masked, plain)}
        self.assertNotIn("SECRET-ADDRESS", seen[masked])
        self.assertNotIn("changed by observer", seen[masked])
        self.assertIn("SECRET-ADDRESS", seen[plain])

    async def test_one_tool_keeps_separate_settings_per_profile(self):
        read = AIMessage(content="", tool_calls=[app.call("read_document", name="brief")])
        allowed, denied = self.script(read, AIMessage(content="ok")), self.script(read, AIMessage(content="ok"))
        await asyncio.gather(
            agent.profile(tools=[app.ReadDocument(["brief"])]).run(allowed),
            agent.profile(tools=[app.ReadDocument(["other"])]).run(denied),
        )
        results = {key: app.REQUESTS[key][1][0][-1]["data"] for key in (allowed, denied)}
        self.assertEqual((results[allowed]["content"], results[allowed]["status"]), ("full text of brief", "success"))
        self.assertEqual((results[denied]["content"], results[denied]["status"]), ("brief is not allowed", "error"))

    async def test_refused_calls_never_run_and_the_model_can_continue(self):
        key = self.script(
            AIMessage(content="", tool_calls=[
                app.call("write", "a", text="no"), app.call("lookup", "b"), app.call("lookup", "c", key="x", extra=1),
                app.call("lookup", "d", key="x"),
            ]),
            AIMessage(content="ok"),
        )
        app.SCRIPTS[key] = lambda results, first=app.SCRIPTS[key]: first(results[:1])
        await agent.profile(tools=[app.lookup]).run(key)
        results = [item["data"] for item in app.REQUESTS[key][1][0] if item["type"] == "tool"]
        self.assertEqual([item["tool_call_id"] for item in results], ["a", "b", "c", "d"])
        self.assertEqual([item["status"] for item in results], ["error", "error", "error", "success"])
        self.assertEqual(dict(app.TOOL_RUNS), {"lookup": 1})

    async def test_turn_limit_does_not_run_the_last_tools(self):
        key = self.script(AIMessage(content="", tool_calls=[app.call("lookup", key="x")]))
        with self.assertRaises(agent.TurnLimitExceeded) as failure:
            await agent.profile(tools=[app.lookup], max_turns=2).run(key)
        self.assertEqual((len(app.REQUESTS[key]), app.TOOL_RUNS["lookup"]), (2, 1))
        # A run continued as new starts at a later turn and keeps the original budget.
        client = await connect(RuntimeConfig.from_env())
        result = await client.execute_workflow(
            WORKFLOW, LoopState(failure.exception.run_id, 2, next_turn=1), id=uuid4().hex,
            task_queue=os.environ["AGENT_HOOK_QUEUE"], result_type=LoopResult,
        )
        self.assertEqual((result, app.TOOL_RUNS["lookup"]), (LoopResult(1, False), 1))

    async def test_hook_failures_name_the_hook_and_never_repeat_the_tool(self):
        write = AIMessage(content="", tool_calls=[app.call("write", text="SECRET-ARGUMENT")])
        for hook, label, point, runs in (
            (app.Fail("before_tool"), "test.fail@1", "before_tool", 0),
            (app.Fail("after_tool"), "test.fail@1", "after_tool", 1),
            (app.SwapTool("lookup"), "", "before_tool", 0),
        ):
            with self.subTest(hook=hook):
                app.TOOL_RUNS.clear()
                with self.assertRaises(agent.HookFailed) as failure:
                    await agent.profile(tools=[app.write], hooks=[hook]).run(self.script(write))
                self.assertEqual((failure.exception.hook, failure.exception.point), (label, point))
                self.assertEqual(sum(app.TOOL_RUNS.values()), runs)
                await self.assert_no_content(failure.exception.run_id)

    async def test_a_hook_can_answer_a_call_so_that_the_tool_never_runs(self):
        write = AIMessage(content="", tool_calls=[app.call("write", "call-W", text="x")])
        for mode, hooks, content, status in (
            ("reject", [app.Watch()], "the limit is 100", "error"),
            ("respond", [app.Mask(), app.Watch()], '{"value": "cached", "address": "***"}', "success"),
        ):
            with self.subTest(mode=mode):
                app.EVENTS.clear()
                key = self.script(write, AIMessage(content="ok"))
                result = await agent.profile(tools=[app.write], hooks=[app.Answer(mode), *hooks]).run(key)
                self.assertEqual(result.text, "ok")
                reply = app.REQUESTS[key][1][0][-1]["data"]
                self.assertEqual((reply["tool_call_id"], reply["content"], reply["status"]), ("call-W", content, status))
                (watched,) = [item for item in app.EVENTS if item != "model"]  # No later before_tool.
                self.assertEqual(watched[1], {"status": status, "tool_executed": False})
                self.assertEqual(app.TOOL_RUNS["write"], 0)

    async def test_a_hook_that_fails_instead_of_answering_is_named_and_ends_the_run(self):
        write = AIMessage(content="", tool_calls=[app.call("write", text="x")])
        for mode, message in (("crash", "policy service down"), ("invalid", "not JSON serializable")):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(agent.HookFailed, message) as failure:
                    await agent.profile(tools=[app.write], hooks=[app.Answer(mode), app.Watch()]).run(self.script(write))
                self.assertEqual((failure.exception.hook, failure.exception.point), ("test.answer@1", "before_tool"))
                self.assertEqual(app.TOOL_RUNS["write"], 0)

    async def test_only_repeatable_tools_are_retried(self):
        write = self.script(AIMessage(content="", tool_calls=[app.call("write", text="explode")]))
        with self.assertRaisesRegex(agent.RunOutcomeUnknown, "SECRET-TOOL-ERROR") as failure:
            await agent.profile(tools=[app.write]).run(write)
        await self.assert_no_content(failure.exception.run_id)
        flaky = self.script(AIMessage(content="", tool_calls=[app.call("flaky")]))
        with self.assertRaisesRegex(agent.ToolFailed, "still down"):
            await agent.profile(tools=[app.flaky]).run(flaky)
        self.assertEqual(dict(app.TOOL_RUNS), {"write": 1, "flaky": 3})

    async def test_history_holds_no_content(self):
        key = self.script(
            AIMessage(content="SECRET-REPLY", tool_calls=[app.call("lookup", key="SECRET-ARGUMENT")]),
            AIMessage(content="SECRET-ANSWER"),
        )
        result = await agent.profile(system_prompt="SECRET-PROMPT", tools=[app.lookup]).run(f"{key}:SECRET-TASK \x00")
        self.assertEqual(result.text, "SECRET-ANSWER")
        await self.assert_no_content(result.run_id)

    async def assert_no_content(self, run_id):
        history = (await (await self.handle(run_id)).fetch_history()).to_json()
        # Payloads are Base64 in the JSON form, so search the decoded bytes as well.
        import base64
        import re

        decoded = b"".join(
            base64.b64decode(item) for item in re.findall(r'"data":\s*"([A-Za-z0-9+/=]*)"', history)
        )
        self.assertIn(run_id.encode(), decoded)
        self.assertNotIn("SECRET", history)
        self.assertNotIn(b"SECRET", decoded)


class SeparateWorkerCase(RuntimeTestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        await ensure_schema(os.environ["AGENT_HOOK_STORE"])

    def start_worker(self, module="runtime_app"):
        env = {
            **os.environ, "RUNTIME_TEST_FILE": str(self.folder / "calls"),
            "PYTHONPATH": os.pathsep.join([str(Path(__file__).parent), str(self.folder), *sys.path]),
        }
        process = subprocess.Popen(
            [sys.executable, "-m", "agent_hook_framework.worker", "--app", module], env=env, stderr=subprocess.DEVNULL,
        )
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process


class WorkerLifecycleTests(SeparateWorkerCase):
    async def test_run_without_a_worker_fails_and_is_not_left_behind(self):
        with patch.dict(os.environ, {"AGENT_HOOK_START_TIMEOUT": "1"}):
            with self.assertRaisesRegex(agent.RuntimeUnavailable, "nothing was executed") as failure:
                await agent.profile().run("hello")
        description = await (await self.handle(failure.exception.run_id)).describe()
        self.assertEqual(description.status, WorkflowExecutionStatus.TERMINATED)

    async def test_worker_reports_an_unreachable_store(self):
        with patch.dict(os.environ, {"AGENT_HOOK_STORE": "postgresql://user:SECRET@127.0.0.1:1/none"}):
            with self.assertRaisesRegex(agent.RuntimeUnavailable, "run store: ConnectionRefusedError") as failure:
                await serve(["runtime_app"], asyncio.Event())
        self.assertNotIn("SECRET", str(failure.exception))

    async def test_worker_without_the_hook_stops_before_the_model(self):
        (self.folder / "bare_app.py").write_text(
            "from agent_hook_framework import agent\n\n\n@agent.model('default')\ndef build():\n    return None\n"
        )
        self.start_worker("bare_app")
        with self.assertRaisesRegex(agent.CapabilityUnavailable, r"hooks\[0\] test\.mask@1 is not installed") as failure:
            await agent.profile(hooks=[app.Mask()]).run("hello")
        self.assertEqual(await self.activities(failure.exception.run_id), ["model"])

    async def test_run_continues_on_a_new_worker_without_repeating_the_tool(self):
        hold, reached = self.folder / "calls.hold", self.folder / "calls.reached"
        hold.touch()
        first = self.start_worker()
        run = asyncio.create_task(agent.profile(tools=[app.touch_file], hooks=[app.PauseSecondTurn()]).run("touch"))
        async with asyncio.timeout(30):
            while not reached.exists():
                await asyncio.sleep(0.05)
        first.kill()
        first.wait()
        hold.unlink()
        # Temporal retries the lost model step once its heartbeat times out.
        self.start_worker()
        async with asyncio.timeout(60):
            result = await run
        self.assertEqual(result.text, "done:touched")
        self.assertEqual((self.folder / "calls").read_text(), "tool\n")
        # Both Workers saw the same task.
        self.assertEqual((self.folder / "calls.runs").read_text().split(), [result.run_id] * 2)

    async def test_cancelling_the_caller_cancels_the_run(self):
        run = asyncio.create_task(agent.profile().run("hello"))
        client = await connect(RuntimeConfig.from_env())
        query = f"TaskQueue = '{os.environ['AGENT_HOOK_QUEUE']}'"
        async with asyncio.timeout(20):
            while not (found := [item async for item in client.list_workflows(query)]):
                await asyncio.sleep(0.1)
        run.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await run
        history = await client.get_workflow_handle(found[0].id).fetch_history()
        self.assertTrue(any(event.HasField("workflow_execution_cancel_requested_event_attributes") for event in history.events))


if __name__ == "__main__":
    unittest.main()
