"""Issue #17: MCP tools through agent.profile().run(), with real MCP connections, Temporal, and PostgreSQL."""

import asyncio
import json
import os
import unittest
from dataclasses import dataclass, replace
from unittest.mock import patch
from uuid import uuid4

if not {"TEMPORAL_ADDRESS", "AGENT_HOOK_STORE"} <= set(os.environ):
    raise unittest.SkipTest("Set TEMPORAL_ADDRESS and AGENT_HOOK_STORE for runtime tests; see dev.env")

from test_mcp import McpTestCase  # First: it skips this module, too, when the mcp extra is absent.

import asyncpg
import runtime_app as app
from langchain_core.messages import AIMessage
from mcp import Client
from mcp.client.oauth import BearerAuth
from mcp_types import INVALID_PARAMS, METHOD_NOT_FOUND

from agent_hook_framework import agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.examples.order_support.orders import ORDERS
from agent_hook_framework.mcp import mcp_tools
from agent_hook_framework.runtime.client import connect
from agent_hook_framework.runtime.config import RuntimeConfig
from agent_hook_framework.runtime.registry import SOURCES
from agent_hook_framework.skills import Skill, Skills, skills
from agent_hook_framework.worker import serve

LOCAL_CALLS = []


@agent.tool("lookup_order", idempotent=True)
async def lookup_order(order_id: str) -> dict:
    """查詢一筆訂單的狀態與地址。"""
    LOCAL_CALLS.append(order_id)
    if order_id not in ORDERS:
        raise agent.ToolError(f"找不到訂單 {order_id}")
    return {"order_id": order_id, **ORDERS[order_id]}


@agent.hook("test.upper_order")
@dataclass(frozen=True)
class UpperOrder:
    async def before_tool(self, context):
        return replace(context, arguments={"order_id": context.arguments["order_id"].upper()})


@agent.hook("test.call_ids")
@dataclass(frozen=True)
class CallIds:
    async def before_tool(self, context):
        app.EVENTS.append(("before", context.tool_call_id, context.arguments))

    async def after_tool(self, context):
        app.EVENTS.append(("after", context.tool_call_id, context.result))


@agent.hook("test.cancel_instead")
@dataclass(frozen=True)
class CancelInstead:
    async def before_tool(self, context):
        return replace(context, tool_name="cancel_order")


class McpRunTests(McpTestCase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.enterContext(patch.dict(os.environ, {"AGENT_HOOK_QUEUE": f"test-{uuid4().hex}"}))
        for state in (app.REQUESTS, app.EVENTS, LOCAL_CALLS):
            state.clear()
        self.stop, ready = asyncio.Event(), asyncio.Event()
        self.worker = asyncio.create_task(serve(["runtime_app", "test_mcp_runtime"], self.stop, ready))
        started = asyncio.create_task(ready.wait())
        await asyncio.wait({self.worker, started}, return_when=asyncio.FIRST_COMPLETED)
        if self.worker.done():
            self.worker.result()
        self.addAsyncCleanup(self.stop_worker)

    async def stop_worker(self):
        self.stop.set()
        await self.worker

    def ask(self, tool, call_id="call-1", **arguments):
        """A task whose model calls one tool and then repeats its result."""
        key = uuid4().hex
        app.SCRIPTS[key] = lambda results: (
            AIMessage(content=f"answer: {results[-1].text}") if results
            else AIMessage(content="", tool_calls=[app.call(tool, call_id, **arguments)])
        )
        self.addCleanup(app.SCRIPTS.pop, key)
        return key

    async def profile(self, server, *hooks, only=None, repeatable=("lookup_order",)):
        return agent.profile(**combine(await mcp_tools(server, only=only, repeatable=repeatable), hooks=hooks))

    async def test_same_conversation_as_a_local_tool_with_hooks_in_the_same_order(self):
        watch = [app.Trace(), UpperOrder(), CallIds()]
        for order_id, hooks, answer in (("a123", [app.Mask(), *watch], "***"), ("missing", watch, "找不到訂單 MISSING")):
            seen = []
            for tools in ({"tools": [lookup_order]}, await mcp_tools(self.writer, only=["lookup_order"])):
                app.EVENTS.clear()
                key = self.ask("lookup_order", "call-A", order_id=order_id)
                result = await agent.profile(**combine(tools, hooks=hooks)).run(key)
                (schema,) = app.REQUESTS[key][0][1]["tools"]
                seen.append({
                    "messages": [
                        (m["type"], m["data"]["content"], m["data"].get("tool_call_id"), m["data"].get("status"))
                        for m in result.messages[1:]
                    ],
                    "events": list(app.EVENTS), "turns": result.turns,
                    "tool": (schema["function"]["name"], schema["function"]["description"], schema["function"]["parameters"]["required"]),
                })
            with self.subTest(order_id):
                self.assertEqual(seen[0], seen[1])
                self.assertEqual([event for event in seen[1]["events"] if isinstance(event, str)], [
                    "before_model", "model", "after_model", "before_tool", "after_tool", "before_model", "model", "after_model",
                ])
                self.assertIn(("before", "call-A", {"order_id": order_id.upper()}), seen[1]["events"])
                self.assertEqual(seen[1]["messages"][1][2], "call-A")
                self.assertIn(answer, result.text)
                self.assertNotIn("測試路", str(seen[1]))
        self.assertEqual((LOCAL_CALLS, self.server.calls["lookup_order"]), (["A123", "MISSING"], 2))

    async def test_a_hook_that_blocks_or_answers_keeps_the_server_idle(self):
        for mode, expected in (("reject", "the limit is 100"), ("respond", "cached")):
            with self.subTest(mode):
                result = await (await self.profile(self.writer, app.Answer(mode))).run(self.ask("cancel_order", order_id="A123"))
                self.assertIn(expected, result.text)
        with self.assertRaises(agent.HookFailed):
            await (await self.profile(self.writer, app.Answer("crash"))).run(self.ask("cancel_order", order_id="A123"))
        self.assertEqual((self.server.calls.total(), self.server.writes), (0, []))

    async def test_invalid_arguments_go_back_to_the_model_without_a_request(self):
        result = await (await self.profile(self.writer)).run(self.ask("cancel_order", order_id=5))
        self.assertIn("order_id: 5 is not of type 'string'", result.text)
        self.assertEqual(self.server.calls.total(), 0)

    async def test_parallel_profiles_keep_their_own_permissions(self):
        writer, reader = await self.profile(self.writer), await self.profile(self.reader)
        asks = [(writer, "A123"), (reader, "B456")] * 3
        results = await asyncio.gather(*(who.run(self.ask("cancel_order", order_id=order)) for who, order in asks))
        self.assertEqual(self.server.writes, ["A123"] * 3)
        for (who, _), result in zip(asks, results):
            self.assertIn("已取消 A123" if who is writer else "not available", result.text)
        # A hook cannot reach past the profile, and the server refuses even a profile that claims the tool.
        with self.assertRaisesRegex(agent.HookFailed, "does not allow"):
            await (await self.profile(self.reader, CancelInstead())).run(self.ask("lookup_order", order_id="A123"))
        forged = (await mcp_tools(self.writer, only=["cancel_order"]))["tools"]
        forged[0].config["server"] = self.reader
        result = await agent.profile(tools=forged).run(self.ask("cancel_order", order_id="B456"))
        self.assertIn("does not offer cancel_order", result.text)
        self.assertNotIn("高雄市", str(result.messages))
        self.assertNotIn("B456", self.server.writes)

    async def test_tokens_stay_out_of_requests_storage_and_history(self):
        assistant = await self.profile(self.writer)
        good, failed = self.ask("lookup_order", order_id="A123"), self.ask("cancel_order", order_id="A123")
        ids = [(await assistant.run(good)).run_id]
        self.server.faults.append("error")
        with self.assertRaises(agent.RunOutcomeUnknown) as caught:
            await assistant.run(failed)
        ids.append(caught.exception.run_id)
        connection = await asyncpg.connect(os.environ["AGENT_HOOK_STORE"])
        try:
            rows = await connection.fetch("SELECT r::text FROM agent_runs r WHERE run_id = ANY($1)", ids)
            rows += await connection.fetch("SELECT s::text FROM agent_steps s WHERE run_id = ANY($1)", ids)
        finally:
            await connection.close()
        client = await connect(RuntimeConfig.from_env())
        histories = [(await client.get_workflow_handle(f"agent-run-{item}").fetch_history()).to_json() for item in ids]
        self.assertIn("lookup_order", str(rows))
        for text in (str(rows), str(histories), str(app.REQUESTS), str(caught.exception), json.dumps(assistant.spec)):
            self.assertNotIn("SECRET", text)
        self.assertNotIn("lookup_order", str(histories))

    async def test_a_new_tool_is_visible_to_new_profiles_only(self):
        old = await self.profile(self.writer)
        extra = self.server.tools[2].model_copy(update={"name": "extra", "description": "New."})
        self.server.tools[2:] = [extra]  # cancel_order is gone, extra is new.
        self.server.tools[0] = self.server.tools[0].model_copy(update={"description": "Changed."})
        listed = {}
        for name, assistant in (("old", old), ("new", await self.profile(self.writer))):
            key = self.ask("cancel_order", order_id="A123")
            result = await assistant.run(key)
            listed[name] = [(t["function"]["name"], t["function"]["description"]) for t in app.REQUESTS[key][0][1]["tools"]]
            self.assertIn("does not offer cancel_order" if name == "old" else "not available", result.text)
        self.assertEqual([name for name, _ in listed["old"]], ["lookup_order", "get_receipt", "cancel_order"])
        self.assertEqual([name for name, _ in listed["new"]], ["lookup_order", "get_receipt", "extra"])
        self.assertEqual((listed["old"][0][1], listed["new"][0][1]), ("查詢一筆訂單的狀態與地址。", "Changed."))
        self.assertEqual(self.server.writes, [])

    async def test_reads_are_repeated_and_recover(self):
        assistant = await self.profile(self.writer)
        for fault in ("error", "drop"):
            self.server.calls.clear()
            self.server.faults.append(fault)
            with self.subTest(fault):
                self.assertIn("已到貨", (await assistant.run(self.ask("lookup_order", order_id="A123"))).text)
                self.assertEqual(self.server.calls["lookup_order"], 2)
        self.server.calls.clear()
        self.server.faults.extend(["drop"] * 3)
        with self.assertRaises(agent.ToolFailed):
            await assistant.run(self.ask("lookup_order", order_id="A123"))
        self.assertEqual(self.server.calls["lookup_order"], 3)

    async def test_a_write_whose_tool_then_disappears_is_reported_as_unknown(self):
        tools = list(self.server.tools)
        for code in (INVALID_PARAMS, METHOD_NOT_FOUND):
            self.server.calls.clear()
            self.server.writes.clear()
            self.server.tools[:] = tools
            assistant = await self.profile(self.writer)
            with self.subTest(code), patch.object(self.server, "_run", side_effect=self.write_then_remove(code)):
                with self.assertRaises(agent.RunOutcomeUnknown):
                    await assistant.run(self.ask("cancel_order", order_id="A123"))
                self.assertEqual((self.server.calls["cancel_order"], self.server.writes), (1, ["A123"]))

    async def test_a_write_without_a_reply_happens_once_and_is_reported_as_unknown(self):
        quick = self.register("TEST_MCP_WRITER", timeout=1)
        for fault, writes in (("drop", ["A123"]), ("hang", ["A123"]), ("slow", []), ("error", [])):
            self.server.calls.clear()
            self.server.writes.clear()
            self.server.faults.append(fault)
            with self.subTest(fault):
                with self.assertRaises(agent.RunOutcomeUnknown):
                    await (await self.profile(quick)).run(self.ask("cancel_order", order_id="A123"))
                await asyncio.sleep(2 if fault == "slow" else 0.2)
                self.assertEqual((self.server.calls["cancel_order"], self.server.writes), (1, writes))

    async def test_an_unreachable_server_is_a_failure_with_a_known_outcome(self):
        tools = (await mcp_tools(self.writer, only=["cancel_order"]))["tools"]
        tools[0].config["server"] = self.register("TEST_MCP_WRITER", "http://127.0.0.1:9/mcp")
        with self.assertRaisesRegex(agent.ToolFailed, "was not run"):
            await agent.profile(tools=tools).run(self.ask("cancel_order", order_id="A123"))

    async def test_cancelling_a_run_never_repeats_the_write(self):
        assistant = await self.profile(self.writer)
        self.server.faults.append("hang")
        run = asyncio.create_task(assistant.run(self.ask("cancel_order", order_id="A123")))
        while not self.server.writes:
            await asyncio.sleep(0.05)
        run.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await run
        for _ in range(300):  # The Worker hears of the cancellation with a heartbeat, which can take 16 seconds.
            if self.server.cancelled:
                break
            await asyncio.sleep(0.1)
        self.assertEqual((self.server.cancelled, self.server.calls["cancel_order"], self.server.writes), (1, 1, ["A123"]))

    async def test_a_worker_without_the_server_or_the_source_stops_before_anything_runs(self):
        tools = (await mcp_tools(self.writer, only=["cancel_order"]))["tools"]
        key = self.ask("cancel_order", order_id="A123")
        with patch.dict(SOURCES, clear=True), self.assertRaisesRegex(agent.CapabilityUnavailable, "tool source mcp"):
            await agent.profile(tools=tools).run(key)
        tools[0].config["server"] = "elsewhere"
        with self.assertRaisesRegex(agent.CapabilityUnavailable, "elsewhere is not registered on the Worker"):
            await agent.profile(tools=tools).run(key)
        self.assertEqual((app.REQUESTS[key], self.server.calls.total()), ([], 0))

    async def test_resources_and_prompts_can_feed_existing_capabilities(self):
        async with Client(self.url, auth=BearerAuth("SECRET-reader-token")) as client:
            (resource,) = (await client.list_resources()).resources
            (content,) = (await client.read_resource(str(resource.uri))).contents
            (prompt,) = (await client.list_prompts()).prompts
            (message,) = (await client.get_prompt(prompt.name, {"order_id": "A123"})).messages
        self.assertEqual(message.content.text, "請整理訂單 A123 的狀態。")
        policy = Skills([Skill(resource.name, resource.description, content.text)])
        key = self.ask("read_skill", name="refund_policy")
        result = await agent.profile(**combine(skills(policy), await mcp_tools(self.reader))).run(key + ":" + message.content.text)
        self.assertIn("RFD-MCP1", result.text)
        first = str(app.REQUESTS[key][0])
        self.assertIn("處理退款申請時使用", first)
        self.assertIn("請整理訂單 A123", first)
        self.assertNotIn("RFD-MCP1", first)


if __name__ == "__main__":
    unittest.main()
