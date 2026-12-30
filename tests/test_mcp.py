"""Issue #17: discovery, schemas, permissions, and result formats over real MCP connections, without the agent loop."""

import asyncio
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

try:
    import mcp_types as types
    from agent_hook_framework.examples.order_mcp.server import READ, WRITE, OrderServer, running
except ModuleNotFoundError as exc:
    if exc.name not in {"mcp", "mcp_types", "starlette", "uvicorn"}:
        raise
    raise unittest.SkipTest("Install the mcp extra for MCP tests") from exc

from agent_hook_framework import agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.errors import ToolNotRun
from agent_hook_framework.mcp import MAX_PAGES, _Runner, mcp_server, mcp_tools

WRITER, READER = "SECRET-writer-token", "SECRET-reader-token"


class McpTestCase(unittest.IsolatedAsyncioTestCase):
    """Starts a server and registers it once per permission level, as ``self.writer`` and ``self.reader``."""

    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ, {"TEST_MCP_WRITER": WRITER, "TEST_MCP_READER": READER}))
        self.server = OrderServer({WRITER: [READ, WRITE], READER: [READ]})
        self.url = await self.enterAsyncContext(running(self.server))
        self.writer, self.reader = self.register("TEST_MCP_WRITER"), self.register("TEST_MCP_READER")

    def register(self, token_env, url=None, **settings):
        name = f"orders-{uuid4().hex}"
        mcp_server(name, url or self.url, token_env=token_env, **settings)
        return name

    async def tool(self, name, server=None):
        (tool,) = (await mcp_tools(server or self.writer, only=[name]))["tools"]
        return tool

    async def call(self, name, server=None, **arguments):
        return await _Runner(await self.tool(name, server)).call(arguments)


class DiscoveryTests(McpTestCase):
    async def test_every_page_is_read_and_the_token_decides_what_is_listed(self):
        names = {
            server: [tool.name for tool in (await mcp_tools(server))["tools"]] for server in (self.writer, self.reader)
        }
        self.assertEqual(names[self.writer], ["lookup_order", "get_receipt", "cancel_order"])
        self.assertEqual(names[self.reader], ["lookup_order", "get_receipt"])
        self.assertEqual(self.server.list_requests, 3)

    async def test_a_list_that_never_ends_is_refused(self):
        self.server.tools *= MAX_PAGES
        with self.assertRaisesRegex(agent.CapabilityUnavailable, "more than 100 pages"):
            await mcp_tools(self.writer)

    async def test_equal_names_are_rejected_unless_a_prefix_separates_them(self):
        first, second = await mcp_tools(self.writer), await mcp_tools(self.reader)
        with self.assertRaisesRegex(agent.ProfileError, "repeats 'lookup_order'"):
            agent.profile(**combine(first, second))
        spec = agent.profile(**combine(first, await mcp_tools(self.reader, only=["lookup_order"], prefix="ro_"))).spec
        self.assertEqual([tool["name"] for tool in spec["tools"]], ["lookup_order", "get_receipt", "cancel_order", "ro_lookup_order"])
        self.assertEqual(spec["tools"][-1]["config"]["tool"], "lookup_order")

    async def test_names_that_models_do_not_accept_are_changed(self):
        self.server.tools.append(types.Tool(name="admin.orders.list", input_schema={"type": "object"}))
        tool = await self.tool("admin.orders.list")
        self.assertEqual((tool.name, tool.config["tool"], tool.description), ("admin_orders_list", "admin.orders.list", "admin.orders.list"))

    async def test_mistakes_are_reported_with_the_available_names(self):
        with self.assertRaisesRegex(agent.ProfileError, "only names lookup; available: lookup_order, get_receipt"):
            await mcp_tools(self.reader, only=["lookup"])
        with self.assertRaisesRegex(agent.ProfileError, "repeatable names cancel_order; available: lookup_order"):
            await mcp_tools(self.writer, only=["lookup_order"], repeatable=["cancel_order"])
        with self.assertRaisesRegex(agent.ProfileError, "only must be a list"):
            await mcp_tools(self.writer, only="lookup_order")
        with self.assertRaisesRegex(agent.ProfileError, "not registered"):
            await mcp_tools("nowhere")
        with self.assertRaisesRegex(agent.ProfileError, "already registered with different settings"):
            mcp_server(self.writer, "https://other.example/mcp")

    async def test_annotations_of_the_server_do_not_allow_retries(self):
        self.server.tools[2] = self.server.tools[2].model_copy(update={
            "annotations": types.ToolAnnotations(idempotent_hint=True, read_only_hint=True),
        })
        self.assertFalse((await self.tool("cancel_order")).idempotent)

    async def test_connection_and_token_problems_do_not_reveal_the_token(self):
        os.environ["TEST_MCP_WRONG"] = "SECRET-wrong-token"
        for server, message in (
            (self.register("TEST_MCP_WRONG"), "AuthorizationRequiredError"),
            (self.register("TEST_MCP_MISSING"), "set TEST_MCP_MISSING"),
            (self.register("TEST_MCP_WRITER", "http://127.0.0.1:9/mcp"), "HTTP request failed"),
        ):
            with self.subTest(message), self.assertRaisesRegex(agent.CapabilityUnavailable, message) as caught:
                await mcp_tools(server)
            self.assertNotIn("SECRET", str(caught.exception))

    async def test_unusable_schemas_are_rejected_before_a_run(self):
        for schema, message in (
            ({"type": "object", "properties": {"x": {"type": "nonsense"}}}, "invalid parameter schema"),
            ({"type": "object", "properties": {"x": {"$ref": "http://127.0.0.1:9/x.json"}}}, "refers to another document"),
        ):
            self.server.tools[0] = types.Tool(name="odd", description="Odd.", input_schema=schema)
            with self.subTest(message), self.assertRaisesRegex(agent.ProfileError, message):
                await self.tool("odd")
            await self.tool("get_receipt")  # A tool that is not selected does no harm.

    async def test_arguments_are_checked_against_the_server_schema(self):
        runner = _Runner(await self.tool("get_receipt"))
        self.assertIsNone(runner.problem({"order_id": "A123", "format": "text"}))
        self.assertIn("order_id: 5 is not of type 'string'", runner.problem({"order_id": 5, "format": "text"}))
        self.assertIn("'format' is a required property", runner.problem({"order_id": "A123"}))


class CallTests(McpTestCase):
    async def test_supported_results(self):
        uri = "orders://receipts/A123"
        order = {"order_id": "A123", "status": "已到貨", "address": "台北市測試路 1 號"}
        self.assertEqual(await self.call("lookup_order", order_id="A123"), order)
        for form, expected in (
            ("text", "收據 A123"),
            ("file", {"result": "", "files": [{"name": "A123.pdf", "uri": uri, "mime_type": "application/pdf"}]}),
            ("embedded", {"result": "", "files": [{"uri": uri, "mime_type": "text/plain", "text": "收據全文 A123"}]}),
        ):
            with self.subTest(form):
                self.assertEqual(await self.call("get_receipt", order_id="A123", format=form), expected)

    async def test_images_are_refused_in_words_and_never_dropped_silently(self):
        for form in ("image", "mixed"):
            with self.subTest(form), self.assertRaisesRegex(agent.ToolError, "ran, but its result contains unsupported content: image"):
                await self.call("get_receipt", order_id="A123", format=form)

    async def test_tool_errors_refusals_and_failures_are_told_apart(self):
        with self.assertRaisesRegex(agent.ToolError, "^找不到訂單 X$"):
            await self.call("lookup_order", order_id="X")
        self.server.faults.append("error")
        with self.assertRaisesRegex(Exception, "database is down") as caught:
            await self.call("cancel_order", order_id="A123")
        self.assertNotIsInstance(caught.exception, (agent.ToolError, ToolNotRun))
        self.assertEqual(self.server.writes, [])

    async def test_the_server_refuses_a_tool_that_the_token_does_not_allow(self):
        tool = await self.tool("cancel_order")
        tool.config["server"] = self.reader  # As if the list had not hidden it.
        with self.assertRaisesRegex(agent.ToolError, "refused the call: Unknown tool"):
            await _Runner(tool).call({"order_id": "A123"})
        os.environ["TEST_MCP_READER"] = "SECRET-revoked"
        with self.assertRaisesRegex(agent.ToolError, "refused the credentials.*not run"):
            await _Runner(tool).call({"order_id": "A123"})
        self.assertEqual((self.server.calls.total(), self.server.writes), (0, []))

    async def test_a_server_that_cannot_be_reached_means_not_run(self):
        tool = await self.tool("cancel_order")
        for protocol in (tool.config["protocol"], "2025-11-25"):
            tool.config.update(protocol=protocol, server=self.register("TEST_MCP_WRITER", "http://127.0.0.1:9/mcp"))
            with self.subTest(protocol), self.assertRaises(ToolNotRun):
                await _Runner(tool).call({"order_id": "A123"})

    async def test_an_older_protocol_version_works(self):
        tool = await self.tool("lookup_order")
        self.assertEqual(tool.config["protocol"], "2026-07-28")
        tool.config["protocol"] = "2025-11-25"
        self.assertEqual((await _Runner(tool).call({"order_id": "A123"}))["status"], "已到貨")

    async def test_a_parameter_sent_as_a_header_still_runs_the_tool_once(self):
        schema = {"type": "object", "properties": {"order_id": {"type": "string", "x-mcp-header": "Order"}}}
        self.server.tools[2] = self.server.tools[2].model_copy(update={"input_schema": schema})
        self.assertEqual(await self.call("cancel_order", order_id="A123"), "已取消 A123")
        self.assertEqual(self.server.writes, ["A123"])

    async def test_a_question_from_the_server_ends_the_call_without_a_second_one(self):
        tool = await self.tool("cancel_order")
        with patch.object(self.server, "_run", side_effect=lambda *_: types.InputRequiredResult(request_state="again")):
            with self.assertRaisesRegex(RuntimeError, "asked for further input"):
                await _Runner(tool).call({"order_id": "A123"})
        self.assertEqual(self.server.calls["cancel_order"], 1)

    async def test_each_call_closes_its_connection(self):
        tool = await self.tool("lookup_order")
        before = len(self.server.connections)
        for _ in range(3):
            await _Runner(tool).call({"order_id": "A123"})
        self.assertGreaterEqual(len(self.server.connections) - before, 3)
        for _ in range(100):
            if not self.server.open_connections:
                break
            await asyncio.sleep(0.02)
        self.assertEqual(self.server.open_connections, 0)


if __name__ == "__main__":
    unittest.main()
