"""A local MCP server for trying and testing agents: ``python -m agent_hook_framework.examples.order_mcp.server``.

It offers the same ``lookup_order`` as the order support example, a write tool that counts what it did, two permission
levels, a paged tool list, and faults on request. Tests start it with ``running()``; other processes use the
unprotected ``/stats`` and ``/faults`` routes, so keep it on a local address. All data is made up.
"""

import argparse
import asyncio
import base64
import contextlib
import json
import os
import socket
from collections import Counter, deque
from collections.abc import AsyncIterator, Iterable

import mcp_types as types
import uvicorn
from mcp import MCPError
from mcp.server import Server
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ..order_support.orders import ORDERS

READ, WRITE = "orders:read", "orders:write"
PAGE_SIZE = 2
PIXEL = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
FAULTS = {
    "error": "fail with a protocol error before doing anything",
    "slow": "wait two seconds before doing anything",
    "drop": "do the work, then break the connection in the middle of the reply",
    "hang": "do the work, then never reply",
}


def _tool(name: str, description: str, *, extra: dict | None = None) -> types.Tool:
    properties = {"order_id": {"type": "string"}, **(extra or {})}
    return types.Tool(name=name, description=description, input_schema={
        "type": "object", "properties": properties, "required": list(properties),
    })


class OrderServer:
    """Everything a test may inspect or change while the server runs."""

    def __init__(self, tokens: dict[str, Iterable[str]]) -> None:
        self._tokens = {token: list(scopes) for token, scopes in tokens.items()}
        self.tools = [
            _tool("lookup_order", "查詢一筆訂單的狀態與地址。"),
            _tool("get_receipt", "以指定格式取得訂單收據。", extra={
                "format": {"enum": ["text", "file", "embedded", "image", "mixed"]},
            }),
            _tool("cancel_order", "取消一筆訂單。"),
        ]
        self.calls: Counter[str] = Counter()  # Requests that reached a tool, by name.
        self.writes: list[str] = []  # Orders that were really cancelled, repeats included.
        self.cancelled = 0  # Calls that the client gave up on while they were running.
        self.list_requests = 0
        self.faults: deque[str] = deque()  # One per coming tools/call.
        self.connections: set[tuple] = set()  # Every client connection since the start.
        self.uvicorn: uvicorn.Server | None = None

    @property
    def open_connections(self) -> int:
        return len(self.uvicorn.server_state.connections) if self.uvicorn else 0

    def stats(self) -> dict:
        return {
            "calls": dict(self.calls), "writes": self.writes, "cancelled": self.cancelled,
            "list_requests": self.list_requests, "pending_faults": list(self.faults),
            "connections": len(self.connections), "open_connections": self.open_connections,
        }

    async def verify_token(self, token: str) -> AccessToken | None:
        scopes = self._tokens.get(token)
        return None if scopes is None else AccessToken(token=token, client_id=",".join(scopes), scopes=scopes)

    def _visible(self) -> list[types.Tool]:
        writer = WRITE in get_access_token().scopes
        return [tool for tool in self.tools if writer or tool.name != "cancel_order"]

    async def list_tools(self, context, params) -> types.ListToolsResult:
        self.list_requests += 1
        start, tools = int(params.cursor) if params and params.cursor else 0, self._visible()
        end = start + PAGE_SIZE
        return types.ListToolsResult(tools=tools[start:end], next_cursor=str(end) if end < len(tools) else None)

    async def call_tool(self, context, params) -> types.CallToolResult:
        # The list only hides a tool. Permission is checked again here, whatever the client asks for.
        if params.name not in [tool.name for tool in self._visible()]:
            raise MCPError(types.INVALID_PARAMS, f"Unknown tool: {params.name}")
        self.calls[params.name] += 1
        fault = self.faults.popleft() if self.faults else None
        try:
            if fault == "error":
                raise MCPError(types.INTERNAL_ERROR, "the order database is down")
            if fault == "slow":
                await asyncio.sleep(2)
            result = self._run(params.name, params.arguments or {})
            if fault == "hang":
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if fault == "drop":
            context.request.scope["order_mcp.drop"].set()
        return result

    def _run(self, name: str, arguments: dict) -> types.CallToolResult:
        order_id = arguments.get("order_id")
        if order_id not in ORDERS:
            return types.CallToolResult(content=[_text(f"找不到訂單 {order_id}")], is_error=True)
        if name == "cancel_order":
            self.writes.append(order_id)
            return types.CallToolResult(content=[_text(f"已取消 {order_id}")])
        if name == "get_receipt":
            return types.CallToolResult(content=_receipt(order_id, arguments.get("format")))
        order = {"order_id": order_id, **ORDERS[order_id]}
        return types.CallToolResult(content=[_text(json.dumps(order, ensure_ascii=False))], structured_content=order)

    async def list_resources(self, context, params) -> types.ListResourcesResult:
        return types.ListResourcesResult(resources=[types.Resource(
            uri="orders://policy/refund", name="refund_policy", description="處理退款申請時使用", mime_type="text/markdown",
        )])

    async def read_resource(self, context, params) -> types.ReadResourceResult:
        if str(params.uri) != "orders://policy/refund":
            raise MCPError(types.INVALID_PARAMS, f"Unknown resource: {params.uri}")
        return types.ReadResourceResult(contents=[types.TextResourceContents(
            uri=params.uri, mime_type="text/markdown", text="退款需在到貨後 7 天內提出。回覆時附上代碼 RFD-MCP1。",
        )])

    async def list_prompts(self, context, params) -> types.ListPromptsResult:
        return types.ListPromptsResult(prompts=[types.Prompt(
            name="order_report", description="整理訂單狀態",
            arguments=[types.PromptArgument(name="order_id", required=True)],
        )])

    async def get_prompt(self, context, params) -> types.GetPromptResult:
        order_id = (params.arguments or {}).get("order_id")
        if params.name != "order_report" or not order_id:
            raise MCPError(types.INVALID_PARAMS, "order_report needs an order_id")
        return types.GetPromptResult(messages=[types.PromptMessage(role="user", content=_text(f"請整理訂單 {order_id} 的狀態。"))])

    def app(self, url: str):
        server = Server(
            "orders", on_list_tools=self.list_tools, on_call_tool=self.call_tool,
            on_list_resources=self.list_resources, on_read_resource=self.read_resource,
            on_list_prompts=self.list_prompts, on_get_prompt=self.get_prompt,
        )

        async def stats(request: Request) -> JSONResponse:
            return JSONResponse(self.stats())

        async def faults(request: Request) -> JSONResponse:
            names = await request.json()
            if not isinstance(names, list) or not set(map(str, names)) <= set(FAULTS):
                return JSONResponse({"error": f"send a list of: {', '.join(FAULTS)}"}, status_code=400)
            self.faults.extend(names)
            return JSONResponse(list(self.faults))

        inner = server.streamable_http_app(
            auth=AuthSettings(issuer_url=url, resource_server_url=None), token_verifier=self,
            custom_starlette_routes=[Route("/stats", stats), Route("/faults", faults, methods=["POST"])],
        )
        return self._breakable(inner)

    def _breakable(self, inner):
        """Count connections, and cut a reply short when the ``drop`` fault asks for it."""
        async def app(scope, receive, send):
            if scope["type"] != "http":
                return await inner(scope, receive, send)
            self.connections.add(tuple(scope["client"]))
            drop = scope["order_mcp.drop"] = asyncio.Event()

            async def guarded(message):
                if drop.is_set():
                    if message["type"] == "http.response.start":
                        message = {**message, "headers": [
                            *(item for item in message["headers"] if item[0].lower() != b"content-length"),
                            (b"content-length", b"1000000"),
                        ]}
                    else:
                        await send({"type": "http.response.body", "body": b"{", "more_body": True})
                        raise ConnectionAbortedError("reply dropped on request")
                await send(message)

            with contextlib.suppress(ConnectionAbortedError):
                await inner(scope, receive, guarded)

        return app


def _text(text: str) -> types.TextContent:
    return types.TextContent(type="text", text=text)


def _receipt(order_id: str, form: str | None) -> list:
    uri, text = f"orders://receipts/{order_id}", _text(f"收據 {order_id}")
    image = types.ImageContent(type="image", data=base64.b64encode(PIXEL).decode(), mime_type="image/png")
    return {
        "file": [types.ResourceLink(type="resource_link", uri=uri, name=f"{order_id}.pdf", mime_type="application/pdf")],
        "embedded": [types.EmbeddedResource(type="resource", resource=types.TextResourceContents(
            uri=uri, mime_type="text/plain", text=f"收據全文 {order_id}",
        ))],
        "image": [image],
        "mixed": [text, image],
    }.get(form, [text])


@contextlib.asynccontextmanager
async def running(orders: OrderServer, *, host: str = "127.0.0.1", port: int = 0) -> AsyncIterator[str]:
    """Serve until the block ends, and yield the MCP address. Port 0 picks a free one."""
    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((host, port))
    base = f"http://{host}:{listener.getsockname()[1]}"
    orders.uvicorn = server = uvicorn.Server(uvicorn.Config(
        orders.app(base), log_level="error", timeout_graceful_shutdown=1,
    ))
    task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        while not server.started:
            if task.done():
                task.result()
                raise RuntimeError("The MCP server stopped while starting")
            await asyncio.sleep(0.01)
        yield f"{base}/mcp"
    finally:
        server.should_exit = True
        await task


async def _main(port: int) -> None:
    missing = [name for name in ("ORDERS_MCP_TOKEN", "ORDERS_MCP_READONLY_TOKEN") if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)}; dev.env has values for local use")
    orders = OrderServer({
        os.environ["ORDERS_MCP_TOKEN"]: [READ, WRITE], os.environ["ORDERS_MCP_READONLY_TOKEN"]: [READ],
    })
    async with running(orders, port=port) as url:
        print(f"MCP server ready at {url}", flush=True)
        await asyncio.Event().wait()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the order MCP server for local tests.")
    parser.add_argument("--port", type=int, default=8765)
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_main(parser.parse_args().port))


if __name__ == "__main__":
    main()
