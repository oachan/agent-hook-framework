"""What the Worker loads for this example: the order support capabilities plus two views of the same MCP server."""

import os

from agent_hook_framework.mcp import mcp_server

from ..order_support.capabilities import AuditToolUse, MaskField, lookup_order

__all__ = ["AuditToolUse", "MaskField", "lookup_order"]

URL = os.environ.get("ORDERS_MCP_URL", "http://127.0.0.1:8765/mcp")

mcp_server("orders", URL, token_env="ORDERS_MCP_TOKEN")
mcp_server("orders_readonly", URL, token_env="ORDERS_MCP_READONLY_TOKEN")
