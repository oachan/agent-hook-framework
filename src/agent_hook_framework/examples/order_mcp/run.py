"""Ask about an order through MCP: ``python -m agent_hook_framework.examples.order_mcp.run``."""

import argparse
import asyncio

from agent_hook_framework import agent
from agent_hook_framework.capabilities import Capability, combine
from agent_hook_framework.mcp import mcp_tools

from .capabilities import AuditToolUse, MaskField, lookup_order


async def ask(question: str, *, local: bool) -> agent.RunResult:
    orders: Capability = {"tools": [lookup_order]} if local else await mcp_tools(
        "orders_readonly", only=["lookup_order"], repeatable=["lookup_order"],
    )
    assistant = agent.profile(
        name="order_support",
        system_prompt="只根據查詢結果回答訂單問題。",
        **combine(orders, hooks=[MaskField("address"), AuditToolUse()]),
    )
    return await assistant.run(question)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the order support example with a tool from an MCP server.")
    parser.add_argument("question", nargs="?", default="訂單 A123 到貨了嗎？")
    parser.add_argument("--local", action="store_true", help="Use the Python function instead of the MCP server.")
    args = parser.parse_args()
    try:
        result = asyncio.run(ask(args.question, local=args.local))
    except agent.AgentError as exc:
        raise SystemExit(f"{type(exc).__name__}: {exc}") from exc
    print(result.text)


if __name__ == "__main__":
    main()
