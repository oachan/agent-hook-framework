"""Check six orders with and without compaction: ``python -m agent_hook_framework.examples.long_task.run``."""

import argparse
import asyncio

from agent_hook_framework import agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.conversation import compaction, todos

from .capabilities import MODEL, ReportSize, read_order_log


async def check(*, compact: bool) -> agent.RunResult:
    # A real task needs a much higher trigger. This one makes the effect visible within a few turns.
    capabilities = [compaction(trigger_tokens=2_000), todos()] if compact else [todos()]
    assistant = agent.profile(
        name="stock_check", model=MODEL, max_turns=12, **combine(*capabilities, hooks=[ReportSize()], tools=[read_order_log]),
    )
    return await assistant.run("請盤點訂單 A1、A2、A3、A4、A5、A6 的狀態。")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the long task example.")
    parser.add_argument("--no-compaction", action="store_true", help="Run the same agent without compaction.")
    args = parser.parse_args()
    try:
        result = asyncio.run(check(compact=not args.no_compaction))
    except agent.AgentError as exc:
        raise SystemExit(f"{type(exc).__name__}: {exc}") from exc
    print(result.text)
    print(f"turns={result.turns} 保存的訊息={len(result.messages)}")


if __name__ == "__main__":
    main()
