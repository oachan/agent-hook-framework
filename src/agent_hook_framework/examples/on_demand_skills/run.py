"""Ask the example agent: ``python -m agent_hook_framework.examples.on_demand_skills.run``."""

import argparse
import asyncio

from agent_hook_framework import agent

from .capabilities import MODEL, SKILLS


def build(*, catalog: bool = True, reader: bool = True) -> agent.Agent:
    allowed = SKILLS.select("order_summary")  # refund_policy exists, but this agent may not use it.
    return agent.profile(
        name="on_demand_skills",
        model=MODEL,
        system_prompt="簡短回答。",
        hooks=[allowed.catalog_hook()] if catalog else [],
        tools=[allowed.read_tool()] if reader else [],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the on-demand skills example.")
    parser.add_argument("question", nargs="?", default="請整理訂單 A123。")
    parser.add_argument("--no-catalog", action="store_true", help="Leave out the hook that lists the skills.")
    parser.add_argument("--no-reader", action="store_true", help="Leave out the tool that reads a skill.")
    args = parser.parse_args()
    try:
        result = asyncio.run(build(catalog=not args.no_catalog, reader=not args.no_reader).run(args.question))
    except agent.AgentError as exc:
        raise SystemExit(f"{type(exc).__name__}: {exc}") from exc
    for message in result.messages:
        data = message["data"]
        print(f"[{message['type']}] {data['content'] or data.get('tool_calls')}")
    print(f"run_id={result.run_id} turns={result.turns}")


if __name__ == "__main__":
    main()
