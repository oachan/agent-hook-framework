"""Ask the example agent a question: ``python -m agent_hook_framework.examples.order_support.run``."""

import argparse
import asyncio

from agent_hook_framework import agent

from .capabilities import AuditToolUse, MaskField, lookup_order


async def ask(question: str, *, hooks: bool) -> agent.RunResult:
    assistant = agent.profile(
        name="order_support",
        system_prompt="只根據查詢結果回答訂單問題。",
        skills=["order_summary"],
        tools=[lookup_order],
        hooks=[MaskField("address"), AuditToolUse()] if hooks else [],
    )
    return await assistant.run(question)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the order support example.")
    parser.add_argument("question", nargs="?", default="訂單 A123 到貨了嗎？")
    parser.add_argument("--no-hooks", action="store_true", help="Run the same agent without its hooks.")
    parser.add_argument("--show-messages", action="store_true", help="Print the recorded conversation.")
    args = parser.parse_args()
    try:
        result = asyncio.run(ask(args.question, hooks=not args.no_hooks))
    except agent.AgentError as exc:
        raise SystemExit(f"{type(exc).__name__}: {exc}") from exc
    if args.show_messages:
        for message in result.messages:
            data = message["data"]
            print(f"[{message['type']}] {data['content'] or data.get('tool_calls')}")
    print(result.text)
    print(f"run_id={result.run_id} turns={result.turns}")


if __name__ == "__main__":
    main()
