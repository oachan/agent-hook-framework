"""What the receiving project writes: two agents mount the installed package with different skills."""

import asyncio

from agent_hook_framework import agent
from agent_hook_framework.examples.on_demand_skills.capabilities import MODEL  # An offline stand-in model.
from order_skills import order_skills

support = agent.profile(name="support", model=MODEL, **order_skills(only=["order_summary"]))
refunds = agent.profile(name="refunds", model=MODEL, **order_skills(only=["refund_policy"]))


async def main() -> None:
    cases = [(support, "請整理訂單 A123。"), (refunds, "我要申請退款。"), (refunds, "請用 order_summary 回答。")]
    results = await asyncio.gather(*(assistant.run(task) for assistant, task in cases))
    for (assistant, task), result in zip(cases, results):
        print(f"{assistant.name}｜{task}")
        for message in result.messages[1:]:
            calls = message["data"].get("tool_calls")
            print(f"  [{message['type']}] {message['data']['content'] or calls[0]['args']}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except agent.AgentError as exc:
        raise SystemExit(f"{type(exc).__name__}: {exc}") from exc
