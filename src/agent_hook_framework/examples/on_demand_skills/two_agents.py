"""Two agents reuse one capability with different skills: ``python -m agent_hook_framework.examples.on_demand_skills.two_agents``."""

import asyncio
from pathlib import Path

from agent_hook_framework import agent
from agent_hook_framework.skills import skills

from .capabilities import MODEL

HERE = Path(__file__).parent

support = agent.profile(name="support", model=MODEL, **skills(HERE / "skills", only=["order_summary"]))
# This source also has a skill called order_summary, with different content.
reviewer = agent.profile(name="reviewer", model=MODEL, **skills(HERE / "review_skills"))


async def main() -> None:
    results = await asyncio.gather(support.run("請整理訂單 A123。"), reviewer.run("請覆核訂單 A123。"))
    for assistant, result in zip((support, reviewer), results):
        print(f"{assistant.name}: {result.text}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except agent.AgentError as exc:
        raise SystemExit(f"{type(exc).__name__}: {exc}") from exc
