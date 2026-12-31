"""What the receiving project writes: two agents mount the installed package under different policies.

    python receiver.py core        # or: pydantic, graph
"""

import asyncio
import importlib
import re
import sys

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_hook_framework import agent


class OfflineModel(BaseChatModel):
    """Stands in for a real model: asks for the guide that the task names, then repeats what it got."""

    @property
    def _llm_type(self):
        return "offline"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _generate(self, messages, stop=None, run_manager=None, tools=(), **kwargs):
        if isinstance(messages[-1], ToolMessage):
            reply = AIMessage(messages[-1].text)
        else:
            name = re.search(r"[a-z]+", messages[-1].text)[0]
            reply = AIMessage("", tool_calls=[{"name": tools[0]["function"]["name"], "args": {"name": name}, "id": "1"}])
        return ChatResult(generations=[ChatGeneration(message=reply)])


@agent.model("receiver.offline")
def offline():
    return OfflineModel()


async def main(kind: str) -> None:
    guides = importlib.import_module(f"portable_guides.from_{kind}").guides
    cases = [("team_a", "refund"), ("team_a", "salary"), ("team_b", "salary"), ("team_b", "refund"), ("auditors", "audit")]
    results = await asyncio.gather(*(
        agent.profile(name=policy, model="receiver.offline", **guides(policy)).run(f"請讀 {name}") for policy, name in cases
    ))
    for (policy, name), result in zip(cases, results):
        print(f"{policy}｜{name}｜{result.text}")


if __name__ == "__main__":
    try:
        asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "core"))
    except agent.AgentError as exc:
        raise SystemExit(f"{type(exc).__name__}: {exc}") from exc
