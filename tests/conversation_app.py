"""Capabilities for test_conversation_runtime, loadable by a Worker in another process."""

import asyncio
import os
from dataclasses import dataclass
from pathlib import Path

import runtime_app as app
from langchain_core.messages import AIMessage

from agent_hook_framework import agent
from agent_hook_framework.conversation import COMPACT


@agent.tool("look", idempotent=True)
def look(number: int) -> str:
    """Return one numbered fact."""
    return f"fact {number}"


@agent.hook("test.pause_compacted")
@dataclass(frozen=True)
class PauseCompacted:
    """Hold the first request after a compaction while the marker file exists, so that a test can stop the Worker."""

    async def before_model(self, context):
        if COMPACT not in str(context.messages):
            return
        base = os.environ["RUNTIME_TEST_FILE"]
        Path(base + ".reached").touch()
        while Path(base + ".hold").exists():
            await asyncio.sleep(0.05)


def _step(results):
    """Look twice, compact, look once more, then answer with the results that are still visible."""
    texts = [item.text for item in results]
    if any("replaced by this summary" in text for text in texts):
        if texts[-1] == "fact 3":
            return AIMessage(content=" | ".join(texts))
        return AIMessage(content="", tool_calls=[app.call("look", number=3)])
    if len(texts) < 2:
        return AIMessage(content="", tool_calls=[app.call("look", number=len(texts) + 1)])
    return AIMessage(content="", tool_calls=[app.call(COMPACT, summary="facts 1 and 2 are known")])


app.SCRIPTS["compacts"] = _step
