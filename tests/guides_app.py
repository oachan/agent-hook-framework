"""Script models for issue #6. The task text is a JSON list of tool arguments, sent one per turn."""

import json
import sys
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

sys.path.insert(0, str(Path(__file__).parents[1] / "examples" / "portable_guides" / "src"))

from agent_hook_framework import agent  # noqa: E402
from portable_guides import from_core  # noqa: E402, F401

MODEL = "test.guides"
REQUESTS = []  # (system prompt, tool schemas) of every outer model request.


class Script(BaseChatModel):
    @property
    def _llm_type(self):
        return "guides-script"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _generate(self, messages, stop=None, run_manager=None, tools=(), **kwargs):
        REQUESTS.append(("".join(item.text for item in messages if isinstance(item, SystemMessage)), tools))
        calls = json.loads(next(item.text for item in messages if isinstance(item, HumanMessage)))
        done = sum(isinstance(item, ToolMessage) for item in messages)
        reply = AIMessage("done") if done == len(calls) else AIMessage("", tool_calls=[
            {"name": tools[0]["function"]["name"], "args": calls[done], "id": f"call-{done}"},
        ])
        return ChatResult(generations=[ChatGeneration(message=reply)])


@agent.model(MODEL)
def build():
    return Script()


try:
    from portable_guides import from_pydantic  # noqa: E402, F401
except ModuleNotFoundError:
    pass  # Pydantic AI is optional; its tests are skipped.

try:
    from portable_guides import from_graph  # noqa: E402, F401
except ModuleNotFoundError:
    pass
