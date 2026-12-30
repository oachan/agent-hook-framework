"""Everything the Worker loads for this application. Add a folder under ``skills`` to add a skill."""

import re
from pathlib import Path

from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_hook_framework import agent
from agent_hook_framework.skills import READ_SKILL, SKILL_FILE, Skills

MODEL = "skills-demo"
SKILLS = Skills.from_directory(Path(__file__).parent / "skills")


def _pairs(text: str) -> set[str]:
    return {text[i:i + 2] for i in range(len(text) - 1) if re.fullmatch(r"[\u4e00-\u9fff]{2}", text[i:i + 2])}


class DemoModel(SimpleChatModel):
    """Offline stand-in. It picks a skill only from text it can see: a name in the task, or a catalog entry."""

    @property
    def _llm_type(self) -> str:
        return "skills-demo"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools)

    def _call(self, messages, stop=None, run_manager=None, **kwargs) -> str:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return f"無法使用技能：{last.text}" if last.status == "error" else f"依照技能回答：{last.text}"
        return "沒有可用的技能，直接回答。"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        tools = {tool["function"]["name"] for tool in kwargs.get("tools", [])}
        args = self._next_file(messages) if isinstance(messages[-1], ToolMessage) else self._choose(messages)
        if args and READ_SKILL in tools:
            reads = sum(isinstance(message, ToolMessage) for message in messages)
            call = {"name": READ_SKILL, "args": args, "id": f"read-{reads + 1}"}
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])
        return super()._generate(messages, stop, run_manager, **kwargs)

    @staticmethod
    def _next_file(messages) -> dict | None:
        """Follow the first supporting file that the instructions just read point to."""
        request = messages[-2].tool_calls[0]["args"]
        path = re.search(r"[\w/-]+\.md", messages[-1].text)
        if "file" in request or messages[-1].status == "error" or path is None or path[0] == SKILL_FILE:
            return None
        return {"name": request["name"], "file": path[0]}

    @staticmethod
    def _choose(messages) -> dict | None:
        task = messages[-1].text
        if named := re.search(r"[a-z]+_[a-z_]+", task):
            return {"name": named[0]}
        catalog = "\n".join(message.text for message in messages if isinstance(message, SystemMessage))
        for name, description in re.findall(r"^- (\w+): (.+)$", catalog, re.M):
            if _pairs(description) & _pairs(task):
                return {"name": name}
        return None


@agent.model(MODEL)
def demo_model():
    # Swap in a real one here, for example: return ChatAnthropic(model=...)
    return DemoModel()
