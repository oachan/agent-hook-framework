"""Issue #8: a skills folder with supporting files, shipped as a package, against native Deep Agents."""

import sys
import unittest
from pathlib import Path

from deepagents.backends.utils import create_file_data
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent_hook_framework import HookDispatcher
from agent_hook_framework.integrations.deepagents import create_local_agent
from profile_double import ProfileDouble

PACKAGE = Path(__file__).parents[1] / "examples" / "order_skills" / "src"
sys.path.insert(0, str(PACKAGE))
from order_skills import SKILLS, order_skills  # noqa: E402

FOLDER = PACKAGE / "order_skills" / "skills"
MARKER = "FMT-7Q2X"  # Only in order_summary/reference/status_codes.md.
SCRIPT = ("SKILL.md", "reference/status_codes.md")


class NativeScript(BaseChatModel):
    """Read the instructions, then the file they mention, with the native file tool."""

    @property
    def _llm_type(self):
        return "native-script"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        done = sum(isinstance(message, ToolMessage) for message in messages)
        if done == len(SCRIPT):
            reply = AIMessage(content="done")
        else:
            args = {"file_path": f"/skills/order_summary/{SCRIPT[done]}"}
            reply = AIMessage(content="", tool_calls=[{"name": "read_file", "args": args, "id": f"c{done}"}])
        return ChatResult(generations=[ChatGeneration(message=reply)])


def scripted(request):
    done = sum(message["type"] == "tool" for message in request.messages)
    if done == len(SCRIPT):
        return "done", []
    return "", [{"name": "read_skill", "args": {"name": "order_summary", "file": SCRIPT[done]}, "id": f"c{done}"}]


class PackagedHarness(unittest.IsolatedAsyncioTestCase):
    async def test_the_same_folder_gives_the_same_content_as_native(self):
        files = {
            f"/skills/{file.relative_to(FOLDER).as_posix()}": create_file_data(file.read_text(encoding="utf-8"))
            for file in FOLDER.rglob("*") if file.is_file()
        }
        native = create_local_agent(NativeScript(), dispatcher=HookDispatcher(), skills=["/skills/"])
        state = await native.ainvoke(
            {"messages": [HumanMessage(content="A123")], "files": files}, {"configurable": {"thread_id": "t"}},
        )
        expected = [message.text for message in state["messages"] if isinstance(message, ToolMessage)]
        trace = await ProfileDouble(scripted, **order_skills(only=["order_summary"])).run("A123")
        actual = [message["data"]["content"] for message in trace.history if message["type"] == "tool"]
        self.assertEqual([MARKER in text for text in expected], [False, True])
        self.assertEqual([MARKER in text for text in actual], [False, True])
        # Native keeps the header and numbers the lines; the text itself is the same.
        skill = next(iter(SKILLS.select("order_summary")))
        for text, result in zip((skill.instructions, skill.files[SCRIPT[1]].strip()), zip(expected, actual)):
            for item in result:
                self.assertIn(text, item)

    async def test_another_agent_cannot_read_the_files(self):
        trace = await ProfileDouble(scripted, **order_skills(only=["refund_policy"])).run("A123")
        results = [message["data"] for message in trace.history if message["type"] == "tool"]
        self.assertEqual([item["status"] for item in results], ["error", "error"])
        self.assertNotIn(MARKER, str(trace))
        self.assertNotIn("status_codes", str([item["content"] for item in results]))


if __name__ == "__main__":
    unittest.main()
