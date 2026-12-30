"""Issue #2, boundary cases: what Hooks and tools cannot replace on a platform that owns the loop."""

import unittest

from deepagents.middleware import UnsupportedContentMiddleware
from deepagents.middleware._tool_exclusion import _ToolExclusionMiddleware
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, messages_to_dict

from agent_hook_framework.middleware import from_middleware
from profile_double import ProfileDouble

CONTENT = [
    {"type": "text", "text": "Read the chart."},
    {"type": "image", "url": "https://example.test/plot.png"},
    {"type": "text", "text": "Keep this note."},
]


def answer(request):
    return "done", []


def insist_on_writing(request):
    """Ask for write_note once, even when its schema is hidden."""
    if any(message["type"] == "tool" for message in request.messages):
        return "done", []
    return "", [{"name": "write_note", "args": {"text": "hi"}, "id": "call-1"}]


class ReadOnly:
    """A platform that lets a Hook observe model requests but discards what it returns."""

    def __init__(self, hook):
        self._hook = hook

    async def before_model(self, context):
        await self._hook.before_model(context)


class UnsupportedContentBoundary(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.models = {
            "text": FakeListChatModel(responses=["x"], profile={"image_inputs": False}),
            "vision": FakeListChatModel(responses=["x"], profile={"image_inputs": True}),
        }
        self.hook = from_middleware(UnsupportedContentMiddleware(), models=self.models)

    async def run_with(self, name, hook, capabilities=None):
        profile = ProfileDouble(answer, hooks=[hook], model_name=name, capabilities=capabilities)
        return await profile.run(CONTENT)

    async def native(self, name):
        seen = []

        async def capture(request):
            seen.extend(messages_to_dict(request.messages))
            return ModelResponse(result=[AIMessage(content="x")])

        await UnsupportedContentMiddleware().awrap_model_call(
            ModelRequest(model=self.models[name], messages=[HumanMessage(content=CONTENT)]), capture,
        )
        return seen[0]["data"]["content"]

    async def test_switching_models_changes_only_the_request(self):
        for name in self.models:
            with self.subTest(model=name):
                trace = await self.run_with(name, self.hook, self.models[name].profile)
                sent = trace.requests[0].messages[0]["data"]["content"]
                self.assertEqual(sent, await self.native(name))
                self.assertEqual(CONTENT[1] in sent, name == "vision")
                self.assertEqual(trace.history[0]["data"]["content"], CONTENT)

    async def test_read_only_hook_cannot_convert_and_missing_capabilities_stop_the_call(self):
        trace = await self.run_with("text", ReadOnly(self.hook), self.models["text"].profile)
        self.assertEqual(trace.requests[0].messages[0]["data"]["content"], CONTENT)
        with self.assertRaisesRegex(ValueError, "Capability profile"):
            await self.run_with("text", self.hook)


class ToolExclusionBoundary(unittest.IsolatedAsyncioTestCase):
    async def run_with(self, *hooks, guarded=False):
        writes = []

        def write_note(text: str) -> str:
            """Write a note."""
            if guarded:
                raise PermissionError("write_note is not allowed")
            writes.append(text)
            return "saved"

        trace = await ProfileDouble(insist_on_writing, hooks=hooks, tools=[write_note]).run("hi")
        result = trace.history[2]["data"]
        self.assertEqual(result["tool_call_id"], "call-1")
        return len(trace.requests[0].tools), len(trace.tool_entries), len(writes), result["status"]

    async def test_hiding_blocking_and_self_protection_are_different(self):
        native = from_middleware(_ToolExclusionMiddleware(excluded=frozenset({"write_note"})), models={})

        class HideOnly:
            before_model = staticmethod(native.before_model)

        class BlockOnly:
            before_tool = staticmethod(native.before_tool)

        # (schemas shown to the model, tool entries, writes, result status)
        self.assertEqual(await self.run_with(), (1, 1, 1, "success"))
        self.assertEqual(await self.run_with(HideOnly()), (0, 1, 1, "success"))
        self.assertEqual(await self.run_with(BlockOnly()), (1, 0, 0, "error"))
        self.assertEqual(await self.run_with(native), (0, 0, 0, "error"))
        self.assertEqual(await self.run_with(guarded=True), (1, 1, 0, "error"))


class HumanApprovalBoundary(unittest.IsolatedAsyncioTestCase):
    async def test_a_hook_can_refuse_but_the_run_ends_without_waiting_for_a_person(self):
        writes = []

        def write_note(text: str) -> str:
            """Write a note."""
            writes.append(text)
            return "saved"

        class RequireApproval:
            async def before_tool(self, context):
                raise PermissionError(f"{context.tool_name} needs approval")

        trace = await ProfileDouble(insist_on_writing, hooks=[RequireApproval()], tools=[write_note]).run("hi")
        self.assertEqual((trace.tool_entries, writes), ([], []))
        self.assertEqual(trace.history[2]["data"]["content"], "Error: write_note needs approval")
        # The model already answered. Nothing is left pending that a later approval could resume.
        self.assertEqual(trace.answer, "done")


if __name__ == "__main__":
    unittest.main()
