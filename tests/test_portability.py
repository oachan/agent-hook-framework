"""Issue #8 inventory: the first behaviour that is lost when a capability leaves the Deep Agents runtime.

Each class starts from the native behaviour, then removes one dependency at a time. Models are scripts.
"""

import tempfile
import unittest
from dataclasses import dataclass, field, replace

from deepagents.backends import FilesystemBackend, StateBackend
from deepagents.backends.utils import create_file_data
from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from deepagents.middleware.summarization import SummarizationToolMiddleware, _DeepAgentsSummarizationMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, messages_from_dict, messages_to_dict
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

from agent_hook_framework import HookDispatcher, ModelRequestContext
from agent_hook_framework.integrations.deepagents import create_local_agent
from agent_hook_framework.middleware import ToolCallStatus, repair_tool_call_history
from agent_hook_framework.skills import Skills
from profile_double import ProfileDouble
from test_local_agent import ScriptedModel, action


def thread(name="session-a"):
    return {"configurable": {"thread_id": name}}


def result_of(messages, call_id):
    return next(m for m in messages if isinstance(m, ToolMessage) and m.tool_call_id == call_id)


def scripted(*turns):
    """A model for ProfileDouble that plays (text, calls) in order."""
    remaining = iter(turns)
    return lambda request: next(remaining)


def call(name, call_id, **args):
    return {"name": name, "args": args, "id": call_id}


def tool_data(trace, call_id):
    return next(m["data"] for m in trace.history if m["type"] == "tool" and m["data"]["tool_call_id"] == call_id)


class SeenTools:
    def __init__(self):
        self.names = []

    async def before_tool(self, context):
        self.names.append(context.tool_name)


class Backend(unittest.IsolatedAsyncioTestCase):
    """Native baseline: test_local_agent, filesystem tests."""

    async def test_a_hook_can_offload_a_result_but_only_a_tool_can_bring_it_back(self):
        stored = {}

        class Offload:
            async def after_tool(self, context):
                if context.tool_name == "report":
                    stored[context.tool_call_id] = context.result
                    return replace(context, result=f"stored as {context.tool_call_id}")

        def report() -> str:
            """Return a long report."""
            return "distinct header\n" + "filler\n" * 300

        def fetch(ref: str) -> str:
            """Read a stored result."""
            return stored[ref]

        for tools, found in (([report], False), ([report, fetch], True)):
            with self.subTest(tools=len(tools)):
                stored.clear()
                model = scripted(("", [call("report", "r1")]), ("", [call("fetch", "f1", ref="r1")]), ("done", []))
                trace = await ProfileDouble(model, hooks=[Offload()], tools=tools).run("read the report")
                self.assertEqual(tool_data(trace, "r1")["content"], "stored as r1")
                self.assertIn("distinct header", stored["r1"])
                self.assertEqual("distinct header" in tool_data(trace, "f1")["content"], found)
                self.assertEqual(tool_data(trace, "f1")["status"], "success" if found else "error")


class Subagent(unittest.IsolatedAsyncioTestCase):
    """Native baseline: test_local_agent, subagent test."""

    async def test_native_parent_hooks_do_not_see_the_tools_of_the_child(self):
        @tool
        def child_lookup() -> str:
            """Provide child-only information."""
            return "child-data"

        parent = ScriptedModel(answers=[
            action("task", "delegate", description="look it up", subagent_type="helper"), AIMessage(content="done"),
        ])
        child = ScriptedModel(answers=[action("child_lookup", "lookup"), AIMessage(content="child result")])
        seen = SeenTools()
        agent = create_local_agent(parent, dispatcher=HookDispatcher([seen]), subagents=[{
            "name": "helper", "description": "Helper", "system_prompt": "child", "model": child, "tools": [child_lookup],
        }])
        state = await agent.ainvoke({"messages": [HumanMessage(content="start")]}, thread())
        self.assertEqual(result_of(state["messages"], "delegate").content, "child result")
        self.assertIn("child-data", str(child._requests[1]))
        self.assertEqual(seen.names, ["task"])

    async def test_without_the_task_tool_nothing_starts_a_child_and_a_tool_must_bring_its_own_runtime(self):
        children = []

        def child_lookup() -> str:
            """Provide child-only information."""
            return "child-data"

        async def task(description: str) -> str:
            """Delegate a task."""
            child = ProfileDouble(
                scripted(("", [call("child_lookup", "lookup")]), ("child result", [])),
                tools=[child_lookup], system_prompt="child system",
            )
            children.append(await child.run(description))
            return children[-1].answer

        def parent():
            return scripted(("", [call("task", "delegate", description="look it up")]), ("done", []))

        seen = SeenTools()
        trace = await ProfileDouble(parent(), hooks=[seen]).run("parent-private text")
        self.assertEqual(tool_data(trace, "delegate")["status"], "error")
        self.assertEqual((seen.names, children), ([], []))

        trace = await ProfileDouble(parent(), hooks=[seen], tools=[task]).run("parent-private text")
        self.assertEqual(tool_data(trace, "delegate")["content"], "child result")
        self.assertNotIn("parent-private text", str(children[0].requests))
        self.assertNotIn("child-data", str(trace.history))
        self.assertEqual({t["function"]["name"] for t in children[0].requests[0].tools}, {"child_lookup"})
        self.assertEqual(seen.names, ["task"])


class History(unittest.IsolatedAsyncioTestCase):
    async def test_a_rebuilt_native_agent_needs_the_same_checkpointer_to_continue(self):
        saver = InMemorySaver()
        first = ScriptedModel(answers=[action("ls", "list", path="/"), AIMessage(content="first answer")])
        await create_local_agent(first, dispatcher=HookDispatcher(), checkpointer=saver).ainvoke(
            {"messages": [HumanMessage(content="first question")]}, thread(),
        )
        for checkpointer, kept in ((saver, True), (InMemorySaver(), False)):
            with self.subTest(kept=kept):
                model = ScriptedModel(answers=[AIMessage(content="second answer")])
                await create_local_agent(model, dispatcher=HookDispatcher(), checkpointer=checkpointer).ainvoke(
                    {"messages": [HumanMessage(content="second question")]}, thread(),
                )
                (request,) = model._requests
                self.assertEqual("first question" in str(request), kept)
                self.assertEqual(any(isinstance(m, ToolMessage) and m.tool_call_id == "list" for m in request), kept)

    async def test_repair_without_tool_state_reports_a_running_call_as_failed(self):
        messages = [HumanMessage(content="go", id="h"), action("slow", "running")]
        middleware = PatchToolCallsMiddleware()
        native = middleware.before_agent({"messages": messages}, Runtime())["messages"]
        self.assertEqual(result_of(native, "running").status, "error")

        class RepairFromMessagesOnly:
            async def before_model(self, context):
                patched = middleware.before_agent({"messages": messages_from_dict(context.messages)}, Runtime())
                return replace(context, messages=tuple(messages_to_dict(patched["messages"][1:]))) if patched else None

        history = tuple(messages_to_dict(messages))
        context = ModelRequestContext("stub", {}, history)
        projected = await HookDispatcher([RepairFromMessagesOnly()]).before_model(context)
        self.assertEqual(projected.messages[-1]["data"]["status"], "error")
        self.assertEqual(context.messages, history)  # The projection never reaches the stored history.

        informed = repair_tool_call_history(middleware, history, statuses={"running": ToolCallStatus.RUNNING})
        self.assertEqual((informed.messages, informed.ready_for_model), (history, False))


@dataclass
class SummaryHook:
    """The smallest summary hook. ``summarize`` and ``store`` are the dependencies under test."""

    trigger: int = 6
    keep: int = 2
    summarize: object = None
    store: dict | None = None
    calls: list = field(default_factory=list)

    async def before_model(self, context):
        saved = (self.store or {}).get(context.session_id)
        cutoff, summary = saved or (0, None)
        visible = context.messages[cutoff:]
        if len(visible) + bool(saved) >= self.trigger and self.summarize is not None:
            cutoff = len(context.messages) - self.keep
            # A result must stay with the message that requested it.
            while cutoff and context.messages[cutoff]["type"] == "tool":
                cutoff -= 1
            self.calls.append(cutoff)
            summary = self.summarize(context.messages[:cutoff])
            if self.store is not None:
                self.store[context.session_id] = (cutoff, summary)
            visible = context.messages[cutoff:]
        if summary is None:
            return None
        return replace(context, messages=({"type": "human", "data": {"content": summary}}, *visible))


def long_history():
    return [
        HumanMessage(content="old question"), AIMessage(content="old answer"), HumanMessage(content="more"),
        AIMessage(content="noted"), action("lookup", "paired"), ToolMessage(content="paired result", tool_call_id="paired"),
    ]


def request(messages, session="session-a"):
    return ModelRequestContext("stub", {}, tuple(messages_to_dict(messages)), session_id=session)


class Summary(unittest.IsolatedAsyncioTestCase):
    async def test_a_hook_injects_a_given_summary_but_cannot_produce_one_by_itself(self):
        given = SummaryHook(store={"session-a": (4, "given summary")})
        projected = await HookDispatcher([given]).before_model(request(long_history()))
        self.assertEqual(projected.messages[0]["data"]["content"], "given summary")
        self.assertEqual(given.calls, [])
        empty = await HookDispatcher([SummaryHook()]).before_model(request(long_history()))
        self.assertEqual(len(empty.messages), 6)

    async def test_without_a_store_every_turn_pays_for_another_summary(self):
        history = long_history()
        for store, expected in ((None, 2), ({}, 1)):
            with self.subTest(store=store is not None):
                hook = SummaryHook(summarize=lambda messages: "generated summary", store=store)
                for extra in ([], [AIMessage(content="answer"), HumanMessage(content="next")]):
                    projected = await HookDispatcher([hook]).before_model(request(history + extra))
                    self.assertIn("generated summary", str(projected.messages[0]))
                self.assertEqual(len(hook.calls), expected)


class Compaction(unittest.IsolatedAsyncioTestCase):
    def native(self, model, summary, saver, *, trigger=6, manual=False):
        engine = _DeepAgentsSummarizationMiddleware(
            model, backend=StateBackend(), trigger=("messages", trigger), keep=("messages", 2), summarizer=summary,
        )
        middleware = [engine, SummarizationToolMiddleware(engine)] if manual else [engine]
        return create_local_agent(model, dispatcher=HookDispatcher(), middleware=middleware, checkpointer=saver)

    async def test_native_automatic_compaction_survives_a_rebuild_only_with_its_checkpoint(self):
        saver = InMemorySaver()
        summary = ScriptedModel(answers=[AIMessage(content="first summary")])
        model = ScriptedModel(answers=[AIMessage(content="answer")])
        state = await self.native(model, summary, saver).ainvoke({"messages": long_history()}, thread())
        self.assertEqual(len(summary._requests), 1)
        self.assertIn("old question", str(state["messages"]))
        event = (await self.native(model, summary, saver).aget_state(thread())).values["_summarization_event"]
        self.assertIn("old question", str(state["files"][event["file_path"]]))

        again = ScriptedModel(answers=[AIMessage(content="answer 2")])
        unused = ScriptedModel(answers=[])
        rebuilt = self.native(again, unused, saver)
        await rebuilt.ainvoke({"messages": [HumanMessage(content="next")]}, thread())
        (seen,) = again._requests
        self.assertEqual(unused._requests, [])
        self.assertIn("first summary", str(seen))
        self.assertNotIn("old question", str(seen))
        self.assertEqual(result_of(seen, "paired").content, "paired result")
        self.assertEqual((await rebuilt.aget_state(thread())).values["_summarization_event"], event)

        # The same messages without the event: the summary is produced and paid for again.
        repeat = ScriptedModel(answers=[AIMessage(content="second summary")])
        fresh = ScriptedModel(answers=[AIMessage(content="answer 3")])
        await self.native(fresh, repeat, InMemorySaver()).ainvoke({"messages": state["messages"]}, thread())
        self.assertEqual(len(repeat._requests), 1)

    async def test_native_tool_trigger_changes_state_which_a_plain_tool_cannot(self):
        saver = InMemorySaver()
        summary = ScriptedModel(answers=[AIMessage(content="manual summary")])
        model = ScriptedModel(answers=[action("compact_conversation", "compact"), AIMessage(content="done")])
        agent = self.native(model, summary, saver, trigger=12, manual=True)
        state = await agent.ainvoke({"messages": long_history() + [HumanMessage(content="wrap up")]}, thread())
        self.assertEqual(len(summary._requests), 1)
        self.assertIn("compacted", result_of(state["messages"], "compact").content)
        self.assertNotIn("old question", str(model._requests[-1]))
        self.assertIn("manual summary", str(model._requests[-1]))

        early = ScriptedModel(answers=[action("compact_conversation", "early"), AIMessage(content="done")])
        refused = await self.native(early, ScriptedModel(answers=[]), InMemorySaver(), trigger=12, manual=True).ainvoke(
            {"messages": [HumanMessage(content="hello")]}, thread(),
        )
        self.assertIn("Nothing to compact", result_of(refused["messages"], "early").content)

        def compact_conversation() -> str:
            """Compact the conversation."""
            return "Conversation compacted."

        plain = scripted(("", [call("compact_conversation", "compact")]), ("done", []))
        trace = await ProfileDouble(plain, tools=[compact_conversation]).run("old question")
        self.assertEqual(tool_data(trace, "compact")["content"], "Conversation compacted.")
        self.assertIn("old question", str(trace.requests[-1].messages))

    async def test_trimming_by_count_separates_a_result_from_its_call(self):
        class KeepLast:
            async def before_model(self, context):
                return replace(context, messages=context.messages[-1:])

        def orphans(messages):
            calls = {c["id"] for m in messages if m["type"] == "ai" for c in m["data"]["tool_calls"]}
            return {m["data"]["tool_call_id"] for m in messages if m["type"] == "tool"} - calls

        trimmed = await HookDispatcher([KeepLast()]).before_model(request(long_history()))
        self.assertEqual(orphans(trimmed.messages), {"paired"})
        aware = SummaryHook(summarize=lambda messages: "summary", keep=1)
        projected = await HookDispatcher([aware]).before_model(request(long_history()))
        self.assertEqual((orphans(projected.messages), aware.calls), (set(), [4]))


class SkillReading(unittest.IsolatedAsyncioTestCase):
    BODY = "---\nname: briefing\ndescription: Produces a briefing\n---\nSee references/format.md\n"
    SKILL, ATTACHMENT = "/skills/briefing/SKILL.md", "/skills/briefing/references/format.md"

    async def test_native_reads_attachments_by_path_and_only_from_its_own_session(self):
        model = ScriptedModel(answers=[
            action("read_file", "skill", file_path=self.SKILL),
            action("read_file", "attachment", file_path=self.ATTACHMENT), AIMessage(content="done"),
            action("read_file", "foreign", file_path=self.SKILL), AIMessage(content="none"),
        ])
        agent = create_local_agent(model, dispatcher=HookDispatcher(), skills=["/skills/"])
        files = {self.SKILL: create_file_data(self.BODY), self.ATTACHMENT: create_file_data("attachment-only text")}
        state = await agent.ainvoke({"messages": [HumanMessage(content="brief")], "files": files}, thread())
        self.assertNotIn("attachment-only text", str(model._requests[1]))
        self.assertIn("attachment-only text", result_of(state["messages"], "attachment").content)
        other = await agent.ainvoke({"messages": [HumanMessage(content="brief")]}, thread("session-b"))
        self.assertIn("not found", result_of(other["messages"], "foreign").content)

    async def test_native_catalog_is_fixed_per_session_while_content_is_read_live(self):
        model = ScriptedModel(answers=[
            AIMessage(content="hello"), action("read_file", "gone", file_path=self.SKILL), AIMessage(content="done"),
        ])
        agent = create_local_agent(model, dispatcher=HookDispatcher(), skills=["/skills/"])
        await agent.ainvoke(
            {"messages": [HumanMessage(content="hi")], "files": {self.SKILL: create_file_data(self.BODY)}}, thread(),
        )
        added = create_file_data(self.BODY.replace("briefing", "later"))
        state = await agent.ainvoke({
            "messages": [HumanMessage(content="brief")], "files": {self.SKILL: None, "/skills/later/SKILL.md": added},
        }, thread())
        catalog = str(model._requests[1][0].content)
        self.assertIn("Produces a briefing", catalog)
        self.assertNotIn("Produces a later", catalog)
        self.assertIn("not found", result_of(state["messages"], "gone").content)

    async def test_native_continues_without_a_source_and_the_package_refuses_to_start(self):
        with tempfile.TemporaryDirectory() as root:
            files = FilesystemBackend(root_dir=root, virtual_mode=True)
            for backend, warned in ((StateBackend(), False), (files, True)):
                with self.subTest(backend=type(backend).__name__):
                    model = ScriptedModel(answers=[AIMessage(content="done")])
                    agent = create_local_agent(model, dispatcher=HookDispatcher(), backend=backend, skills=["/absent/"])
                    await agent.ainvoke({"messages": [HumanMessage(content="hi")]}, thread())
                    system = model._requests[0][0].text
                    self.assertIn("No skills available yet", system)
                    self.assertEqual("Cannot load skills" in system, warned)
        with self.assertRaisesRegex(ValueError, "No .*SKILL.md found"):
            Skills.from_directory("/absent")


if __name__ == "__main__":
    unittest.main()
