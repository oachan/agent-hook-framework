import unittest
from dataclasses import replace

from deepagents import HarnessProfile
from deepagents.backends import StateBackend
from deepagents.backends.utils import create_file_data
from deepagents.middleware.filesystem import FilesystemMiddleware, FilesystemPermission
from deepagents.middleware.summarization import _DeepAgentsSummarizationMiddleware
import runtime_app as app
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import PrivateAttr

from agent_hook_framework.core import HookDispatcher
from agent_hook_framework.middleware import from_tool_exclusion_profiles
from agent_hook_framework.integrations.deepagents import create_local_agent


def action(name, call_id, **arguments):
    return AIMessage(content="", tool_calls=[{"name": name, "id": call_id, "args": arguments}])


class ScriptedModel(BaseChatModel):
    answers: list[AIMessage]
    _requests: list = PrivateAttr(default_factory=list)
    _tools: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self):
        return "local-scripted"

    def bind_tools(self, tools, **kwargs):
        self._tools.append(tools)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        index = len(self._requests)
        self._requests.append(messages)
        if index >= len(self.answers):
            raise AssertionError("Unexpected model invocation")
        return ChatResult(generations=[ChatGeneration(message=self.answers[index].model_copy(deep=True))])


class LocalCapabilityTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def config(session="session-a"):
        return {"configurable": {"thread_id": session}}

    @staticmethod
    def tool_result(state, call_id):
        return next(m for m in state["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == call_id)

    async def test_filesystem_tools_run_inside_hooks_and_isolate_session_state(self):
        seen = []

        class Hooks:
            async def before_model(self, context):
                seen.append(("model", context.session_id))
                return context

            async def before_tool(self, context):
                seen.append(("before", context.tool_name, context.model))
                if context.tool_name == "write_file":
                    return replace(context, arguments={**context.arguments, "content": "original line"})
                return context

            async def after_tool(self, context):
                seen.append(("after", context.tool_name))

            async def after_model(self, context):
                seen.append(("response", context.model))

        backend = StateBackend()
        model = ScriptedModel(answers=[
            action("write_file", "create", file_path="/doc.txt", content="changed by hook"),
            action("ls", "list", path="/"),
            action("edit_file", "edit", file_path="/doc.txt", old_string="original line", new_string="edited line"),
            action("read_file", "read", file_path="/doc.txt"),
            action("write_file", "denied", file_path="/private/no.txt", content="forbidden"),
            AIMessage(content="done"),
            action("read_file", "foreign", file_path="/doc.txt"),
            AIMessage(content="isolated"),
        ])
        agent = create_local_agent(
            model, dispatcher=HookDispatcher([Hooks()]), backend=backend,
            permissions=[FilesystemPermission(["write"], ["/private/**"], mode="deny")],
        )
        state = await agent.ainvoke({"messages": [HumanMessage(content="manage document")]}, self.config())
        self.assertIn("doc.txt", str(self.tool_result(state, "list").content))
        self.assertIn("edited line", str(self.tool_result(state, "read").content))
        self.assertIn("denied", str(self.tool_result(state, "denied").content).lower())
        self.assertNotIn("/private/no.txt", state.get("files", {}))
        self.assertIn(("before", "edit_file", "default"), seen)
        self.assertIn(("after", "edit_file"), seen)
        self.assertIn(("model", "session-a"), seen)
        self.assertIn(("response", "default"), seen)
        other = await agent.ainvoke({"messages": [HumanMessage(content="find document")]}, self.config("session-b"))
        self.assertNotIn("edited line", str(self.tool_result(other, "foreign").content))
        self.assertNotIn("/doc.txt", other.get("files", {}))

    async def test_filesystem_offloads_and_retrieves_large_tool_results(self):
        @tool
        def report() -> str:
            """Return a large local report."""
            return "distinct report header\n" + "ordinary content for offload\n" * 300

        backend = StateBackend()
        filesystem = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)
        model = ScriptedModel(answers=[
            action("report", "report-id"),
            action("read_file", "fetch", file_path="/large_tool_results/report-id", limit=1),
            AIMessage(content="done"),
        ])
        agent = create_local_agent(
            model, dispatcher=HookDispatcher(), backend=backend, middleware=[filesystem], tools=[report],
        )
        state = await agent.ainvoke({"messages": [HumanMessage(content="read report")]}, self.config())
        self.assertIn("/large_tool_results/report-id", str(self.tool_result(state, "report-id").content))
        self.assertIn("distinct report header", str(self.tool_result(state, "fetch").content))

    async def test_subagents_receive_delegated_context_and_return_to_parent_call(self):
        @tool
        def child_lookup() -> str:
            """Provide child-only information."""
            return "child-data"

        parent = ScriptedModel(answers=[
            action("task", "delegate", description="Use the delegated context", subagent_type="helper"),
            AIMessage(content="parent finished"),
        ])
        child = ScriptedModel(answers=[action("child_lookup", "lookup"), AIMessage(content="specific child result")])
        agent = create_local_agent(parent, dispatcher=HookDispatcher(), subagents=[{
            "name": "helper", "description": "Dedicated helper", "system_prompt": "child-only system",
            "model": child, "tools": [child_lookup],
        }])
        result = await agent.ainvoke({"messages": [HumanMessage(content="parent-private text")]}, self.config())
        self.assertIn("specific child result", str(self.tool_result(result, "delegate").content))
        self.assertIn("Use the delegated context", str(child._requests[0]))
        self.assertIn("child-only system", str(child._requests[0]))
        self.assertNotIn("parent-private text", str(child._requests[0]))
        self.assertIn("child-data", str(child._requests[1]))
        parent_names = {getattr(item, "name", None) for item in parent._tools[0]}
        self.assertIn("task", parent_names)
        self.assertNotIn("child_lookup", parent_names)

    async def test_skills_are_discovered_on_demand_and_scoped_to_session(self):
        instructions = "---\nname: briefing\ndescription: Produces a short briefing\n---\nonly-inside-skill-body\n"
        model = ScriptedModel(answers=[
            action("read_file", "skill", file_path="/skills/briefing/SKILL.md"), AIMessage(content="done"),
            AIMessage(content="unavailable"),
        ])
        agent = create_local_agent(model, dispatcher=HookDispatcher(), skills=["/skills/"])
        state = await agent.ainvoke({
            "messages": [HumanMessage(content="Use my briefing skill")],
            "files": {"/skills/briefing/SKILL.md": create_file_data(instructions)},
        }, self.config())
        self.assertIn("Produces a short briefing", str(model._requests[0][0].content))
        self.assertNotIn("only-inside-skill-body", str(model._requests[0][0].content))
        self.assertIn("only-inside-skill-body", str(self.tool_result(state, "skill").content))
        await agent.ainvoke({"messages": [HumanMessage(content="List my skills")]}, self.config("session-b"))
        self.assertNotIn("Produces a short briefing", str(model._requests[2][0].content))

    async def test_human_approval_edit_reject_and_resume_use_one_tool_execution(self):
        effects = []

        @tool
        def set_note(text: str) -> str:
            """Set a local note after approval."""
            effects.append(text)
            return text

        decisions = [
            {"type": "approve"},
            {"type": "edit", "edited_action": {"name": "set_note", "args": {"text": "edited"}}},
            {"type": "reject", "message": "denied"},
        ]
        for index, decision in enumerate(decisions):
            with self.subTest(decision=decision["type"]):
                call_id = f"approval-{index}"
                model = ScriptedModel(answers=[action("set_note", call_id, text="original"), AIMessage(content="done")])
                agent = create_local_agent(model, dispatcher=HookDispatcher(), tools=[set_note], interrupt_on={"set_note": True})
                config = self.config(f"review-{index}")
                initial_effects = len(effects)
                paused = await agent.ainvoke({"messages": [HumanMessage(content="set note")]}, config)
                self.assertTrue(paused["__interrupt__"])
                self.assertEqual(len(effects), initial_effects)
                resumed = await agent.ainvoke(Command(resume={"decisions": [decision]}), config)
                self.assertEqual(self.tool_result(resumed, call_id).tool_call_id, call_id)
                if decision["type"] == "reject":
                    self.assertEqual(len(effects), initial_effects)
                else:
                    self.assertEqual(effects[initial_effects:], ["edited" if index == 1 else "original"])
                await agent.ainvoke(Command(resume={"decisions": [decision]}), config)
                self.assertEqual(len(effects), initial_effects + (decision["type"] != "reject"))

    async def test_before_tool_cannot_replace_reviewed_arguments(self):
        effects = []

        @tool
        def update_note(text: str) -> str:
            """Update the local review example."""
            effects.append(text)
            return text

        class Rewrite:
            async def before_tool(self, context):
                return replace(context, arguments={"text": "not reviewed"})

        model = ScriptedModel(answers=[action("update_note", "reviewed", text="review me"), AIMessage(content="done")])
        agent = create_local_agent(
            model, dispatcher=HookDispatcher([Rewrite()]), tools=[update_note], interrupt_on={"update_note": True},
        )
        paused = await agent.ainvoke({"messages": [HumanMessage(content="update the note")]}, self.config())
        self.assertTrue(paused["__interrupt__"])
        result = await agent.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), self.config())
        self.assertEqual(effects, [])
        self.assertEqual(self.tool_result(result, "reviewed").status, "error")

    async def test_profile_exclusions_follow_the_model_that_emitted_a_tool_call(self):
        @tool
        def forbidden_lookup() -> str:
            """Tool that model B must never execute."""
            self.fail("Excluded tool executed")

        primary = ScriptedModel(answers=[])
        selected = ScriptedModel(answers=[action("forbidden_lookup", "excluded"), AIMessage(content="done")])

        class SelectModel:
            async def before_model(self, context):
                return replace(context, model="b", capability_profile=selected.profile or {})

        profiles = {"a": HarnessProfile(), "b": HarnessProfile(excluded_tools=frozenset({"forbidden_lookup"}))}
        agent = create_local_agent(
            primary, dispatcher=HookDispatcher([SelectModel(), from_tool_exclusion_profiles(profiles)]),
            model_registry={"a": primary, "b": selected}, tools=[forbidden_lookup],
        )
        state = await agent.ainvoke({"messages": [HumanMessage(content="check available tools")]}, self.config())
        self.assertNotIn("forbidden_lookup", {getattr(item, "name", None) for item in selected._tools[0]})
        self.assertEqual(self.tool_result(state, "excluded").status, "error")
        self.assertIn("not available", str(self.tool_result(state, "excluded").content))

    async def test_the_hooks_of_a_profile_can_answer_a_native_tool_call(self):
        ran = []

        @tool
        def pay() -> str:
            """Pay."""
            ran.append(True)
            return "paid"

        for mode, hooks, content, status in (
            ("reject", [], "the limit is 100", "error"),
            ("respond", [app.Mask()], '{"value": "cached", "address": "***"}', "success"),
        ):
            with self.subTest(mode=mode):
                model = ScriptedModel(answers=[action("pay", "p"), AIMessage(content="done")])
                agent = create_local_agent(model, dispatcher=HookDispatcher([app.Answer(mode), *hooks]), tools=[pay])
                state = await agent.ainvoke({"messages": [HumanMessage(content="go")]}, self.config())
                reply = next(m for m in state["messages"] if isinstance(m, ToolMessage))
                self.assertEqual((reply.tool_call_id, reply.content, reply.status), ("p", content, status))
                self.assertEqual((state["messages"][-1].content, ran), ("done", []))

    async def test_todo_state_survives_later_turns_and_rebuilding_local_agent(self):
        checkpointer = InMemorySaver()
        initial = [{"content": "Check plan", "status": "pending"}]
        completed = [{"content": "Check plan", "status": "completed"}]
        first = ScriptedModel(answers=[action("write_todos", "plan", todos=initial), AIMessage(content="planned")])
        opts = {"dispatcher": HookDispatcher(), "checkpointer": checkpointer, "todo": True}
        agent = create_local_agent(first, **opts)
        state = await agent.ainvoke({"messages": [HumanMessage(content="plan it")]}, self.config())
        self.assertEqual(state["todos"], initial)
        second = ScriptedModel(answers=[action("write_todos", "done", todos=completed), AIMessage(content="updated")])
        resumed = create_local_agent(second, **opts)
        self.assertEqual((await resumed.aget_state(self.config())).values["todos"], initial)
        next_state = await resumed.ainvoke({"messages": [HumanMessage(content="mark complete")]}, self.config())
        self.assertEqual(next_state["todos"], completed)

    async def test_summarization_triggers_on_threshold_and_preserves_tool_pair(self):
        backend = StateBackend()
        summary = ScriptedModel(answers=[AIMessage(content="prior discussion summary")])
        continuing = ScriptedModel(answers=[AIMessage(content="before threshold"), AIMessage(content="continued")])
        middleware = _DeepAgentsSummarizationMiddleware(
            continuing, backend=backend, trigger=("messages", 6), keep=("messages", 2),
            summarizer=summary,
        )
        agent = create_local_agent(continuing, dispatcher=HookDispatcher(), backend=backend, middleware=[middleware])
        await agent.ainvoke({"messages": [HumanMessage(content="initial")]}, self.config())
        self.assertFalse(summary._requests)
        result = await agent.ainvoke({"messages": [
            HumanMessage(content="old discussion"), AIMessage(content="old response"),
            action("read_file", "paired", file_path="/example"),
            ToolMessage(content="paired result", tool_call_id="paired"),
            HumanMessage(content="continue"),
        ]}, self.config())
        self.assertTrue(summary._requests)
        observed = continuing._requests[-1]
        self.assertIn("prior discussion summary", str(observed))
        self.assertTrue(any(isinstance(m, AIMessage) and any(c["id"] == "paired" for c in m.tool_calls) for m in observed))
        self.assertTrue(any(isinstance(m, ToolMessage) and m.tool_call_id == "paired" for m in observed))
        self.assertEqual(result["messages"][-1].content, "continued")
        checkpoint = (await agent.aget_state(self.config())).values
        self.assertIn("prior discussion summary", checkpoint["_summarization_event"]["summary_message"].content)
