"""Compaction and the to-do list: what the model receives, compared with the native middleware. Models are scripts."""

import unittest
from itertools import permutations

from deepagents.backends import StateBackend
from deepagents.middleware.summarization import SummarizationToolMiddleware, _DeepAgentsSummarizationMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, messages_from_dict, messages_to_dict

from agent_hook_framework import HookDispatcher, ModelRequestContext, agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.conversation import (
    COMPACT, WRITE_TODOS, CompactionHook, TodoHook, compact_conversation, compaction, estimate_tokens, todos,
)
from agent_hook_framework.integrations.deepagents import create_local_agent
from agent_hook_framework.skills import Skill, Skills, skills
from test_local_agent import ScriptedModel, action

TASK = HumanMessage(content="the task")
LIST = [{"content": "check A", "status": "completed"}, {"content": "check B", "status": "pending"}]


def turn(name, result="ok", status="success", call_id="same-id", **args):
    """One reply with one call. Every turn uses the same call ID, which the runtime allows."""
    return [action(name, call_id, **args), ToolMessage(content=result, tool_call_id=call_id, status=status)]


def look(number):
    return turn("look", f"result {number}")


def compact(summary, **options):
    return turn(COMPACT, summary=summary, **options)


def request(*turns, tools=(COMPACT, WRITE_TODOS)):
    messages = messages_to_dict([TASK, *(message for item in turns for message in item)])
    return ModelRequestContext("stub", {}, tuple(messages), tools=tuple({"type": "function", "function": {"name": n}} for n in tools))


async def seen(context, *hooks):
    return (await HookDispatcher(hooks).before_model(context)).messages


def assert_paired(case, messages):
    """Every result follows the reply that requested it, and every call has its result."""
    waiting = set()
    for message in messages:
        if message["type"] == "tool":
            case.assertIn(message["data"]["tool_call_id"], waiting)
            waiting.remove(message["data"]["tool_call_id"])
        else:
            case.assertEqual(waiting, set())
            waiting = {call["id"] for call in message["data"].get("tool_calls") or ()}
    case.assertEqual(waiting, set())


class CompactionTests(unittest.IsolatedAsyncioTestCase):
    async def test_below_the_trigger_nothing_changes(self):
        context = request(look(1), look(2))
        self.assertEqual(await seen(context, CompactionHook(10_000)), context.messages)

    async def test_the_reminder_appears_only_when_a_summary_would_help(self):
        cases = {
            "long": ([look(1), look(2)], True),
            "one turn, nothing older to leave out": ([look(1)], False),
            "right after a summary": ([look(1), look(2), compact("s")], False),
            "long again": ([look(1), look(2), compact("s"), look(3)], True),
        }
        for name, (turns, expected) in cases.items():
            with self.subTest(name):
                messages = await seen(request(*turns), CompactionHook(1))
                self.assertEqual("getting long" in str(messages[-1]), expected)
        without_tool = request(look(1), look(2), tools=("look",))
        self.assertEqual(await seen(without_tool, CompactionHook(1)), without_tool.messages)

    async def test_a_summary_replaces_older_turns_and_keeps_the_task_and_recent_results(self):
        messages = await seen(request(look(1), look(2), look(3), compact("found 1 and 2"), look(4)), CompactionHook(10_000))
        text = str(messages)
        self.assertEqual(messages[0]["data"]["content"], "the task")
        for kept in ("found 1 and 2", "result 3", "result 4"):
            self.assertIn(kept, text)
        for gone in ("result 1", "result 2"):
            self.assertNotIn(gone, text)
        assert_paired(self, messages)

    async def test_only_the_latest_summary_counts(self):
        messages = await seen(request(look(1), compact("first"), look(2), look(3), compact("second")), CompactionHook(10_000))
        self.assertNotIn("first", str(messages))
        self.assertIn("second", str(messages))
        assert_paired(self, messages)

    async def test_a_refused_summary_changes_nothing(self):
        context = request(look(1), look(2), compact(" ", status="error"))
        self.assertEqual(await seen(context, CompactionHook(10_000)), context.messages)
        with self.assertRaises(agent.ToolError):
            compact_conversation("  ")

    async def test_results_requested_together_with_the_summary_stay(self):
        together = [
            AIMessage(content="", tool_calls=[
                {"name": COMPACT, "args": {"summary": "s"}, "id": "a"}, {"name": "look", "args": {}, "id": "b"},
            ]),
            ToolMessage(content="ok", tool_call_id="a"), ToolMessage(content="new result", tool_call_id="b"),
        ]
        messages = await seen(request(look(1), look(2), together), CompactionHook(10_000))
        self.assertIn("new result", str(messages))
        assert_paired(self, messages)

    def test_settings_and_estimate(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(value), self.assertRaises(ValueError):
                compaction(trigger_tokens=value)
        chinese, english = (messages_to_dict([HumanMessage(content=text * 400)]) for text in ("訂", "a"))
        self.assertGreater(estimate_tokens(chinese), 3 * estimate_tokens(english))


class TodoTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_latest_accepted_list_is_repeated(self):
        first = turn(WRITE_TODOS, todos=[{"content": "old step", "status": "pending"}])
        broken = turn(WRITE_TODOS, status="error", todos="nonsense")
        note = (await seen(request(first, turn(WRITE_TODOS, todos=LIST), broken, look(1)), TodoHook()))[-1]["data"]["content"]
        self.assertIn("- [completed] check A\n- [pending] check B", note)
        self.assertNotIn("old step", note)

    async def test_nothing_is_added_without_a_list_or_right_after_writing_it(self):
        for turns in ([], [look(1)], [turn(WRITE_TODOS, todos=LIST)], [turn(WRITE_TODOS, todos=[]), look(1)]):
            context = request(*turns)
            self.assertEqual(await seen(context, TodoHook()), context.messages)

    async def test_the_list_survives_compaction_in_either_order(self):
        history = [turn(WRITE_TODOS, todos=LIST), look(1), look(2), compact("s"), look(3)]
        for hooks in permutations([CompactionHook(1), TodoHook()]):
            with self.subTest([type(hook).__name__ for hook in hooks]):
                messages = await seen(request(*history), *hooks)
                self.assertEqual(sum("Your current to-do list" in str(message) for message in messages), 1)
                self.assertNotIn("result 1", str(messages))
                assert_paired(self, messages)
        # Again after a second summary, when the list is older than both.
        messages = await seen(request(*history, look(4), compact("t"), look(5)), CompactionHook(10_000), TodoHook())
        self.assertIn("check B", str(messages[-1]))
        assert_paired(self, messages)


class MountingTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_capability_is_one_mount_and_leaves_nothing_behind(self):
        order = Skills([Skill("order_summary", "when asked about orders", "full text")])
        full = combine(skills(order), compaction(), todos())
        self.assertEqual([tool if isinstance(tool, str) else getattr(tool, "__agent_tool__") for tool in full["tools"]],
                         ["read_skill", COMPACT, WRITE_TODOS])
        agent.profile(**full)
        with self.assertRaises(agent.ProfileError):
            agent.profile(**combine(compaction(), compaction()))
        # Without the hooks, an earlier conversation is shown as it was recorded.
        context = request(look(1), look(2), compact("s"))
        self.assertEqual(await seen(context), context.messages)


class NativeComparison(unittest.IsolatedAsyncioTestCase):
    """The same script on the native middleware. Native triggers count messages here, ours estimates tokens."""

    history = [TASK, *look(1), *look(2), *look(3)]

    async def native(self, model, summary, *, trigger):
        engine = _DeepAgentsSummarizationMiddleware(
            model, backend=StateBackend(), trigger=("messages", trigger), keep=("messages", 2), summarizer=summary,
        )
        runtime = create_local_agent(model, dispatcher=HookDispatcher(), middleware=[engine, SummarizationToolMiddleware(engine)])
        messages = [message.model_copy(update={"id": None}) for message in self.history]
        return await runtime.ainvoke({"messages": messages}, {"configurable": {"thread_id": "t"}})

    async def test_the_model_asks_for_compaction(self):
        summary = ScriptedModel(answers=[AIMessage(content="summary of 1 and 2")])
        model = ScriptedModel(answers=[action(COMPACT, "c"), AIMessage(content="done")])
        state = await self.native(model, summary, trigger=12)
        ours = await seen(request(look(1), look(2), look(3), compact("summary of 1 and 2")), CompactionHook(10_000))
        for messages in (model._requests[-1], messages_from_dict(list(ours))):
            text = str(messages)
            self.assertIn("summary of 1 and 2", text)
            self.assertIn("result 3", text)
            self.assertNotIn("result 1", text)
        # Native pays for one more model call, and drops the task itself unless the summary repeats it.
        self.assertEqual((len(model._requests), len(summary._requests)), (2, 1))
        self.assertNotIn("the task", str(model._requests[-1]))
        self.assertIn("the task", str(ours))
        self.assertIn("result 1", str(state["messages"]))

    async def test_over_the_trigger_native_compacts_without_asking(self):
        summary = ScriptedModel(answers=[AIMessage(content="summary")])
        model = ScriptedModel(answers=[AIMessage(content="done")])
        await self.native(model, summary, trigger=6)
        self.assertEqual((len(model._requests), len(summary._requests)), (1, 1))
        self.assertNotIn("result 1", str(model._requests[0]))
        # Ours only asks: this request still holds everything, and the model may ignore the note.
        ours = await seen(request(look(1), look(2), look(3)), CompactionHook(1))
        self.assertIn("result 1", str(ours))
        self.assertIn("getting long", str(ours[-1]))

    async def test_native_keeps_the_list_in_state_and_does_not_repeat_it(self):
        model = ScriptedModel(answers=[action(WRITE_TODOS, "w", todos=LIST), action("ls", "l", path="/"), AIMessage(content="done")])
        runtime = create_local_agent(model, dispatcher=HookDispatcher(), todo=True)
        state = await runtime.ainvoke({"messages": [TASK]}, {"configurable": {"thread_id": "t"}})
        self.assertEqual(state["todos"], LIST)
        self.assertIsInstance(model._requests[-1][-1], ToolMessage)
        ours = await seen(request(turn(WRITE_TODOS, todos=LIST), look(1)), TodoHook())
        self.assertIn("check B", str(ours[-1]))


if __name__ == "__main__":
    unittest.main()
