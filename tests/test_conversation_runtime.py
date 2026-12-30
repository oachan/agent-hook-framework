"""Compaction and the to-do list on real Temporal and PostgreSQL."""

import asyncio
import os
import unittest
from uuid import uuid4

import conversation_app as extra
import runtime_app as app
from langchain_core.messages import AIMessage

from agent_hook_framework import agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.conversation import COMPACT, WRITE_TODOS, compaction, todos
from agent_hook_framework.examples.long_task.capabilities import MODEL, ReportSize, read_order_log
from agent_hook_framework.runtime.client import connect
from agent_hook_framework.runtime.config import RuntimeConfig
from agent_hook_framework.runtime.workflow import WORKFLOW, LoopResult, LoopState
from agent_hook_framework.skills import FilterResultHook, Skill, Skills, skills
from test_agent_runtime import SeparateWorkerCase
from test_portability_runtime import PortabilityRuntimeCase, calls

LIST = [{"content": "look at everything", "status": "in_progress"}]


class ConversationTests(PortabilityRuntimeCase):
    apps = ["runtime_app", "conversation_app", "agent_hook_framework.examples.long_task.capabilities"]

    def play(self, *replies):
        remaining = iter(replies)

        def reply(results):
            item = next(remaining)
            if isinstance(item, Exception):
                raise item
            return item

        return self.script(reply)

    def requests(self, key):
        return [str(messages) for messages, _ in app.REQUESTS[key]]

    async def test_requests_shrink_while_the_record_stays_complete(self):
        key = self.play(
            calls(app.call(WRITE_TODOS, "t", todos=LIST), app.call("look", number=1)), calls(app.call("look", number=2)),
            calls(app.call(COMPACT, summary="SUMMARY")), calls(app.call("look", number=3)), AIMessage(content="done"),
        )
        result = await agent.profile(**combine(compaction(trigger_tokens=1), todos(), tools=[extra.look])).run(key)
        requests = self.requests(key)
        self.assertEqual((result.text, len(requests)), ("done", 5))
        self.assertIn("getting long", requests[2])
        for request in requests[3:]:
            self.assertNotIn("fact 1", request)
            self.assertIn("SUMMARY", request)
            self.assertIn("[in_progress] look at everything", request)
        self.assertIn("fact 1", str(result.messages))
        self.assertNotIn("Automatic note", str(result.messages))
        self.assertEqual(len(result.messages), 11)

    async def test_a_model_that_ignores_the_reminder_still_finishes(self):
        key = self.play(*(calls(app.call("look", number=n)) for n in range(4)), AIMessage(content="done"))
        result = await agent.profile(**combine(compaction(trigger_tokens=1), tools=[extra.look])).run(key)
        self.assertEqual((result.text, result.turns), ("done", 5))
        self.assertIn("fact 0", self.requests(key)[-1])

    async def test_an_empty_summary_is_refused_and_the_model_can_go_on(self):
        key = self.play(
            calls(app.call("look", number=1)), calls(app.call("look", number=2)), calls(app.call(COMPACT, summary=" ")),
            AIMessage(content="done"),
        )
        result = await agent.profile(**combine(compaction(), tools=[extra.look])).run(key)
        self.assertEqual(result.text, "done")
        self.assertIn("fact 1", self.requests(key)[-1])

    async def test_a_retried_step_sends_the_same_compacted_request(self):
        key = self.play(
            calls(app.call("look", number=1)), calls(app.call("look", number=2)), calls(app.call(COMPACT, summary="SUMMARY")),
            ConnectionError("try again"), AIMessage(content="done"),
        )
        result = await agent.profile(**combine(compaction(), tools=[extra.look])).run(key)
        self.assertEqual(result.text, "done")
        first, second = ([(m["data"]["content"], m["data"].get("tool_calls")) for m in messages] for messages, _ in app.REQUESTS[key][-2:])
        self.assertEqual(first, second)
        self.assertIn("SUMMARY", self.requests(key)[-1])

    async def test_a_continued_run_uses_the_latest_of_several_summaries(self):
        key = self.play(
            calls(app.call(WRITE_TODOS, todos=LIST)), calls(app.call("look", number=1)),
            calls(app.call(COMPACT, summary="FIRST")), calls(app.call("look", number=2)), calls(app.call("look", number=3)),
            calls(app.call(COMPACT, summary="SECOND")), AIMessage(content="part one"), AIMessage(content="part two"),
        )
        result = await agent.profile(max_turns=10, **combine(compaction(), todos(), tools=[extra.look])).run(key)
        # Continue under a new execution, as the loop does when its Temporal history grows long.
        client = await connect(RuntimeConfig.from_env())
        continued = await client.execute_workflow(
            WORKFLOW, LoopState(result.run_id, 10, next_turn=7), id=uuid4().hex,
            task_queue=os.environ["AGENT_HOOK_QUEUE"], result_type=LoopResult,
        )
        self.assertEqual(continued, LoopResult(7, True))
        last = self.requests(key)[-1]
        for kept in ("SECOND", "fact 3", "look at everything", "part one"):
            self.assertIn(kept, last)
        for gone in ("FIRST", "fact 1", "fact 2"):
            self.assertNotIn(gone, last)

    async def test_the_example_works_with_skills_and_a_result_filter(self):
        guide = Skills([Skill("stock_check", "盤點時使用", "逐筆查詢")])
        order = " ".join(f"A{number}" for number in range(1, 7))
        assistant = agent.profile(model=MODEL, max_turns=12, **combine(
            skills(guide), compaction(trigger_tokens=2_000), todos(),
            hooks=[FilterResultHook(["與答案無關"], replacement="[已遮蔽]"), ReportSize()], tools=[read_order_log],
        ))
        result = await assistant.run(f"盤點 {order}")
        self.assertEqual(result.text, "盤點完成：A1=配送中、A2=已退貨、A3=已到貨、A4=配送中、A5=已退貨、A6=已到貨")
        self.assertEqual(sum(m["type"] == "tool" and m["data"]["name"] == COMPACT for m in result.messages), 2)
        self.assertNotIn("與答案無關", str(result.messages))


class WorkerReplacementTests(SeparateWorkerCase):
    async def test_a_new_worker_continues_from_the_summary(self):
        hold, reached = self.folder / "calls.hold", self.folder / "calls.reached"
        hold.touch()
        first = self.start_worker("conversation_app")
        assistant = agent.profile(**combine(compaction(), hooks=[extra.PauseCompacted()], tools=[extra.look]))
        run = asyncio.create_task(assistant.run("compacts"))
        async with asyncio.timeout(30):
            while not reached.exists():
                await asyncio.sleep(0.05)
        first.kill()
        first.wait()
        hold.unlink()
        self.start_worker("conversation_app")
        async with asyncio.timeout(60):
            result = await run
        self.assertTrue(result.text.startswith("fact 2 | The older conversation is now replaced"), result.text)
        self.assertTrue(result.text.endswith("fact 3"))


if __name__ == "__main__":
    unittest.main()
