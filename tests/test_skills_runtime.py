"""The skills hook and tool through agent.profile().run(), on real Temporal and PostgreSQL services."""

import asyncio
import os
import unittest
from unittest.mock import patch
from uuid import uuid4

if not {"TEMPORAL_ADDRESS", "AGENT_HOOK_STORE"} <= set(os.environ):
    raise unittest.SkipTest("Set TEMPORAL_ADDRESS and AGENT_HOOK_STORE for runtime tests; see dev.env")

import skills_app as app

from agent_hook_framework import agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.examples.on_demand_skills.capabilities import MODEL, SKILLS
from agent_hook_framework.skills import FilterResultHook, Skill, Skills, skills
from agent_hook_framework.worker import serve

ORDER, REFUND = "FMT-7Q2X", "RFD-3K8M"
TASK = "請整理訂單 A123。"


class SkillsRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.enterContext(patch.dict(os.environ, {"AGENT_HOOK_QUEUE": f"test-{uuid4().hex}"}))
        app.RECEIVED.clear()
        self.stop, ready = asyncio.Event(), asyncio.Event()
        self.worker = asyncio.create_task(serve(["skills_app"], self.stop, ready))
        started = asyncio.create_task(ready.wait())
        await asyncio.wait({self.worker, started}, return_when=asyncio.FIRST_COMPLETED)
        if self.worker.done():
            self.worker.result()

    async def asyncTearDown(self):
        self.stop.set()
        await self.worker

    async def run_with(self, task, *names, catalog=True, reader=True, extra=()):
        skills, key = SKILLS.select(*names), uuid4().hex
        hooks = [skills.catalog_hook()] if catalog else []
        result = await agent.profile(
            model=MODEL, system_prompt="Base.", hooks=[*hooks, app.RecordRequests(key), *extra],
            tools=[skills.read_tool()] if reader else [],
        ).run(task)
        return result, app.RECEIVED[key]

    async def test_four_groups_change_only_hooks_and_tools(self):
        for catalog, reader, task, turns, found in (
            (False, False, TASK, 1, False), (True, False, TASK, 1, False),
            (False, True, TASK, 1, False), (False, True, "請用 order_summary 回答。", 2, True),
            (True, True, TASK, 2, True),
        ):
            with self.subTest(catalog=catalog, reader=reader, task=task):
                result, received = await self.run_with(task, "order_summary", catalog=catalog, reader=reader)
                self.assertEqual((result.turns, ORDER in result.text), (turns, found))
                systems = [str(item.system_message) for item in received]
                self.assertEqual([text.count("整理訂單狀態時使用") for text in systems], [int(catalog)] * turns)
                self.assertNotIn(ORDER, str(received[0]))
                if found:
                    self.assertEqual(received[1].messages[-1]["data"]["tool_call_id"], "read-1")

    async def test_concurrent_profiles_and_forbidden_skills_stay_separate(self):
        (order, seen), (refund, _), (denied, _) = await asyncio.gather(
            self.run_with(TASK, "order_summary"), self.run_with("我要申請退款。", "refund_policy"),
            self.run_with("請用 refund_policy 回答。", "order_summary"),
        )
        self.assertIn(ORDER, order.text)
        self.assertNotIn("退款", str(seen))
        self.assertIn(REFUND, refund.text)
        self.assertEqual(denied.messages[2]["data"]["status"], "error")
        self.assertNotIn(REFUND, str(denied.messages))

    async def test_two_agents_reuse_the_package_with_same_named_skills(self):
        other = Skills([Skill("order_summary", "整理訂單時使用", "開頭加上 REV-5T1N。")])
        support, reviewer = (
            agent.profile(model=MODEL, **combine(skills(source, only=["order_summary"]), hooks=[app.RecordRequests(key)]))
            for source, key in ((SKILLS, "support"), (other, "reviewer"))
        )
        first, second = await asyncio.gather(support.run(TASK), reviewer.run(TASK))
        self.assertIn(ORDER, first.text)
        self.assertIn("REV-5T1N", second.text)
        self.assertNotIn("REV-5T1N", str(first.messages) + str(app.RECEIVED["support"]))
        self.assertNotIn(ORDER, str(second.messages) + str(app.RECEIVED["reviewer"]))
        removed = await agent.profile(model=MODEL, hooks=[app.RecordRequests("removed")]).run(TASK)
        (request,) = app.RECEIVED["removed"]
        self.assertEqual((request.system_message, request.tools, removed.turns), (None, (), 1))

    async def test_filter_applies_to_the_model_and_the_stored_conversation(self):
        result, received = await self.run_with(TASK, "order_summary", extra=[FilterResultHook([r"FMT-\w+"])])
        self.assertIn("[removed]", result.text)
        self.assertNotIn(ORDER, str(result.messages) + str(received))


if __name__ == "__main__":
    unittest.main()
