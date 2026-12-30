"""Issue #2, group 5: one packaged Skills capability against the hand-mounted pair and the native middleware."""

import unittest

import runtime_app as app
from test_skills import LIBRARY, MARKER, NAMED, ORDER, UNNAMED, model, run_native, system_text

from agent_hook_framework import agent
from agent_hook_framework.capabilities import combine
from agent_hook_framework.skills import Skill, Skills, skills
from profile_double import ProfileDouble


class PackagedSkills(unittest.IsolatedAsyncioTestCase):
    async def test_group_five_equals_the_hand_mounted_pair_and_matches_native(self):
        chosen = LIBRARY.select("order_summary")
        for task in (UNNAMED, NAMED, "Say hi.", "Use payroll now."):
            with self.subTest(task=task):
                manual = await ProfileDouble(model, hooks=[chosen.catalog_hook()], tools=[chosen.read_tool()]).run(task)
                packaged = await ProfileDouble(model, **skills(LIBRARY, only=["order_summary"])).run(task)
                self.assertEqual(packaged, manual)
        packaged = await ProfileDouble(model, **skills(LIBRARY, only=["order_summary"])).run(UNNAMED)
        requests, messages = await run_native(UNNAMED)
        self.assertEqual((packaged.answer, len(packaged.requests)), (messages[-1].text, len(requests)))
        self.assertEqual(packaged.answer, MARKER)

    async def test_an_independent_observer_sees_one_catalog_and_survives_removal(self):
        for order in ("before", "after"):
            for mounted in (True, False):
                with self.subTest(order=order, mounted=mounted):
                    seen = []

                    class Observer:
                        async def before_model(self, context):
                            seen.append(system_text(context).count(ORDER.description))

                    own = {"hooks": [Observer()]}
                    part = skills(LIBRARY, only=["order_summary"]) if mounted else {}
                    parts = (own, part) if order == "before" else (part, own)
                    trace = await ProfileDouble(model, **combine(*parts)).run(UNNAMED)
                    self.assertEqual(seen, [int(mounted and order == "after")] * len(trace.requests))
                    self.assertEqual([system_text(r).count(ORDER.description) for r in trace.requests],
                                     [int(mounted)] * len(trace.requests))
                    self.assertEqual([bool(r.tools) for r in trace.requests], [mounted] * len(trace.requests))

    def test_profile_accepts_the_package_and_rejects_a_second_reader(self):
        spec = agent.profile(**combine(skills(LIBRARY), hooks=[app.Trace()], tools=[app.lookup])).spec
        self.assertEqual([item["name"] for item in spec["hooks"]], ["skills.catalog", "test.trace"])
        self.assertEqual([item["name"] for item in spec["tools"]], ["read_skill", "lookup"])
        other = Skills([Skill("order_summary", "Other", "Other text")])
        with self.assertRaisesRegex(agent.ProfileError, "repeats 'read_skill'"):
            agent.profile(**combine(skills(LIBRARY), skills(other)))

    def test_mistakes_are_reported_before_a_run(self):
        with self.assertRaisesRegex(ValueError, "Unknown skills: typo"):
            skills(LIBRARY, only=["typo"])
        with self.assertRaisesRegex(TypeError, "list of skill names"):
            skills(LIBRARY, only="order_summary")
        with self.assertRaisesRegex(TypeError, r"capabilities\[1\]"):
            combine({}, {"model": "x"})


if __name__ == "__main__":
    unittest.main()
