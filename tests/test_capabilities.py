"""Issue #2, group 5: one packaged Skills capability against the hand-mounted pair and the native middleware."""

import unittest
from copy import deepcopy
from dataclasses import dataclass

import composition_app as parts
import runtime_app as app
from portable_hooks import needs
from test_skills import LIBRARY, MARKER, NAMED, ORDER, UNNAMED, model, run_native, system_text

from agent_hook_framework import agent
from agent_hook_framework.capabilities import PERMISSIONS, Capability, capability, combine
from agent_hook_framework.conversation import compaction, todos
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
        with self.assertRaisesRegex(agent.ProfileError, "skills and skills both provide the tool 'read_skill'"):
            agent.profile(**combine(skills(LIBRARY), skills(other)))

    def test_mistakes_are_reported_before_a_run(self):
        with self.assertRaisesRegex(ValueError, "Unknown skills: typo"):
            skills(LIBRARY, only=["typo"])
        with self.assertRaisesRegex(TypeError, "list of skill names"):
            skills(LIBRARY, only="order_summary")
        with self.assertRaisesRegex(TypeError, r"capabilities\[1\]"):
            combine({}, {"model": "x"})


class Composition(unittest.TestCase):
    """Issue #44: a mistake is reported when the agent is defined, with the names of the capabilities."""

    def test_a_capability_mounts_like_the_plain_dictionary_it_replaces(self):
        named = parts.payment()
        self.assertEqual(named, {"hooks": named["hooks"], "tools": named["tools"]})
        self.assertEqual(agent.profile(**named).spec, agent.profile(**dict(named)).spec)
        self.assertEqual(agent.profile(**combine(named)).spec, agent.profile(**named).spec)
        self.assertEqual(capability("empty"), {})
        tools_only = capability("tools", tools=[app.lookup])  # Its own hooks can be given next to it, as before.
        self.assertEqual(len(agent.profile(hooks=[parts.Record()], **tools_only).spec["hooks"]), 1)
        self.assertEqual(deepcopy(named).name, "payment")

    def test_an_order_that_skips_a_check_is_refused_with_both_names(self):
        for build in (
            lambda: combine(parts.cache(), parts.payment()),
            lambda: combine(combine(parts.cache(), todos()), parts.payment()),
        ):
            with self.assertRaisesRegex(agent.ProfileError, r"payment must come before cache: RoundAmount \(rewrite\)"):
                build()
        with self.assertRaisesRegex(agent.ProfileError, r"hooks\[0\] must come before payment"):
            combine(parts.payment(), hooks=[parts.RoundAmount()])
        with self.assertRaisesRegex(agent.ProfileError, r"hooks\[1\] must come before hooks\[0\]: Limit \(check\)"):
            agent.profile(hooks=[parts.Cache(), parts.Limit()])
        agent.profile(**combine(parts.payment(), parts.cache()))

    def test_order_matters_only_between_hooks_of_the_same_tool(self):
        agent.profile(**combine(parts.cache(["transfer"]), parts.payment()))
        agent.profile(**combine(parts.transfers(), parts.payment()))  # A check, then a rewrite for another tool.
        with self.assertRaisesRegex(agent.ProfileError, "transfers must come before cache"):
            combine(parts.cache(["transfer"]), parts.payment(), parts.transfers())
        for none in ([], set()):  # Handles no tool, wherever the other hook applies.
            combine(parts.cache(none), parts.payment(), hooks=[parts.CheckAll()])
        for wrong in ("transfer", 5, [" "], {"pay": False}, (name for name in ["pay"])):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(agent.ProfileError, "applies_to must be a list"):
                combine(parts.cache(wrong))

    def test_hooks_without_a_stage_keep_their_place(self):
        mixed = combine({"hooks": [parts.Record()]}, parts.payment(), hooks=[parts.Record()])
        self.assertEqual([type(hook) for hook in mixed["hooks"]], [parts.Record, parts.RoundAmount, parts.Limit, parts.Record])

    def test_collisions_name_the_capabilities(self):
        reader = capability("guides", tools=["read_skill"])
        with self.assertRaisesRegex(agent.ProfileError, "guides and skills both provide the tool 'read_skill'"):
            combine(reader, skills(LIBRARY))
        with self.assertRaisesRegex(agent.ProfileError, r"skills and tools\[0\] both provide"):
            combine(skills(LIBRARY), tools=["read_skill"])
        with self.assertRaisesRegex(agent.ProfileError, "cache is mounted twice"):
            combine(parts.cache(), combine(parts.cache()))
        twice = parts.cache()
        with self.assertRaisesRegex(agent.ProfileError, "cache is mounted twice"):
            combine(twice, twice)
        combine(parts.cache(["pay"]), parts.cache(["transfer"]))  # Other settings make another capability.
        combine(*(capability("limits", hooks=[parts.Record(), parts.Limit("pay", limit)]) for limit in (50, 100)))

    def test_a_missing_permission_names_the_capability(self):
        offered = needs.ALL - {needs.REFUSE_CALL, needs.MODIFY_CALL}
        with self.assertRaisesRegex(
            agent.ProfileError, "payment cannot be enabled; .* before_tool.arguments:modify, before_tool.call:refuse$",
        ):
            combine(todos(), combine(parts.payment()), offered=offered)
        combine(todos(), parts.payment(), offered=needs.ALL)
        self.assertEqual(PERMISSIONS, needs.ALL)
        with self.assertRaisesRegex(agent.ProfileError, "x: needs: unknown permissions before_tool.call:refuze"):
            capability("x", needs=["before_tool.call:refuze"])
        with self.assertRaisesRegex(agent.ProfileError, "offered: unknown permissions"):
            combine(offered=[*needs.ALL, "before_tool.call:refuze"])
        with self.assertRaisesRegex(agent.ProfileError, "offered must be a list"):
            combine(parts.payment(), offered=dict.fromkeys(needs.ALL, False))
        for build in (lambda: skills(LIBRARY), todos, compaction):
            item = build()
            self.assertLessEqual(item.needs, needs.ALL)
            for need in item.needs:
                with self.subTest(name=item.name, need=need), self.assertRaisesRegex(agent.ProfileError, need):
                    combine(item, offered=needs.ALL - {need})

    def test_changing_the_lists_later_loses_nothing(self):
        item = combine(parts.payment())
        item["hooks"].append(parts.Record())
        self.assertIsInstance(combine(item)["hooks"][-1], parts.Record)
        with self.assertRaisesRegex(agent.ProfileError, r"payment must come before capabilities\[0\]"):
            plain = Capability(hooks=[parts.Cache()])
            combine(plain, parts.payment())

    def test_mistakes_in_a_definition_are_reported(self):
        for message, build in (
            ("needs a name", lambda: capability(" ")),
            ("hooks must be a list", lambda: capability("x", hooks=parts.Cache())),
            ("tools must be a list", lambda: capability("x", tools="lookup")),
            ("needs must be a list", lambda: capability("x", needs="before_tool.call:refuse")),
            ("offered must be a list", lambda: combine(offered="before_tool.call:refuse")),
            ("stage must be one of rewrite, check, answer", lambda: agent.hook("x", stage="chekc")),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(agent.ProfileError, message):
                build()

        @dataclass(frozen=True)
        class Late:
            async def after_tool(self, context): ...

        with self.assertRaisesRegex(agent.ProfileError, "no before_tool"):
            agent.hook("compose.late", stage="check")(Late)


if __name__ == "__main__":
    unittest.main()
