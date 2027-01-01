"""Issue #44: five capabilities on one agent, on real Temporal and PostgreSQL."""

import os
import unittest

if not {"TEMPORAL_ADDRESS", "AGENT_HOOK_STORE"} <= set(os.environ):
    raise unittest.SkipTest("Set TEMPORAL_ADDRESS and AGENT_HOOK_STORE for runtime tests; see dev.env")

import composition_app as parts
import portable_hooks_app as tools
import runtime_app as app
from langchain_core.messages import AIMessage
from portable_hooks.adapters.agent_profile import RedactHook
from test_portability_runtime import PortabilityRuntimeCase, calls

from agent_hook_framework import agent
from agent_hook_framework.capabilities import capability, combine
from agent_hook_framework.conversation import todos
from agent_hook_framework.skills import Skill, Skills, skills

GUIDE = Skills([Skill("refunds", "When asked about refunds", "FULL-TEXT")])


class CompositionRuntime(PortabilityRuntimeCase):
    apps = ["composition_app"]

    async def test_five_capabilities_keep_their_behaviour_together(self):
        for state in (tools.PAID, parts.CACHE, parts.SEEN):
            state.clear()
        steps = [
            app.call("pay", "over", amount=500, email="x"),
            app.call("pay", "first", amount=52, email="bob@example.com"),
            app.call("pay", "again", amount=49, email="bob@example.com"),  # Rounded to the same amount.
            app.call("write_todos", "list", todos=[{"content": "STEP-ONE", "status": "pending"}]),
            app.call("read_skill", "read", name="refunds"),
        ]
        key = self.script(lambda results: calls(steps[len(results)]) if len(results) < len(steps) else AIMessage("done"))
        mounted = combine(
            parts.payment(), parts.cache(["pay"]), skills(GUIDE), todos(), capability("redaction", hooks=[RedactHook()]),
            hooks=[parts.Record()],
        )
        result = await agent.profile(**mounted).run(key)
        replies = {m["data"]["tool_call_id"]: m["data"] for m in result.messages if m["type"] == "tool"}

        self.assertEqual(tools.PAID, [50])  # Refused once, run once, and answered from the cache once.
        self.assertEqual((replies["over"]["content"], replies["over"]["status"]), ("At most 100", "error"))
        self.assertEqual(replies["first"]["content"], "Paid 50, receipt sent to [REDACTED_EMAIL]")
        self.assertEqual(replies["again"]["content"], replies["first"]["content"])
        self.assertEqual(replies["read"]["content"], "FULL-TEXT")
        requests = [str(messages) for messages, _ in app.REQUESTS[key]]
        self.assertTrue(all(text.count("When asked about refunds") == 1 for text in requests))
        self.assertNotIn("FULL-TEXT", requests[-2])
        self.assertIn("Your current to-do list:", requests[-1])
        self.assertNotIn("bob@example.com", "".join(requests))
        # As the hooks left them, not what the model asked for.
        self.assertEqual([(args["amount"], ran) for name, args, ran in parts.SEEN if name == "pay"],
                         [(500, False), (50, True), (50, False)])

    async def test_after_tool_reads_arguments_before_types_and_defaults_apply(self):
        for name, sent, hooks, seen, received in (
            ("converted", {"x": "1", "y": 2}, [], {"x": "1", "y": 2}, (1, 2)),
            ("defaults", {}, [], {}, (1, 7)),
            ("supplied by a hook", {}, [parts.Fill("3")], {"x": "3"}, (3, 7)),
        ):
            with self.subTest(name=name):
                parts.SEEN.clear()
                parts.RECEIVED.clear()
                key = self.script(lambda results: AIMessage("done") if results else calls(app.call("add_up", **sent)))
                await agent.profile(tools=[parts.add_up], hooks=[*hooks, parts.Record()]).run(key)
                self.assertEqual(parts.SEEN, [("add_up", seen, True)])
                self.assertEqual(parts.RECEIVED, [received])


if __name__ == "__main__":
    unittest.main()
