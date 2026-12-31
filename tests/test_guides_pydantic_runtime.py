"""Issue #6, Pydantic AI: the native agent against three ways to package it.

Packaged runs use agent.profile() on real Temporal and PostgreSQL. All models are scripts.
"""

import asyncio
import unittest
from unittest.mock import patch

try:
    import pydantic_ai  # noqa: F401
except ImportError:
    raise unittest.SkipTest("Install pydantic-ai-slim==2.85.0 for these tests; see docs/framework-portability.md")

import guides_app as app
from guides_case import GuidesCase, take_events
from pydantic_ai import ToolRetriesExceeded
from pydantic_ai.messages import ModelResponse, RetryPromptPart, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from agent_hook_framework import agent
from portable_guides import data, from_core, from_pydantic
from portable_guides.native_pydantic import Deps, guide_agent

PACKAGED = {"core": from_core.guides, "toolset": from_pydantic.guides}
REFUND, SALARY = {"name": "refund"}, {"name": "salary"}


class Native:
    """The author's agent with a script model that records what it is given."""

    def __init__(self, calls, repeat_last_result=False):
        self.requests, self._repeat = [], repeat_last_result
        self.model = FunctionModel(self._reply)
        self._calls = calls

    def _reply(self, messages, info):
        self.requests.append((info, messages))
        done = len(self.requests) - 1
        if done < len(self._calls):
            return ModelResponse(parts=[ToolCallPart("read_guide", self._calls[done], f"call-{done}")])
        return ModelResponse(parts=[TextPart(self.results()[-1][1] if self._repeat else "done")])

    async def run(self, policy):
        await guide_agent.run("start", deps=Deps(policy), model=self.model)
        return self.results()

    def results(self):
        seen = []
        for message in self.requests[-1][1]:
            for part in message.parts:
                if isinstance(part, RetryPromptPart):
                    seen.append((True, str(part.content)))
                elif isinstance(part, ToolReturnPart):
                    seen.append((getattr(part, "outcome", "success") != "success", str(part.content)))
        return seen


def rule_events(events):
    return [event for event in events if event[0] in ("enter", "read")]


class PydanticGuides(GuidesCase):
    async def test_results_and_reads_match_the_native_agent(self):
        cases = {
            "allowed": [REFUND, {"name": "refund", "section": 2}],
            "text for a number": [{"name": "refund", "section": "2"}],
            "refused": [SALARY],
            "needs approval": [{"name": "audit"}],
            "unknown, then right": [{"name": "nothing"}, REFUND],
            "business rule, then right": [{"name": "refund", "section": 5}, {"name": "refund", "section": 2}],
        }
        for case, calls in cases.items():
            policy = "auditors" if case == "needs approval" else "team_a"
            expected, events = await Native(calls).run(policy), rule_events(take_events())
            for kind, guides in PACKAGED.items():
                with self.subTest(case=case, kind=kind):
                    self.assertEqual(await self.packaged(guides(policy), calls), expected)
                    self.assertEqual(rule_events(take_events()), events)
            if case == "refused":
                self.assertEqual(events, [("enter", "team_a", "salary")])  # The guide itself was never read.

    async def test_invalid_arguments_never_reach_the_tool(self):
        for bad in ({"name": "refund", "section": 99}, {"name": "x"}, {}, {"name": "refund", "section": "two"}):
            native = await Native([bad, REFUND]).run("team_a")
            events = rule_events(take_events())
            self.assertEqual([failed for failed, _ in native], [True, False])
            for kind, guides in PACKAGED.items():
                with self.subTest(bad=bad, kind=kind):
                    seen = await self.packaged(guides("team_a"), [bad, REFUND])
                    self.assertEqual([failed for failed, _ in seen], [True, False])
                    self.assertEqual(rule_events(take_events()), events)

    async def test_unknown_arguments_are_refused_everywhere(self):
        call = [{"name": "refund", "extra": 1}]
        for kind, guides in PACKAGED.items():
            with self.subTest(kind=kind):
                ((failed, text),) = await self.packaged(guides("team_a"), call)
                self.assertTrue(failed)
                self.assertIn("does not accept extra", text)
        ((failed, _),) = await Native(call).run("team_a")
        self.assertTrue(failed)
        self.assertEqual(rule_events(take_events()), [])

    async def test_the_model_sees_the_same_parameters_and_instructions(self):
        native = Native([])
        await native.run("team_a")
        (tool,), instructions = native.requests[0][0].function_tools, native.requests[0][0].instructions
        expected = dict(tool.parameters_json_schema)
        self.assertIs(expected.pop("additionalProperties"), False)  # The only part of the schema that is not kept.
        for kind, guides in PACKAGED.items():
            with self.subTest(kind=kind):
                app.REQUESTS.clear()
                await self.packaged(guides("team_a"), [])
                (system, (schema,)), = app.REQUESTS
                self.assertEqual(schema["function"]["parameters"], expected)
                self.assertEqual(schema["function"]["description"], tool.description)
                self.assertEqual(system, instructions)

    async def test_two_profiles_keep_their_own_policy(self):
        calls = [REFUND, SALARY] * 2
        answers = {
            "team_a": [(False, data.GUIDES["refund"][0]), (True, "This agent may not read salary.")] * 2,
            "team_b": [(True, "This agent may not read refund."), (False, data.GUIDES["salary"][0])] * 2,
        }
        native = await asyncio.gather(*(Native(calls).run(policy) for policy in answers))
        self.assertEqual(native, list(answers.values()))
        for kind, guides in PACKAGED.items():
            with self.subTest(kind=kind):
                seen = await asyncio.gather(*(self.packaged(guides(policy), calls) for policy in answers))
                self.assertEqual(seen, list(answers.values()))

    async def test_only_the_native_agent_stops_after_its_retries(self):
        calls = [{"name": f"nothing{number}"} for number in range(5)]
        native = Native(calls)
        with self.assertRaises(ToolRetriesExceeded):
            await native.run("team_a")
        self.assertEqual((len(native.requests), len(rule_events(take_events()))), (2, 2))
        for kind, guides in PACKAGED.items():
            with self.subTest(kind=kind):
                with self.assertRaises(agent.TurnLimitExceeded):
                    await self.packaged(guides("team_a"), calls, max_turns=4)
                self.assertEqual(len(rule_events(take_events())), 3)

    async def test_the_resource_opens_per_run_natively_and_per_call_when_packaged(self):
        calls = [REFUND] * 3
        await Native(calls).run("team_a")
        self.assertEqual([event[0] for event in take_events()], ["open", *["enter", "read"] * 3, "close"])
        await self.packaged(from_pydantic.guides("team_a"), calls)
        self.assertEqual([event[0] for event in take_events()], ["open", "enter", "read", "close"] * 3)

    async def test_the_resource_closes_after_an_unexpected_error(self):
        with patch.dict(data.GUIDES, refund={"no": "first section"}):  # Reading it raises KeyError.
            with self.assertRaises(KeyError):
                await Native([REFUND]).run("team_a")
            self.assertEqual([event[0] for event in take_events()], ["open", "enter", "read", "close"])
            # The tool is marked as safe to repeat, so Temporal tries three times before the run ends.
            with self.assertRaises(agent.ToolFailed):
                await self.packaged(from_pydantic.guides("team_a"), [REFUND])
            self.assertEqual([event[0] for event in take_events()], ["open", "enter", "read", "close"] * 3)

    async def test_the_whole_agent_keeps_its_behavior_at_the_price_of_inner_model_calls(self):
        text, nothing = data.GUIDES["refund"][0], {"name": "nothing"}
        # policy, calls, (failed, text) for the outer model, inner model calls, tool entries, guides read
        cases = {
            "allowed": ("team_a", [REFUND], (False, text), 2, 1, 1),
            "corrected": ("team_a", [nothing, REFUND], (False, text), 3, 2, 1),
            # The inner agent ends normally, so its refusal reaches the outer model as an ordinary answer.
            "refused": ("team_a", [SALARY], (False, "This agent may not read salary."), 2, 1, 0),
            "needs approval": ("auditors", [{"name": "audit"}], (False, "audit needs approval by a person. It was not read."), 2, 1, 0),
            "gave up": ("team_a", [nothing] * 3, None, 2, 2, 0),
        }
        for case, (policy, calls, expected, requests, entries, reads) in cases.items():
            with self.subTest(case=case):
                inner = Native(calls, repeat_last_result=True)
                app.REQUESTS.clear()
                with patch.dict(from_pydantic.AGENT_MODELS, inner=inner.model):
                    (seen,) = await self.packaged(from_pydantic.guide_specialist(policy, "inner"), [{"question": "?"}])
                if expected is None:
                    self.assertTrue(seen[0])
                    self.assertIn("exceeded max retries", seen[1])
                else:
                    self.assertEqual(seen, expected)
                self.assertEqual((len(app.REQUESTS), len(inner.requests)), (2, requests))
                self.assertIn(f"Guides you may read: {', '.join(data.POLICIES[policy])}.", inner.requests[0][0].instructions)
                events = [event[0] for event in take_events()]
                self.assertEqual([events.count(name) for name in ("open", "enter", "read", "close")], [1, entries, reads, 1])


if __name__ == "__main__":
    unittest.main()
