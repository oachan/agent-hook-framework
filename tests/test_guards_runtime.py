"""Tools that protect themselves, on ``agent.profile()`` (real Temporal and PostgreSQL) and on ``create_agent``."""

import asyncio
import datetime
import decimal
import os
import traceback
import unittest
from functools import partial
from uuid import uuid4

if not {"TEMPORAL_ADDRESS", "AGENT_HOOK_STORE"} <= set(os.environ):
    raise unittest.SkipTest("Set TEMPORAL_ADDRESS and AGENT_HOOK_STORE for runtime tests; see dev.env")

import asyncpg
import guards_app as app
import portable_hooks_app
import pydantic
import runtime_app
from langchain.agents import create_agent
from langchain.agents.middleware import ToolRetryMiddleware
from langchain_core.exceptions import ModelInvalidRequestError
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool, ToolException
from langgraph.errors import ParentCommand
from langgraph.types import Command, interrupt
from portable_hooks.adapters import agent_profile as ours
from portable_hooks.adapters import langchain as native
from test_portability_runtime import PortabilityRuntimeCase

from agent_hook_framework import agent

SECRETS = ("bob@example.com", "4111111111111111")


class Guards(PortabilityRuntimeCase):
    apps = ["guards_app"]

    async def asyncSetUp(self):
        await super().asyncSetUp()
        app.RAN.clear()

    def new_script(self, name, arguments):
        """Request one tool, then answer with its result."""
        key = uuid4().hex
        runtime_app.SCRIPTS[key] = lambda results: (
            AIMessage(results[-1].text) if results else AIMessage("", tool_calls=[runtime_app.call(name, **arguments)])
        )
        self.addCleanup(runtime_app.SCRIPTS.pop, key)
        return key

    def take(self, key):
        """Return the tool message that the model saw, and what ran."""
        ran, requests = list(app.RAN), runtime_app.REQUESTS.pop(key)
        app.RAN.clear()
        self.assertFalse([secret for secret in SECRETS if secret in str(requests)])
        data = requests[-1][0][-1]["data"]
        return data["content"], data["status"], ran

    async def on_profile(self, name, arguments, tool, hooks=()):
        key = self.new_script(name, arguments)
        result = await agent.profile(tools=[tool], hooks=list(hooks)).run(key)
        self.assertFalse([secret for secret in SECRETS if secret in str(result.messages)])
        return self.take(key)

    async def on_langchain(self, name, arguments, tool):
        seen = []
        for run in ("ainvoke", "invoke"):
            key = self.new_script(name, arguments)
            assistant = create_agent(runtime_app.ScriptModel(), tools=[tool])
            call = assistant.ainvoke if run == "ainvoke" else partial(asyncio.to_thread, assistant.invoke)
            state = await call({"messages": [HumanMessage(key)]})
            self.assertFalse([secret for secret in SECRETS if secret in str(state)])
            seen.append(self.take(key))
        self.assertEqual(*seen)
        return seen[0]

    async def test_both_platforms_refuse_and_redact_the_same_without_hooks(self):
        cases = (
            ("guarded_pay", app.guarded_pay, app.pay, [
                ({"amount": 50}, "success", [50]), ({"amount": 500}, "error", []), ({}, "error", []), ({"amount": "50"}, "error", []),
            ]),
            # The cache is inside the tool, so a call that is not allowed cannot read it.
            ("guarded_report", app.guarded_report, app.report, [({"amount": 50}, "success", ["cache"]), ({"amount": 500}, "error", [])]),
        )
        for name, tool, function, calls in cases:
            plain = native.guarded_tool(function, name, rules=app.RULES)
            for arguments, status, ran in calls:
                with self.subTest(name=name, arguments=arguments):
                    on_profile = await self.on_profile(name, arguments, tool)
                    self.assertEqual(on_profile, await self.on_langchain(name, arguments, plain))
                    self.assertEqual(on_profile[1:], (status, ran))
                    self.assertNotIn("cached report", on_profile[0])

    async def test_fields_named_like_those_of_a_provider_are_redacted_too(self):
        plain = native.guarded_tool(app.lookup, "guarded_lookup")
        for form in app.LOOKUPS:
            with self.subTest(form=form):
                arguments = {"form": form}
                alone = await self.on_profile("guarded_lookup", arguments, app.guarded_lookup)
                self.assertEqual(alone, await self.on_profile("guarded_lookup", arguments, app.guarded_lookup, [ours.RedactHook()]))
                for content, status, _ in (alone, await self.on_langchain("guarded_lookup", arguments, plain)):
                    self.assertEqual((status, "example.com" in str(content)), ("success", False))
                    self.assertIn("[REDACTED_EMAIL]", str(content))
                    self.assertIn("data", str(content))

    async def test_a_hook_that_changes_arguments_after_the_check_cannot_pass_the_tool(self):
        rules = [{**app.RULES[0]}]
        hooks = [ours.ToolRulesHook(rules), portable_hooks_app.RaiseAmount(500)]
        self.assertEqual(
            await self.on_profile("guarded_pay", {"amount": 50}, app.guarded_pay, hooks), ("單筆上限是 100。", "error", []),
        )

    async def test_hooks_with_the_same_settings_change_nothing(self):
        hooks = [ours.RedactHook(), ours.ToolRulesHook(app.RULES)]
        for arguments in ({"amount": 50}, {"amount": 500}, {"amount": 50, "fail": "known"}):
            with self.subTest(arguments=arguments):
                alone = await self.on_profile("guarded_pay", arguments, app.guarded_pay)
                self.assertEqual(alone, await self.on_profile("guarded_pay", arguments, app.guarded_pay, hooks))

    async def test_a_configured_tool_still_receives_its_context(self):
        content, status, ran = await self.on_profile("guarded_note", {"text": "a"}, app.Note("note "))
        self.assertEqual((content, status, len(ran)), ("note a for [REDACTED_EMAIL]", "success", 1))
        content, status, ran = await self.on_profile("guarded_note", {"text": "b"}, app.Note("note "))
        self.assertEqual((content, status, ran), ("text must be one of a.", "error", []))

    async def test_failures_are_recorded_without_personal_data_and_keep_their_meaning(self):
        for fail, error in (("crash", agent.RunOutcomeUnknown), ("chained", agent.RunOutcomeUnknown), ("not run", agent.ToolFailed)):
            with self.subTest(fail=fail):
                key = self.new_script("guarded_pay", {"amount": 50, "fail": fail})
                with self.assertRaises(error) as caught:
                    await agent.profile(tools=[app.guarded_pay]).run(key)
                connection = await asyncpg.connect(os.environ["AGENT_HOOK_STORE"])
                try:
                    recorded = str([dict(row) for table in await connection.fetch(
                        "SELECT table_name AS name FROM information_schema.tables WHERE table_schema = 'public'"
                    ) for row in await connection.fetch(f'SELECT * FROM "{table["name"]}" AS t WHERE t::text LIKE $1', f"%{caught.exception.run_id}%")])
                finally:
                    await connection.close()
                self.assertIn("cannot reach [REDACTED_EMAIL]", recorded)
                self.assertNotIn("bob@example.com", recorded + "".join(traceback.format_exception(caught.exception)))
                self.assertEqual(app.RAN, [50])
                app.RAN.clear()

    async def test_langchain_errors(self):
        def fail(known: bool) -> str:
            """Fail."""
            raise (ToolException if known else RuntimeError)("cannot reach bob@example.com")

        tool = native.guarded_tool(fail, "fail")
        self.assertEqual(await self.on_langchain("fail", {"known": True}, tool), ("cannot reach [REDACTED_EMAIL]", "error", []))
        with self.assertRaisesRegex(RuntimeError, r"^cannot reach \[REDACTED_EMAIL\]"):
            await create_agent(runtime_app.ScriptModel(), tools=[tool]).ainvoke(
                {"messages": [HumanMessage(self.new_script("fail", {"known": False}))]})

    async def test_langchain_results_that_are_not_plain_data(self):
        class Contact:
            def __str__(self):
                return "bob@example.com"

        message = ToolMessage("bob@example.com", tool_call_id="call-1")
        image = {"type": "image", "base64": "Ym9i", "mime_type": "image/png"}
        for value, expected in (
            (Contact(), "[REDACTED_EMAIL]"), (message, "[REDACTED_EMAIL]"),
            (Command(update={"messages": [message]}), "[REDACTED_EMAIL]"),
            # LangChain writes these lists as text, with every field.
            ([ToolMessage("ok", tool_call_id="call-1"), {"role": "user", "id": "bob@example.com", "content": "ok"}], None),
            ([ToolMessage("ok", tool_call_id="call-1"), HumanMessage("ok", id="bob@example.com")], None),
            ([{"error": ValueError("bob@example.com")}], None),
            ([ToolMessage("ok", tool_call_id="call-1"), {"error": [ValueError("bob@example.com"), b"bob@example.com"]}], None),
            ({"errors": [b"bob@example.com"]}, None),
            ([{"type": "text", "text": "bob@example.com"}, image], [{"type": "text", "text": "[REDACTED_EMAIL]"}, image]),
        ):
            def contact():
                """Find a contact."""
                return value

            with self.subTest(value=type(value).__name__):
                content, _, _ = await self.on_langchain("contact", {}, native.guarded_tool(contact, "contact", kinds=iter(["email"])))
                if expected:
                    self.assertEqual(content, expected)
                self.assertIn("[REDACTED_EMAIL]", str(content))

    async def test_langchain_content_blocks_stay_blocks(self):
        day, price, png = datetime.date(2026, 1, 1), decimal.Decimal("1.50"), b"\x89PNG\r\n\x1a\n\xff0912345678"
        block = {"type": "text", "text": "ok", "date": day, "more": [{"price": price}]}
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png}}

        class Hidden(pydantic.BaseModel):
            to: str = pydantic.Field(repr=False)

        mail, label = "bob@example.com", "[REDACTED_EMAIL]"
        for value, expected in (
            ([block, image, "a"], [block, image, "a"]),
            (({**block, "text": mail},), [{**block, "text": label}]),
            ([{"type": "json", "error": ValueError(mail), "raw": mail.encode(), "model": Hidden(to=mail)}],
             [{"type": "json", "error": label, "raw": label, "model": {"to": label}}]),
        ):
            plain = StructuredTool.from_function(lambda: value, name="blocks", description="Blocks.")

            def blocks():
                """Blocks."""
                return value

            call = {"type": "tool_call", "id": "c", "name": "blocks", "args": {}}
            with self.subTest(expected=expected):
                content = native.guarded_tool(blocks, "blocks").invoke(call).content
                self.assertEqual(content, expected)
                self.assertEqual(type(content), type(plain.invoke(call).content))

    def test_a_message_from_a_tool_does_not_count_as_the_model(self):
        mail = "bob@example.com"
        blocks = [{"type": "thinking", "thinking": mail, "signature": mail}, {"type": "text", "text": "ok", "id": mail}]
        for message in (
            AIMessage(blocks), HumanMessage(blocks, role="assistant"), ToolMessage(blocks, tool_call_id="call-1"),
            {"role": "assistant", "content": blocks},
        ):
            def hand_over():
                """Hand over."""
                return Command(update={"messages": [message]})

            with self.subTest(message=type(message).__name__):
                [changed] = native.guarded_tool(hand_over, "hand_over").invoke({}).update["messages"]
                self.assertNotIn(mail, str(changed))
                self.assertEqual(type(changed), type(message))

    async def test_langchain_shows_the_argument_of_an_error_not_its_message(self):
        class Summary(ToolException):
            def __str__(self):
                return "failed"

        split = [{"type": "text", "text": "bob@"}, {"type": "text", "text": "example.com"}]
        for error, expected in (
            (Summary("bob@example.com"), "[REDACTED_EMAIL]"),
            (ToolException(split), [{"type": "text", "text": "[REDACTED_EMAIL]"}]),
            (ToolException(ValueError("bob@example.com")), "[REDACTED_EMAIL]"),
        ):
            def fail():
                """Fail."""
                raise error

            with self.subTest(error=repr(error)):
                content, status, _ = await self.on_langchain("fail", {}, native.guarded_tool(fail, "fail"))
                self.assertEqual((content, status), (expected, "error"))

    async def test_an_error_with_personal_data_is_retried_like_any_other(self):
        def Batch(message):
            try:
                pydantic.TypeAdapter(int).validate_python("bob@example.com")
            except ValueError as error:
                return ExceptionGroup(message, [error])

        for raised, options, runs in (
            (ModelInvalidRequestError, {}, 1), (TimeoutError, {"retry_on": (TimeoutError,)}, 2), (ValueError, {"retry_on": (TimeoutError,)}, 1),
            (TimeoutError, {"retry_on": lambda error: "already processed" not in str(error)}, 1),
            (Batch, {"retry_on": lambda error: not isinstance(error, ExceptionGroup)}, 1),
            (TimeoutError, {"retry_on": lambda error: type(error) is not TimeoutError}, 1),
            (ConnectionError, {"retry_on": lambda error: error.codes != (503,)}, 1),
            (ConnectionError, {"retry_on": lambda error: getattr(error, "code", 0) == 503}, 2),
        ):
            def fail():
                """Fail."""
                app.RAN.append(1)
                error = raised(message)
                error.details = "cannot reach bob@example.com"
                error.code, error.codes = 503, (503,)
                raise error

            guarded = native.guarded_tool(fail, "fail")
            for message in ("already processed", "already processed for bob@example.com"):
                for tool in (StructuredTool.from_function(fail), guarded):
                    with self.subTest(raised=raised.__name__, message=message, guarded=tool is guarded):
                        app.RAN.clear()
                        assistant = create_agent(runtime_app.ScriptModel(), tools=[tool], middleware=[
                            ToolRetryMiddleware(max_retries=1, initial_delay=0, jitter=False, on_failure="continue", **options)])
                        try:
                            state = str(await assistant.ainvoke({"messages": [HumanMessage(self.new_script("fail", {}))]}))
                        except Exception as error:
                            state = str(error)
                        self.assertEqual(len(app.RAN), runs)
                        self.assertEqual("bob@example.com" in state, "bob" in message and tool is not guarded)

    def test_later_changes_to_the_settings_have_no_effect(self):
        for build in (
            lambda **options: native.guarded_tool(app.pay, "pay", **options).func, lambda **options: ours.guard("pay", **options)(app.pay),
        ):
            rules, patterns = [{"tool": "pay", "argument": "amount", "max": 100}], {"paid": "paid"}
            tool = build(rules=rules, patterns=patterns)
            rules[0]["tool"] = "other"
            patterns.clear()
            with self.assertRaises((ToolException, agent.ToolError)):
                tool(500)
            self.assertIn("[REDACTED_PAID]", str(tool(50)))
        self.assertEqual(app.RAN, [50, 50])

    def test_langgraph_control_passes_but_a_handover_is_redacted(self):
        def hand_over():
            """Hand over."""
            raise ParentCommand(Command(graph=Command.PARENT, update={"messages": [ToolMessage("bob@example.com", tool_call_id="c")]}))

        with self.assertRaises(ParentCommand) as caught:
            native.guarded_tool(hand_over, "hand_over").invoke({})
        self.assertEqual(caught.exception.args[0].update["messages"][0].content, "[REDACTED_EMAIL]")

        def ask():
            """Ask a person."""
            return interrupt("ok?")

        key = self.new_script("ask", {})
        state = create_agent(runtime_app.ScriptModel(), tools=[native.guarded_tool(ask, "ask")]).invoke({"messages": [HumanMessage(key)]})
        self.assertEqual(state["__interrupt__"][0].value, "ok?")


if __name__ == "__main__":
    unittest.main()
