"""The guard around a tool, without any platform."""

import asyncio
import sys
import traceback
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "packages" / "portable_hooks" / "src"))
from portable_hooks import guards

RULES = [{"tool": "pay", "argument": "amount", "max": 100}]


class Refused(Exception):
    pass


class NotRun(Exception):
    pass


class Paused(Exception):
    pass


def wrap(function, name="pay", *, rules=(), kinds=("email",), patterns=None, **options):
    return guards.wrap(
        function, name, rules=rules, kinds=kinds, patterns=patterns, refusal=Refused, keep=(Refused, NotRun),
        control=lambda error: isinstance(error, Paused), **options,
    )


class Rules(unittest.TestCase):
    def test_the_tool_never_runs_with_values_that_break_a_rule(self):
        ran = []

        def pay(amount=500, note=""):
            ran.append(amount)
            return "paid"

        async def pay_async(amount=500, note=""):
            return pay(amount)

        for function in (pay, pay_async):
            tool = wrap(function, rules=RULES)
            run = (lambda *a, **k: asyncio.run(tool(*a, **k))) if function is pay_async else tool
            for args, kwargs in (((101,), {}), ((), {"amount": 101}), ((), {}), (("50",), {}), ((None,), {})):
                with self.subTest(args=args, kwargs=kwargs), self.assertRaisesRegex(Refused, "amount must be"):
                    run(*args, **kwargs)
            self.assertEqual(ran, [])
            self.assertEqual(run(100), "paid")
            ran.clear()

    def test_values_in_open_arguments_are_checked(self):
        tool = wrap(lambda **values: "paid", rules=RULES)
        self.assertEqual(tool(amount=1), "paid")
        for values in ({"amount": 101}, {}):
            with self.assertRaises(Refused):
                tool(**values)

    def test_a_method_and_a_blocked_tool(self):
        class Tool:
            @lambda function: wrap(function, rules=RULES)
            def __call__(self, amount):
                return amount

        self.assertEqual(Tool()(5), 5)
        with self.assertRaises(Refused):
            Tool()(500)
        with self.assertRaisesRegex(Refused, "not allowed"):
            wrap(lambda: "ran", rules=[{"tool": "pay"}])()

    def test_later_changes_to_the_settings_have_no_effect(self):
        rules, kinds = list(RULES), ["email"]
        tool = wrap(lambda amount: "bob@example.com", rules=rules, kinds=kinds)
        rules.clear(), kinds.clear()
        self.assertEqual(tool(1), "[REDACTED_EMAIL]")
        with self.assertRaises(Refused):
            tool(500)


class Results(unittest.TestCase):
    def test_results_and_reasons(self):
        self.assertEqual(wrap(lambda: {"to": ["bob@example.com"]})(), {"to": ["[REDACTED_EMAIL]"]})
        self.assertEqual(wrap(lambda amount: "bob@example.com", rules=RULES, kinds=())(1), "bob@example.com")
        with self.assertRaisesRegex(Refused, r"^ask \[REDACTED_EMAIL\]$"):
            wrap(lambda: "", rules=[{"tool": "pay", "reason": "ask bob@example.com"}])()

    def test_errors_do_not_carry_personal_data_in_any_form(self):
        for raised, expected in ((Refused, Refused), (NotRun, NotRun), (KeyError, guards.ToolCrashed)):
            def sync():
                try:
                    raise ValueError("amy@example.com")
                except ValueError as exc:
                    raise raised("bob@example.com") from exc

            async def later():
                sync()

            for run in (wrap(sync), lambda tool=wrap(later): asyncio.run(tool())):
                with self.subTest(raised=raised), self.assertRaises(expected) as caught:
                    run()
                self.assertIn("[REDACTED_EMAIL]", str(caught.exception))
                self.assertNotIn("@example.com", "".join(traceback.format_exception(caught.exception)))

    def test_other_errors_stay_the_same_object(self):
        for error in (KeyError("missing"), Paused("bob@example.com")):
            def fail():
                raise error

            with self.assertRaises(type(error)) as caught:
                wrap(fail)()
            self.assertIs(caught.exception, error)


class Settings(unittest.TestCase):
    def test_settings_that_would_protect_nothing_are_rejected(self):
        def pay(amount): ...
        def numbers(): yield 1

        registered = lambda amount: None  # noqa: E731
        registered.__agent_tool__ = "pay"
        for error, message, build in (
            (ValueError, "No rule is for", lambda: wrap(pay, "pya", rules=RULES)),
            (ValueError, "no argument total", lambda: wrap(pay, rules=[{"tool": "pay", "argument": "total", "max": 1}])),
            (ValueError, "nothing is protected", lambda: wrap(pay, kinds=())),
            (ValueError, "list of names", lambda: wrap(pay, kinds="email")),
            (ValueError, "Unknown kinds", lambda: wrap(pay, kinds=["mail"])),
            (TypeError, "below the decorator", lambda: wrap(registered)),
            (TypeError, "__call__", lambda: wrap(type("Tool", (), {}))),
            (TypeError, "yields", lambda: wrap(numbers)),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                build()


if __name__ == "__main__":
    unittest.main()
