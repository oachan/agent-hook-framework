"""The guard around a tool, without any platform."""

import asyncio
import collections
import dataclasses
import sys
import time
import traceback
import unittest
from pathlib import Path

import pydantic

sys.path.insert(0, str(Path(__file__).parents[1] / "packages" / "portable_hooks" / "src"))
from portable_hooks import failures, guards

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

    def test_an_extra_argument_cannot_stand_for_a_positional_one(self):
        ran = []
        tool = wrap(lambda amount, /, **extra: ran.append(amount), rules=RULES)
        for amount, extra in ((500, 1), (1, 500)):
            with self.assertRaises(Refused):
                tool(amount, amount=extra)
        self.assertEqual(ran, [])

    def test_later_changes_to_the_settings_have_no_effect(self):
        rules, kinds, patterns = [{**RULES[0], "one_of": [1, 2]}], ["email"], {"employee": r"EMP-\d+"}
        tool = wrap(lambda amount: "bob@example.com EMP-1", rules=rules, kinds=kinds, patterns=patterns)
        rules[0]["one_of"].append(500)
        rules[0].update(tool="other", max=900)
        rules.clear(), kinds.clear(), patterns.clear()
        self.assertEqual(tool(1), "[REDACTED_EMAIL] [REDACTED_EMPLOYEE]")
        with self.assertRaises(Refused):
            tool(500)


class Results(unittest.TestCase):
    def test_results_and_reasons(self):
        self.assertEqual(wrap(lambda: {"to": ["bob@example.com"]})(), {"to": ["[REDACTED_EMAIL]"]})
        self.assertEqual(wrap(lambda amount: "bob@example.com", rules=RULES, kinds=())(1), "bob@example.com")
        with self.assertRaisesRegex(Refused, r"^ask \[REDACTED_EMAIL\]$"):
            wrap(lambda: "", rules=[{"tool": "pay", "reason": "ask bob@example.com"}])()

    def test_errors_do_not_carry_personal_data_in_any_form(self):
        for raised in (Refused, NotRun, KeyError):
            def sync():
                try:
                    raise ValueError("amy@example.com")
                except ValueError as exc:
                    raise raised("bob@example.com") from exc

            async def later():
                sync()

            for run in (wrap(sync), lambda tool=wrap(later): asyncio.run(tool())):
                with self.subTest(raised=raised), self.assertRaises(raised) as caught:
                    run()
                self.assertIn("[REDACTED_EMAIL]", str(caught.exception))
                self.assertNotIn("@example.com", "".join(traceback.format_exception(caught.exception)))

    def test_data_behind_a_safe_message_is_hidden_too(self):
        mail = "bob@example.com"

        class Summary(Refused):
            def __init__(self, text, *, code):
                super().__init__(text)
                self.code, self.body, self.cause = code, {"to": text}, ValueError(text)

            def __str__(self):
                return "failed"

        class Contact:
            def __repr__(self):
                return mail

        class Response(Exception):
            """Takes its message from an object that it keeps."""

            def __str__(self):
                return repr(self.response)

        def response():
            error = Response()
            error.response = Contact()
            raise error

        class Slots(Exception):
            __slots__ = ("to",)

        class Broken(Refused):
            def __str__(self):
                raise RuntimeError(mail)

        def noted():
            error = ValueError("failed")
            error.add_note(mail)
            raise error

        def chained():
            try:
                raise ValueError(mail)
            except ValueError as exc:
                raise NotRun("failed") from exc

        def implicit():
            try:
                raise ValueError(mail)
            except ValueError:
                raise TimeoutError("failed")

        def grouped():
            raise ExceptionGroup("failed", [ValueError("a"), ExceptionGroup("b", [KeyError(mail)])])

        def circular():
            first, second = ValueError("failed"), ValueError(mail)
            first.__cause__, second.__cause__ = second, first
            raise first

        def slots():
            error = Slots("failed")
            error.to = mail
            raise error

        def summary():
            raise Summary(mail, code=429)

        def broken():
            raise Broken("x")

        def nested():
            error = RuntimeError({"batch": [ValueError(mail)]})
            error.details, error.__dict__[mail] = (ValueError(mail),), 42
            error.keys = {("tenant", mail): 1, KeyError(mail): 2}
            raise error

        def with_object():
            raise RuntimeError("failed", Contact())

        def missing_file():
            raise FileNotFoundError(2, "No such file", mail)

        def parsed():
            compile(f"'{mail}", "data", "eval")

        found = {}
        for fail, kind in (
            (noted, ValueError), (chained, NotRun), (implicit, TimeoutError), (grouped, ExceptionGroup), (circular, ValueError),
            (slots, Slots), (summary, Summary), (broken, Refused), (missing_file, FileNotFoundError), (parsed, SyntaxError),
            (nested, RuntimeError), (with_object, RuntimeError), (response, Response),
        ):
            with self.subTest(fail=fail.__name__), self.assertRaises(kind) as caught:
                wrap(fail)()
            error = found[fail.__name__] = caught.exception
            shown = [*traceback.format_exception(error), repr(error), str(error.args), str({**vars(error), "response": None})]
            self.assertNotIn(mail, "".join(shown))
        for name, error in found.items():
            if name not in ("response", "broken"):  # These cannot show anything else as their own class.
                self.assertNotEqual(type(error).__name__, type(error).__mro__[1].__name__)
        self.assertEqual([type(item) for item in (found["nested"].args[0]["batch"][0], found["nested"].details[0])], [ValueError] * 2)
        self.assertIsInstance(found["chained"].__cause__, ValueError)
        self.assertEqual((found["summary"].code, str(found["summary"])), (429, "failed"))
        self.assertEqual((found["missing_file"].errno, found["missing_file"].filename), (2, "[REDACTED_EMAIL]"))
        self.assertEqual(getattr(found["slots"], "to"), "[REDACTED_EMAIL]")

    def test_data_that_is_not_personal_keeps_its_type(self):
        Point = collections.namedtuple("Point", "x y")
        kept = {
            "codes": (503,), "flags": {(1, 2)}, "point": Point(1, (2,)), "counts": collections.Counter(a=1), "nothing": None,
            "deep": [{"a": ((1,), frozenset({3}))}], "response": object(),
        }

        def fail():
            error = ValueError("bob@example.com", (1, 2), ("amy@example.com", (3,)))
            vars(error).update(kept)
            raise error

        with self.assertRaises(ValueError) as caught:
            wrap(fail)()
        error = caught.exception
        self.assertIs(type(error), ValueError)
        self.assertEqual(vars(error), kept)
        self.assertEqual([type(value) for value in vars(error).values()], [type(value) for value in kept.values()])
        self.assertEqual(error.args, ("[REDACTED_EMAIL]", (1, 2), ["[REDACTED_EMAIL]", [3]]))

    def test_a_message_without_personal_data_stays(self):
        for kind in (ValueError, TimeoutError, ConnectionError, FileNotFoundError, KeyError):
            for arguments in (("already processed",), (2, "already processed"), ()):
                def fail():
                    error = kind(*arguments)
                    error.details = "bob@example.com"
                    raise error

                with self.subTest(kind=kind, arguments=arguments), self.assertRaises(kind) as caught:
                    wrap(fail)()
                self.assertEqual(str(caught.exception), str(kind(*arguments)))
                self.assertEqual(caught.exception.details, "[REDACTED_EMAIL]")

    def test_an_error_that_the_caller_is_handling_is_left_alone(self):
        def fail():
            raise TimeoutError("amy@example.com")

        try:
            raise ValueError("bob@example.com")
        except ValueError as outer:
            with self.assertRaises(TimeoutError) as caught:
                wrap(fail)()
            self.assertEqual((str(outer), str(caught.exception)), ("bob@example.com", "[REDACTED_EMAIL]"))
            self.assertIsNotNone(outer.__traceback__)

    def test_a_frozen_class(self):
        @dataclasses.dataclass(frozen=True)
        class Frozen(Exception):
            code: int
            to: str = ""

        for to, expected in (("", ""), ("bob@example.com", "[REDACTED_EMAIL]")):
            def fail():
                raise Frozen(503, to)

            with self.assertRaises(Frozen) as caught:
                wrap(fail)()
            self.assertEqual((caught.exception.code, caught.exception.to), (503, expected))

    def test_a_class_that_cannot_be_changed(self):
        def invalid(value):
            return lambda: pydantic.TypeAdapter(int).validate_python(value)

        def chained(value):
            def fail():
                try:
                    invalid(value)()
                except ValueError as exc:
                    raise TimeoutError("failed") from exc
            return fail

        with self.assertRaises(pydantic.ValidationError):
            wrap(invalid("x"))()
        with self.assertRaisesRegex(failures.ToolCrashed, r"(?s)^ValidationError: .*\[REDACTED_EMAIL\]") as caught:
            wrap(invalid("bob@example.com"))()
        self.assertIsInstance(caught.exception, ValueError)
        # Its message leaves out the middle of a long value.
        long = "a " * 50 + "bob@example.com" + " b" * 50
        with self.assertRaises(failures.ToolCrashed):
            wrap(invalid(long))()
        for value, cause in (
            ("x", pydantic.ValidationError), ("bob@example.com", failures.ToolCrashed), (long, failures.ToolCrashed),
        ):
            with self.assertRaises(TimeoutError) as caught:
                wrap(chained(value))()
            self.assertIs(type(caught.exception), TimeoutError)
            self.assertIsInstance(caught.exception.__cause__, cause)
            self.assertNotIn("bob@example.com", str(caught.exception.__cause__))

    def test_no_traceback_is_left_behind_a_redacted_error(self):
        def fail():
            to = "bob@example.com"
            try:
                int("x")
            except ValueError as exc:
                raise TimeoutError(to) from exc

        with self.assertRaises(TimeoutError) as caught:
            wrap(fail)()
        self.assertIsNone(caught.exception.__cause__.__traceback__)
        frames = [frame.f_code.co_name for frame, _ in traceback.walk_tb(caught.exception.__traceback__)]
        self.assertNotIn("fail", frames)

    def test_a_group_stays_a_group(self):
        class Batch(ExceptionGroup):
            pass

        def invalid():
            try:
                pydantic.TypeAdapter(int).validate_python("bob@example.com")
            except ValueError as exc:
                return exc

        async def together():
            async def work(error):
                raise error
            async with asyncio.TaskGroup() as group:
                group.create_task(work(invalid()))
                group.create_task(work(OSError(2, "gone")))

        def raised():
            member = ValueError("ok")
            error = Batch("import of bob@example.com", [member, Batch("b", [invalid()])])
            member.__cause__, error.code, error.__cause__ = error, 503, KeyError("bob@example.com")
            error.add_note("bob@example.com")
            raise error

        with self.assertRaises(ExceptionGroup) as caught:
            asyncio.run(wrap(together)())
        crashed, gone = caught.exception.exceptions
        self.assertEqual((type(caught.exception), str(gone)), (ExceptionGroup, str(OSError(2, "gone"))))
        self.assertIsInstance(crashed, failures.ToolCrashed)
        with self.assertRaises(Batch) as caught:
            wrap(raised)()
        error = caught.exception
        self.assertEqual((type(error), error.code, error.message), (Batch, 503, "import of [REDACTED_EMAIL]"))
        self.assertIs(error.exceptions[0].__cause__, error)
        self.assertEqual(type(error.exceptions[1]), Batch)
        self.assertNotIn("bob@example.com", "".join(traceback.format_exception(error)) + repr(error) + str(vars(error)))

    def test_an_error_that_is_nested_too_deeply(self):
        def fail():
            error = ValueError("bob@example.com")
            for _ in range(1000):
                error = ExceptionGroup("failed", [error])
            raise error

        started = time.perf_counter()
        with self.assertRaises(failures.ToolCrashed) as caught:
            wrap(fail)()
        self.assertLess(time.perf_counter() - started, 5)
        self.assertNotIn("bob@example.com", str(caught.exception))

    def test_other_errors_stay_the_same_object(self):
        for error in (KeyError("missing"), OSError(2, "No such file", "a"), RuntimeError(object(), (1, 2)), Paused("bob@example.com")):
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
