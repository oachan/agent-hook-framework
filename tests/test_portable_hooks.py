"""The portable logic on its own. This module imports nothing but the package and the standard library."""

import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path

SOURCE = Path(__file__).parents[1] / "packages" / "portable_hooks" / "src"
sys.path.insert(0, str(SOURCE))
from portable_hooks import (  # noqa: E402
    NotSupported,
    check_tool_call,
    compose_prompt,
    needs,
    probe,
    prompt,
    prompt_needs,
    redact,
    redact_content,
    redaction,
    require,
    results_to_clear,
    tool_rules,
)


def conversation(rounds, size=400):
    messages = [{"role": "user", "content": "task"}]
    for index in range(rounds):
        call = {"id": f"c{index}", "name": "log" if index == 0 else "lookup", "args": {"key": index}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append({"role": "tool", "content": "x" * size, "tool_call_id": call["id"]})
    return messages


class Independence(unittest.TestCase):
    def test_the_logic_loads_without_installed_packages(self):
        code = (
            f"import sys; sys.path.insert(0, {str(SOURCE)!r}); import portable_hooks, portable_hooks.probe; "
            "print({name.partition('.')[0] for name in sys.modules} - set(sys.stdlib_module_names) - {'__main__'})"
        )
        output = subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(output.stdout.strip(), "{'portable_hooks'}")


class Redaction(unittest.TestCase):
    def test_known_kinds_are_replaced_also_next_to_chinese_text(self):
        for text, expected in {
            "寄給bob@example.com謝謝": "寄給[REDACTED_EMAIL]謝謝",
            "卡號4111-1111-1111-1111。": "卡號[REDACTED_CREDIT_CARD]。",
            "378282246310005": "[REDACTED_CREDIT_CARD]",
            "身分證A123456789號": "身分證[REDACTED_TW_ID]號",
            "電話0912-345-678或+886 912 345 678": "電話[REDACTED_TW_MOBILE]或[REDACTED_TW_MOBILE]",
        }.items():
            with self.subTest(text=text):
                self.assertEqual(redact(text), expected)

    def test_similar_text_is_kept(self):
        for text in ("4111111111111112", "A123456788", "order 20261230", "1798641439246191", "user@host", "A1234567890"):
            with self.subTest(text=text):
                self.assertEqual(redact(text), text)

    def test_nested_data_numbers_and_keys_are_covered_without_losing_entries(self):
        data = {"a@example.com": 1, "b@example.com": [4111111111111111, True, None, 2.5], "note": ("c@example.com",)}
        original = deepcopy(data)
        self.assertEqual(redact(data), {
            "[REDACTED_EMAIL]": 1, "[REDACTED_EMAIL]#2": ["[REDACTED_CREDIT_CARD]", True, None, 2.5],
            "note": ["[REDACTED_EMAIL]"],
        })
        self.assertEqual(data, original)
        self.assertEqual(redact(redact(data)), redact(data))

    def test_content_blocks_keep_what_the_provider_checks(self):
        signed = {"type": "thinking", "thinking": "bob@example.com", "signature": "s"}
        self.assertEqual(redact_content([
            signed, {"type": "text", "text": "bob@example.com"}, "bob@example.com",
            {"type": "tool_use", "id": "bob@example.com", "name": "mail", "input": {"to": "bob@example.com"}},
            {"unknown": "bob@example.com"},
        ]), [
            signed, {"type": "text", "text": "[REDACTED_EMAIL]"}, "[REDACTED_EMAIL]",
            {"type": "tool_use", "id": "bob@example.com", "name": "mail", "input": {"to": "[REDACTED_EMAIL]"}},
            {"unknown": "[REDACTED_EMAIL]"},
        ])

    def test_own_patterns_and_unsafe_settings(self):
        self.assertEqual(redact("EMP-123 bob@example.com", [], {"employee": r"EMP-\d+"}), "[REDACTED_EMPLOYEE] bob@example.com")
        for kinds, patterns in (
            (["emial"], {}), ([], {}), ("email", {}), ([], {"x": "("}), ([], {"x": "a*"}), ([], {"x": "REDACTED"}),
            ([], {"email": "a"}),
        ):
            with self.subTest(kinds=kinds, patterns=patterns), self.assertRaises(ValueError):
                redaction.check_settings(kinds, patterns)


class Clearing(unittest.TestCase):
    def test_only_old_results_of_long_conversations_are_chosen(self):
        messages = conversation(5)
        self.assertEqual(results_to_clear(messages, trigger_tokens=10_000, keep=2), [])
        self.assertEqual(results_to_clear(messages, trigger_tokens=100, keep=2), [2, 4, 6])
        self.assertEqual(results_to_clear(messages, trigger_tokens=100, keep=2, exclude=["log"]), [4, 6])
        self.assertEqual(results_to_clear(messages, trigger_tokens=100, keep=5), [])
        self.assertEqual(results_to_clear(messages, trigger_tokens=100, keep=0), [2, 4, 6, 8, 10])

    def test_repeated_call_ids_and_unmatched_results(self):
        messages = conversation(3)
        for message in messages:
            for call in message.get("tool_calls", ()):
                call["id"] = "same"
            if message["role"] == "tool":
                message["tool_call_id"] = "same"
        self.assertEqual(results_to_clear(messages, trigger_tokens=0, keep=1, exclude=["log"]), [4])
        messages[2]["tool_call_id"] = "other"
        self.assertEqual(results_to_clear(messages, trigger_tokens=0, keep=1), [4])

    def test_chinese_text_counts_more_than_ascii(self):
        self.assertEqual(results_to_clear(conversation(2), trigger_tokens=250, keep=1), [])
        messages = conversation(2)
        messages[2]["content"] = "字" * 400
        self.assertEqual(results_to_clear(messages, trigger_tokens=250, keep=1), [2])


class ToolRules(unittest.TestCase):
    def test_limits_and_blocked_tools(self):
        rules = [
            {"tool": "pay", "argument": "amount", "min": 1, "max": 100},
            {"tool": "pay", "argument": "currency", "one_of": ["TWD", "USD"], "reason": "只能用台幣或美元。"},
            {"tool": "delete"},
        ]
        tool_rules.check_settings(rules)
        good = {"amount": 100, "currency": "TWD"}
        self.assertIsNone(check_tool_call("pay", good, rules))
        self.assertIsNone(check_tool_call("lookup", {}, rules))
        for change, reason in (
            ({"amount": 100.5}, "at most 100"), ({"amount": 0}, "at least 1"), ({"amount": "500"}, "must be a number"),
            ({"amount": True}, "must be a number"), ({"amount": float("nan")}, "must be a number"),
            ({"currency": "JPY"}, "只能用台幣或美元。"),
        ):
            with self.subTest(change=change):
                self.assertIn(reason, check_tool_call("pay", {**good, **change}, rules))
        self.assertIn("must be given", check_tool_call("pay", {"currency": "TWD"}, rules))
        self.assertIn("not allowed", check_tool_call("delete", {}, rules))

    def test_rules_that_would_never_apply_are_rejected(self):
        for rule in (
            {}, {"tool": "pay", "maximum": 1}, {"tool": "pay", "max": 1}, {"tool": "pay", "argument": "amount"},
            {"tool": "pay", "argument": "a", "max": "1"}, {"tool": "pay", "argument": "a", "one_of": []},
        ):
            with self.subTest(rule=rule), self.assertRaises(ValueError):
                tool_rules.check_settings([rule])


class Prompt(unittest.TestCase):
    SECTIONS = [
        {"text": "Always."}, {"text": "Refund rules.", "tool": "refund"}, {"text": "For small.", "model": "small"},
        {"text": "Wrap up.", "after_tool_results": 2},
    ]

    def test_only_matching_sections_are_added_once(self):
        self.assertEqual(compose_prompt("Base.", self.SECTIONS), "Base.\n\nAlways.")
        full = compose_prompt("Base.", self.SECTIONS, model="small", tools=["refund"], tool_results=2)
        self.assertEqual(full, "Base.\n\nAlways.\n\nRefund rules.\n\nFor small.\n\nWrap up.")
        self.assertEqual(compose_prompt(full, self.SECTIONS, model="small", tools=["refund"], tool_results=2), full)
        self.assertEqual(compose_prompt("", self.SECTIONS), "Always.")
        self.assertEqual(compose_prompt("Say Always. Then stop.", self.SECTIONS), "Say Always. Then stop.\n\nAlways.")

    def test_blocks_keep_their_form(self):
        blocks = [{"type": "text", "text": "Base.", "cache_control": {"type": "ephemeral"}}]
        result = compose_prompt(blocks, self.SECTIONS)
        self.assertEqual(result, [*blocks, {"type": "text", "text": "Always."}])
        self.assertEqual(compose_prompt(result, self.SECTIONS), result)

    def test_invalid_sections(self):
        for section in ({}, {"text": " "}, {"text": "a", "tools": "b"}, {"text": "a", "after_tool_results": 0}):
            with self.subTest(section=section), self.assertRaises(ValueError):
                prompt.check_settings([section])


class SimulatedPlatform:
    """A platform with a flat event format of its own. ``allowed`` is what it really lets a hook do."""

    def __init__(self, allowed):
        self.allowed = allowed

    def model(self, event, hook):
        shown = {key: value for key, value in event.items() if {
            "model": needs.READ_MODEL, "tools": needs.READ_TOOLS,
        }.get(key) in (None, *self.allowed)}
        if needs.READ_HISTORY not in self.allowed:
            shown["messages"] = event["messages"][-1:]
        patch = hook(deepcopy(shown)) or {}
        if needs.MODIFY_PROMPT in self.allowed:
            event = {**event, "system": patch.get("system", event["system"])}
        if needs.MODIFY_MESSAGES in self.allowed and "messages" in patch:
            event = {**event, "messages": [*event["messages"][:-len(shown["messages"])], *patch["messages"]]}
        return event

    def before_tool(self, name, arguments, hook):
        patch = hook({"tool": name, "arguments": deepcopy(arguments)} if needs.READ_CALL in self.allowed else {}) or {}
        if "deny" in patch and needs.REFUSE_CALL in self.allowed:
            return arguments, patch["deny"]
        return patch.get("arguments", arguments) if needs.MODIFY_CALL in self.allowed else arguments, None

    def after_tool(self, result, hook):
        changed = hook(deepcopy(result) if needs.READ_RESULT in self.allowed else None)
        return result if changed is None or needs.MODIFY_RESULT not in self.allowed else changed


def probe_platform(platform):
    """Drive the probe the way a platform would, with a model that repeats what it was given."""
    seen = probe.Observations()

    def on_model(event):
        seen.model, seen.tools, seen.last_messages = event.get("model"), event.get("tools", ()), event["messages"]
        return {
            "system": probe.rewrite(event["system"], probe.SYSTEM),
            "messages": probe.rewrite(event["messages"], probe.MESSAGE),
        }

    def on_call(event):
        seen.call = event
        return {"arguments": probe.rewrite(event.get("arguments", {}), probe.ARGUMENT)} if event else None

    def on_result(result):
        seen.result = result
        return probe.rewrite(result, probe.RESULT) if result else None

    def run(on_call):
        ran = []
        event = {"model": "m", "tools": ["probe"], "system": probe.SYSTEM_PROMPT, "messages": [{"role": "user", "content": probe.TASK}]}
        platform.model(event, on_model)
        arguments, denied = platform.before_tool("probe", {"text": probe.word(probe.ARGUMENT)}, on_call)
        if denied is None:
            ran.append(arguments)
            result = platform.after_tool(probe.tool_result(arguments["text"]), on_result)
        else:
            result = denied
        event["messages"] += [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "name": "probe", "args": arguments}]},
            {"role": "tool", "content": result, "tool_call_id": "1"},
        ]
        return ran, platform.model(event, on_model)

    ran, seen.model_received = run(on_call)
    seen.tool_received = ran[0]
    first = deepcopy(seen)
    ran, first.refusal_received = run(lambda event: {"deny": probe.REFUSAL})
    first.refusal_runs = len(ran)
    return probe.judge(first)


class PlatformPermissions(unittest.TestCase):
    READS = frozenset(need for need in needs.ALL if need.endswith(":read"))

    def test_the_probe_finds_exactly_what_each_platform_allows(self):
        cases = [needs.ALL, self.READS, needs.ALL - {needs.REFUSE_CALL}, needs.ALL - {needs.READ_HISTORY}, frozenset()]
        # Changing something that the hook cannot see is not observable, so drop those pairs too.
        cases += [needs.ALL - {need} for need in needs.ALL if not need.endswith(":read")]
        for allowed in cases:
            with self.subTest(missing=sorted(needs.ALL - allowed)):
                verdict = probe_platform(SimulatedPlatform(allowed))
                # The probe rewrites the message through the history, so it needs to see that first.
                expected = allowed - {needs.MODIFY_MESSAGES} if needs.READ_HISTORY not in allowed else allowed
                self.assertEqual(verdict.offered, expected)
                self.assertEqual(verdict.unconfirmed, frozenset())

    def test_a_model_that_ignored_the_task_confirms_nothing(self):
        verdict = probe.judge(probe.Observations(model="m", tools=["probe"], model_received="Hello!", refusal_runs=0))
        self.assertEqual(verdict.offered, {needs.READ_MODEL, needs.READ_TOOLS})
        self.assertLessEqual({need for need in needs.ALL if not need.endswith(":read")}, verdict.unconfirmed)

    def test_an_observing_platform_enables_only_what_it_can_support(self):
        offered = probe_platform(SimulatedPlatform(self.READS)).offered
        for name, required in {
            "redaction": needs.REDACTION, "clearing": needs.CLEARING, "rules": needs.TOOL_RULES,
            "prompt": prompt_needs([{"text": "a"}]),
        }.items():
            with self.subTest(name=name):
                with self.assertRaisesRegex(NotSupported, name):
                    require(name, required, offered)
                require(name, required, needs.ALL)
        require("audit", {needs.READ_CALL, needs.READ_RESULT}, offered)
        with self.assertRaises(ValueError):
            require("typo", {"before_tool.cal:refuse"}, needs.ALL)

    def test_a_prompt_needs_only_what_its_conditions_use(self):
        self.assertEqual(prompt_needs([{"text": "a"}]), {needs.MODIFY_PROMPT})
        self.assertEqual(prompt_needs([{"text": "a", "tool": "x"}]), {needs.MODIFY_PROMPT, needs.READ_TOOLS})

    def test_a_shape_holds_no_content(self):
        self.assertEqual(probe.shape({"to": "bob@example.com", "items": [1, None]}), {"to": "str", "items": ["int", "NoneType"]})


if __name__ == "__main__":
    unittest.main()
