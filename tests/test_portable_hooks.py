"""The portable logic on its own. This module imports nothing but the package and the standard library."""

import json
import subprocess
import sys
import time
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

SOURCE = Path(__file__).parents[1] / "packages" / "portable_hooks" / "src"
sys.path.insert(0, str(SOURCE))
from portable_hooks import (  # noqa: E402
    NotSupported,
    check_tool_call,
    compose_prompt,
    context,
    needs,
    probe,
    prompt,
    prompt_needs,
    redact,
    redact_content,
    redact_message,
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

    def test_a_number_before_a_card_does_not_hide_it(self):
        for text in ("2026 4111 1111 1111 1111", "3000 4111-1111-1111-1111", "4111111111111111 4111111111111111"):
            with self.subTest(text=text):
                self.assertNotIn("1111", redact(text))

    def test_json_text_is_redacted_as_data_and_stays_valid(self):
        data = {"note": "電話\n0912345678\n4111111111111111\nbob@example.com", "card": 4111111111111111}
        for ensure_ascii in (True, False):
            text = json.dumps(data, ensure_ascii=ensure_ascii)
            self.assertEqual(json.loads(redact(text)), redact(data))
            inside = redact(f"Result: {text}")
            for secret in ("0912345678", "4111111111111111", "bob@example.com"):
                self.assertNotIn(secret, inside)
            self.assertEqual(redact(redact(text)), redact(text))
        self.assertEqual(redact('{"a":  1}'), '{"a":  1}')

    def test_repeated_json_keys_are_all_checked(self):
        text = '{"to": "bob@example.com", "to": "none", "to#2": 1}'
        self.assertEqual(json.loads(redact(text)), {"to": "[REDACTED_EMAIL]", "to#3": "none", "to#2": 1})
        self.assertEqual(redact('{"a": 1, "a": 2}'), '{"a": 1, "a": 2}')

    def test_numbers_are_checked_by_their_digits(self):
        for number in (4111111111111111, 4111111111111111.0):
            self.assertEqual(redact(number), "[REDACTED_CREDIT_CARD]")
            self.assertEqual(redact(f'{{"card": {number}}}'), '{"card": "[REDACTED_CREDIT_CARD]"}')
        self.assertEqual(redact(886912345678.0), "[REDACTED_TW_MOBILE]")
        for number in (912345678, 1.5, float("inf"), 10**5000, True):
            self.assertIs(redact(number), number)

    def test_text_that_is_split_between_blocks(self):
        cache = {"cache_control": {"type": "ephemeral"}}
        first, second = {"type": "text", "text": "Card 4111 1111"}, {"type": "text", "text": " 1111 1111.", **cache}
        image = {"type": "image", "base64": "eA=="}
        self.assertEqual(redact_content([image, first, second]), [
            image, {"type": "text", "text": "Card [REDACTED_CREDIT_CARD].", **cache},
        ])
        address = "write bob.smith@mail.example.com now"
        for cut in range(1, len(address)):
            for second_cut in (cut, len(address) - 1):
                texts = [address[:cut], address[cut:max(cut, second_cut)], address[max(cut, second_cut):]]
                blocks = redact_content([{"type": "text", "text": text} for text in texts])
                self.assertEqual("".join(block["text"] for block in blocks), "write [REDACTED_EMAIL] now")
        # Seen in one block only, as JSON or behind a letter that belongs to another block.
        for texts in (["x", "0912345678"], ['{"a": "bob\\u0040example.com"}', "b"], ['{"card": 41111111', "11111111}"]):
            joined = "".join(block["text"] for block in redact_content([{"type": "text", "text": text} for text in texts]))
            self.assertIn("[REDACTED_", joined)
            self.assertNotRegex(joined, r"0912345678|u0040|1111")
        whole = [{"type": "text", "text": "a"}, "b", {"type": "text", "text": "c"}]
        self.assertEqual(redact_content(whole), whole)

    def test_identifiers_stay_equal_in_every_form(self):
        rule = ([], {"reference": r"ref-\d+"})
        block = {"type": "tool_use", "id": "ref-1", "name": "ref-2", "input": {"id": "ref-3"}}
        self.assertEqual(redact_content([block], *rule), [{**block, "input": {"id": "[REDACTED_REFERENCE]"}}])
        changed = redact_message({"content": "", "additional_kwargs": {
            "function_call": {"name": "ref-2", "arguments": '{"id": "ref-3"}'}, "note": "ref-4",
            "__openai_function_call_ids__": {"ref-1": "ref-5"},
        }}, *rule)["additional_kwargs"]
        self.assertEqual(changed, {
            "function_call": {"name": "ref-2", "arguments": '{"id": "[REDACTED_REFERENCE]"}'}, "note": "[REDACTED_REFERENCE]",
            "__openai_function_call_ids__": {"ref-1": "ref-5"},
        })

    def test_similar_text_is_kept(self):
        for text in ("4111111111111112", "A123456788", "order 20261230", "1798641439246191", "user@host", "A1234567890"):
            with self.subTest(text=text):
                self.assertEqual(redact(text), text)

    def test_nested_data_numbers_and_keys_are_covered_without_losing_entries(self):
        data = {4111111111111111: 0, "a@example.com": 1, "b@example.com": [4111111111111111, True, None, 2.5], "note": ("c@example.com",)}
        original = deepcopy(data)
        self.assertEqual(redact(data), {
            "[REDACTED_CREDIT_CARD]": 0, "[REDACTED_EMAIL]": 1, "[REDACTED_EMAIL]#2": ["[REDACTED_CREDIT_CARD]", True, None, 2.5],
            "note": ["[REDACTED_EMAIL]"],
        })
        self.assertEqual(data, original)
        self.assertEqual(redact(redact(data)), redact(data))

    def test_a_split_never_protects_less_than_the_whole_text(self):
        patterns = {"order": r"(?<=ID: )\d+", "price": r"\d+(?= TWD)", "password": 'password: "[^"]+"', "token": r"token=\{[^}]*\}",
                    "field": '"password": "[^"]+"', "pw": r'pw: "\d{10}-\w+"', "cfg": r'cfg=\{"k":"[^"]+"'}
        for text in (
            r"note\n0912345678 end", r"x \u8a71A123456789 end", 'Result: {"note": "\\n4111111111111111"} end', "ID: 12345 end",
            "pay 12345 TWD", 'Result: {"password": "hunter2"}', 'pw: "0912345678-hunter2"',
            'cfg={"k":"hunter2","to":"bob@example.com"}', 'the password: "hunter2" end', 'a token={"k": 1} end', "bob@example.com amy@example.com",
        ):
            whole = redact(text, patterns=patterns)
            self.assertIn("[REDACTED_", whole)
            for first in range(len(text) + 1):
                for second in range(first, len(text) + 1):
                    texts = [text[:first], text[first:second], text[second:]]
                    blocks = [{"type": "text", "text": part} for part in texts]
                    for changed in (redact_content(blocks, patterns=patterns), redact(blocks, patterns=patterns)):
                        joined = "".join(block["text"] for block in changed)
                        # A piece that looks complete by itself may be replaced as well, so compare what is left.
                        for secret in ("0912345678", "A123456789", "41111111", "12345", "hunter2", '"k"', "example"):
                            self.assertNotIn(secret, joined, texts)

    def test_json_between_other_text_stays_json(self):
        data = '{"to":"bob\\u0040example.com", "card": 4111111111111111, "n": 1.10}'
        self.assertEqual(redact_content(["Found:", data, "Done."]), [
            "Found:", '{"to":"[REDACTED_EMAIL]", "card": "[REDACTED_CREDIT_CARD]", "n": 1.10}', "Done.",
        ])

    def test_many_equal_keys_stay_fast(self):
        text = "{" + ",".join(['"a": "bob@example.com"', '"bob@example.com": 1'] * 10_000) + "}"
        started = time.perf_counter()
        self.assertNotIn("bob", redact(text))
        self.assertLess(time.perf_counter() - started, 3)

    def test_provider_fields_survive(self):
        signed = {"type": "text", "text": "hi", "extras": {"signature": "A123456789"}}
        self.assertEqual(redact_content([signed]), [signed])
        merged = redact_content([
            {"type": "text", "text": "bob@exam", "citations": [1]}, {"type": "text", "text": "ple.com", "citations": None},
        ])
        self.assertEqual(merged, [{"type": "text", "text": "[REDACTED_EMAIL]", "citations": [1]}])
        self.assertEqual(redact({4111111111111111.0: 1}), {"[REDACTED_CREDIT_CARD]": 1})

    def test_only_blocks_that_share_a_match_are_merged(self):
        def cited(text, source):
            return {"type": "text", "text": text, "citations": [source]}

        self.assertEqual(
            redact_content([cited("one ", 1), cited("bob@exam", 2), cited("ple.com", 3), cited(" two", 4)]),
            [cited("one ", 1), {"type": "text", "text": "[REDACTED_EMAIL]", "citations": [2, 3]}, cited(" two", 4)],
        )

    def test_other_values_in_json_stay_as_they_were(self):
        rest = '"n": 1e400, "p": 12345678901234567890.123, "z": 1.10, "half": "\\ud83d", "none": null, "yes": true'
        self.assertEqual(
            redact(' {"to": "bob@example.com", ' + rest + "}\n"), ' {"to": "[REDACTED_EMAIL]", ' + rest + "}\n",
        )
        redact('{"to": "bob@example.com", "half": "\\ud83d"}').encode()

    def test_content_blocks_keep_what_the_provider_checks(self):
        signed = {"type": "thinking", "thinking": "bob@example.com", "signature": "s"}
        self.assertEqual(redact_content([
            signed, {"type": "text", "text": "bob@example.com "}, "bob@example.com",
            {"type": "tool_use", "id": "bob@example.com", "name": "mail", "input": {"to": "bob@example.com"}},
            {"unknown": "bob@example.com"},
            {"type": "file", "file": {"filename": "bob@example.com", "file_data": "data:,bob@example.com"}},
        ]), [
            signed, {"type": "text", "text": "[REDACTED_EMAIL] "}, "[REDACTED_EMAIL]",
            {"type": "tool_use", "id": "bob@example.com", "name": "mail", "input": {"to": "[REDACTED_EMAIL]"}},
            {"unknown": "[REDACTED_EMAIL]"},
            {"type": "file", "file": {"filename": "[REDACTED_EMAIL]", "file_data": "data:,bob@example.com"}},
        ])

    def test_own_patterns_and_unsafe_settings(self):
        self.assertEqual(redact("EMP-123 bob@example.com", [], {"employee": r"EMP-\d+"}), "[REDACTED_EMPLOYEE] bob@example.com")
        for kinds, patterns in (
            (["emial"], {}), ([], {}), ("email", {}), ([], {"x": "("}), ([], {"x": "a*"}), ([], {"x": "REDACTED"}),
            ([], {"email": "a"}), ([], {"x": "EMAIL"}), ([], {"x": "SECOND", "second": "abc"}),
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

    def test_a_name_in_place_of_a_list_is_rejected(self):
        with self.assertRaises(ValueError):
            context.check_settings(1, 1, "log")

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

    def test_one_of_compares_types_exactly(self):
        rules = [{"tool": "t", "argument": "a", "one_of": [1, "x", None, 2.5]}]
        tool_rules.check_settings(rules)
        for value in (1, "x", None, 2.5):
            self.assertIsNone(check_tool_call("t", {"a": value}, rules))
        for value in (True, 1.0, "1", [1], {"a": 1}):
            self.assertIsNotNone(check_tool_call("t", {"a": value}, rules))

    def test_rules_that_would_never_apply_are_rejected(self):
        for rule in (
            {}, {"tool": "pay", "maximum": 1}, {"tool": "pay", "max": 1}, {"tool": "pay", "argument": "amount"},
            {"tool": "pay", "argument": "a", "max": "1"}, {"tool": "pay", "argument": "a", "one_of": []},
            {"tool": "pay", "argument": "a", "one_of": [[1]]}, {"tool": "pay", "argument": "a", "one_of": [{"b": 1}]},
            {"tool": "pay", "argument": "a", "one_of": [float("nan")]}, {"tool": "pay", "argument": "a", "max": float("inf")},
            {"tool": "pay", "argument": [], "max": 1}, {"tool": "pay", "argument": "", "max": 1}, "pay",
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
    """A platform with a flat event format of its own. ``allowed`` is what it really lets a hook do.

    ``window`` is how many messages a hook sees without the full history. ``roles`` are those that it may change.
    ``hidden`` roles are not shown, and ``show`` limits what is shown of a message.
    """

    def __init__(self, allowed, window=1, roles=("user", "assistant", "tool"), hidden=(), show=lambda message: message):
        self.allowed, self.window, self.roles, self.hidden, self.show = allowed, window, roles, hidden, show

    def model(self, event, hook):
        shown = {key: value for key, value in event.items() if {
            "model": needs.READ_MODEL, "tools": needs.READ_TOOLS,
        }.get(key) in (None, *self.allowed)}
        if needs.READ_HISTORY not in self.allowed:
            shown["messages"] = event["messages"][-self.window:]
        shown["messages"] = [self.show(message) for message in shown["messages"] if message["role"] not in self.hidden]
        patch = hook(deepcopy(shown)) or {}
        if needs.MODIFY_PROMPT in self.allowed:
            event = {**event, "system": patch.get("system", event["system"])}
        if needs.MODIFY_MESSAGES in self.allowed and "messages" in patch:
            patched = iter(patch["messages"])
            start = len(event["messages"]) - len(shown["messages"]) if needs.READ_HISTORY not in self.allowed else 0
            event = {**event, "messages": [
                old if index < start or old["role"] in self.hidden else new if (new := next(patched))["role"] in self.roles else old
                for index, old in enumerate(event["messages"])
            ]}
        return event

    def before_tool(self, name, arguments, hook, identifier):
        patch = hook({"id": identifier, "tool": name, "arguments": deepcopy(arguments)} if needs.READ_CALL in self.allowed else {}) or {}
        if "deny" in patch and needs.REFUSE_CALL in self.allowed:
            return arguments, patch["deny"]
        return patch.get("arguments", arguments) if needs.MODIFY_CALL in self.allowed else arguments, None

    def after_tool(self, result, hook):
        changed = hook(deepcopy(result) if needs.READ_RESULT in self.allowed else None)
        return result if changed is None or needs.MODIFY_RESULT not in self.allowed else changed


def observe_platform(platform):
    """Drive the probe the way a platform would, with a model that repeats what it was given."""
    seen = probe.Observations()

    def on_model(event):
        seen.model, seen.tools, seen.last_messages = event.get("model", ""), event.get("tools", ()), event["messages"]
        return {"system": probe.rewrite(event["system"], "before_model"), "messages": [
            probe.rewrite(message, "before_model.assistant" if message["role"] == "assistant" else "before_model")
            for message in event["messages"]
        ]}

    def on_call(event):
        seen.call = event
        return probe.rewrite(event, "before_tool")

    def on_refused_call(event):
        refused.append(event)
        return {"deny": probe.REFUSAL}

    def on_result(result):
        seen.result = result or ""
        return probe.rewrite(result, "after_tool")

    def run(on_call):
        ran = []
        event = {"model": "m", "tools": [probe.TOOL], "system": probe.SYSTEM_PROMPT, "messages": [{"role": "user", "content": probe.TASK}]}
        for index in range(probe.CALLS):
            platform.model(event, on_model)
            requested = {"text": probe.word(probe.ARGUMENT)}
            arguments, answer = platform.before_tool(probe.TOOL, requested, on_call, str(index))
            if answer is None:
                ran.append(arguments)
                answer = platform.after_tool(probe.tool_result(arguments["text"]), on_result)
            call = {"id": str(index), "name": probe.TOOL, "args": requested}
            event["messages"] += [
                {"role": "assistant", "content": probe.word(probe.REPLY), "tool_calls": [call]},
                {"role": "tool", "content": answer, "tool_call_id": str(index)},
            ]
        return ran, platform.model(event, on_model)

    refused = []
    seen.tool_received, received = run(on_call)
    seen.system_received, seen.model_received = received["system"], received["messages"]
    first = deepcopy(seen)
    ran, received = run(on_refused_call)
    first.refused_calls, first.refusal_runs, first.refusal_received = refused, len(ran), received["messages"]
    return first


def probe_platform(platform):
    return probe.judge(observe_platform(platform))


def paths(value):
    """Every position inside nested plain data."""
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, (list, tuple)) else ()
    for key, item in items:
        yield (key,)
        yield from ((key, *rest) for rest in paths(item))


def replacements(value, path):
    """Copies of the data in which one value is absent, of the wrong type, or only mentions what was expected."""
    if not path:
        yield from ((str(item), item) for item in (None, 7, "elsewhere", {}, [], [None]))
        yield "mention", f"did not see {value}"
        return
    for change in ("remove", None, 7, "elsewhere", [], {}, "mention", "description"):
        copy = deepcopy(list(value) if isinstance(value, tuple) else value)
        parent = copy
        for key in path[:-1]:
            parent = parent[key]
        old = parent[path[-1]]
        if change == "remove":
            del parent[path[-1]]
        elif change == "mention":
            parent[path[-1]] = f"did not see {old}"
        elif change == "description":
            parent[path[-1]] = [{"type": "text", "text": "ordinary", "description": old}]
        else:
            parent[path[-1]] = change
        yield str(change), copy


class PlatformPermissions(unittest.TestCase):
    READS = frozenset(need for need in needs.ALL if need.endswith(":read"))

    def test_the_probe_finds_exactly_what_each_platform_allows(self):
        cases = [needs.ALL, self.READS, needs.ALL - {needs.REFUSE_CALL}, needs.ALL - {needs.READ_HISTORY}, frozenset()]
        # Changing something that the hook cannot see is not observable, so drop those pairs too.
        cases += [needs.ALL - {need} for need in needs.ALL if not need.endswith(":read")]
        cases += [needs.ALL - {need} for need in (needs.READ_MODEL, needs.READ_TOOLS, needs.READ_RESULT, needs.READ_CALL)]
        for allowed in cases:
            with self.subTest(missing=sorted(needs.ALL - allowed)):
                verdict = probe_platform(SimulatedPlatform(allowed))
                # A hook cannot change what it does not see, and cannot say which call it refused.
                expected = allowed - {hidden for seen, hidden in (
                    (needs.READ_HISTORY, needs.MODIFY_MESSAGES), (needs.READ_RESULT, needs.MODIFY_RESULT),
                    (needs.READ_CALL, needs.MODIFY_CALL), (needs.READ_CALL, needs.REFUSE_CALL),
                ) if seen not in allowed}
                self.assertEqual(verdict.offered, expected)
                if needs.READ_CALL in allowed:
                    self.assertEqual(verdict.unconfirmed, frozenset())

    def test_partial_permissions_are_not_reported_as_whole_ones(self):
        only_user = probe_platform(SimulatedPlatform(needs.ALL, roles=("user",)))
        self.assertEqual(only_user.offered, needs.ALL - {needs.MODIFY_MESSAGES})
        recent = probe_platform(SimulatedPlatform(needs.ALL - {needs.READ_HISTORY}, window=5))
        self.assertNotIn(needs.READ_HISTORY, recent.offered)
        with self.assertRaises(KeyError):
            probe.rewrite("x", "somewhere")

    def test_every_role_and_field_counts(self):
        for roles in (("user", "tool"), ("user", "assistant"), ("assistant", "tool")):
            with self.subTest(roles=roles):
                verdict = probe_platform(SimulatedPlatform(needs.ALL, roles=roles))
                self.assertEqual((verdict.offered, verdict.denied), (needs.ALL - {needs.MODIFY_MESSAGES}, {needs.MODIFY_MESSAGES}))
        no_arguments = SimulatedPlatform(needs.ALL, show=lambda message: {
            **message, "tool_calls": [{**call, "args": {}} for call in message.get("tool_calls", ())],
        })
        for platform in (SimulatedPlatform(needs.ALL, hidden=("assistant",)), no_arguments):
            self.assertFalse(probe_platform(platform).offered & {needs.READ_HISTORY, needs.MODIFY_MESSAGES})

    def test_nothing_observed_is_unconfirmed(self):
        self.assertEqual(probe.judge(probe.Observations()).unconfirmed, needs.ALL)

    def test_free_text_and_missing_evidence_confirm_nothing(self):
        whole = observe_platform(SimulatedPlatform(needs.ALL))
        self.assertEqual(probe.judge(whole).offered, needs.ALL)
        answer = " ".join(probe.word(place, "changed") for place in (probe.MESSAGE, probe.RESULT, probe.EARLIER))
        unpaired = [message for message in whole.refusal_received if message["role"] != "assistant"]
        for change, need in (
            ({"refused_calls": None}, needs.REFUSE_CALL), ({"refused_calls": []}, needs.REFUSE_CALL),
            ({"refusal_received": "did not see probe-refused"}, needs.REFUSE_CALL),
            ({"refusal_received": unpaired}, needs.REFUSE_CALL),
            ({"call": {"tool": probe.TOOL, "arguments": {}, "description": probe.word(probe.ARGUMENT)}, "tool_received": None}, needs.READ_CALL),
            ({"model_received": answer}, needs.MODIFY_MESSAGES), ({"model_received": answer}, needs.MODIFY_RESULT),
            ({"model_received": whole.model_received[:3]}, needs.MODIFY_MESSAGES),
            ({"last_messages": whole.last_messages[:3], "model_received": None}, needs.READ_HISTORY),
        ):
            with self.subTest(change=change):
                self.assertIn(need, probe.judge(replace(whole, **change)).unconfirmed)
        hidden = {"tool": probe.TOOL, "arguments": {}, "description": probe.word(probe.ARGUMENT)}
        self.assertIn(needs.READ_CALL, probe.judge(replace(whole, call=hidden)).denied)
        self.assertIn(needs.REFUSE_CALL, probe.judge(replace(whole, refusal_runs=1)).denied)

    # All of these rest on the same run, so one unexpected record of it leaves them all without proof.
    RUN = frozenset({needs.MODIFY_CALL, needs.MODIFY_MESSAGES, needs.MODIFY_RESULT, needs.READ_HISTORY})

    def test_every_part_of_the_evidence_is_necessary(self):
        """Break each value of the evidence in turn, instead of checking a list of known tricks."""
        whole = observe_platform(SimulatedPlatform(needs.ALL))
        relies_on = {
            "model": {needs.READ_MODEL}, "tools": {needs.READ_TOOLS}, "last_messages": {needs.READ_HISTORY},
            "call": {needs.READ_CALL}, "result": {needs.READ_RESULT}, "tool_received": self.RUN,
            "system_received": {needs.MODIFY_PROMPT}, "model_received": self.RUN, "refused_calls": {needs.REFUSE_CALL},
            "refusal_runs": {needs.REFUSE_CALL}, "refusal_received": {needs.REFUSE_CALL},
        }
        self.assertEqual(set(relies_on), set(vars(whole)))
        # What the model wrote next to a refused call proves nothing, and rules do not need the ID of a call. Any name
        # is a model, and a platform may add its own text around the prompt and the task.
        accepted = {("call", "id"), ("model", "elsewhere"), ("model", "mention"), ("system_received", "mention")}
        accepted |= {("refusal_received", index, "content") for index in (1, 3, 5)}
        accepted.add(("refusal_received", 0, "content", "mention"))
        checked = 0
        for name, related in relies_on.items():
            value = getattr(whole, name)
            for path in [(), *paths(value)]:
                for change, broken in replacements(value, path):
                    place = (name, *path, change)
                    if any(place[:len(item)] == item for item in accepted):
                        # Text that only is not text still makes a message unusable.
                        if name != "refusal_received" or change in ("elsewhere", "mention"):
                            self.assertEqual(probe.judge(replace(whole, **{name: broken})).offered, needs.ALL)
                        continue
                    lost = needs.ALL - probe.judge(replace(whole, **{name: broken})).offered
                    # Text that only the model received was not shown to the hook.
                    expected = {needs.READ_HISTORY} if place == ("model_received", 0, "content", "mention") else related
                    if place == ("model_received", "None"):  # Not observed, which leaves the tool's own record.
                        expected = {needs.MODIFY_MESSAGES, needs.MODIFY_RESULT}
                    with self.subTest(name=name, path=path, change=change):
                        # The result shows the argument too, so it is compared with what the tool recorded.
                        self.assertEqual(lost - {needs.READ_RESULT} if name == "tool_received" else lost, expected)
                        checked += 1
        self.assertGreater(checked, 300)

    def test_contradicting_evidence_is_not_ignored(self):
        whole = observe_platform(SimulatedPlatform(needs.ALL))
        received = whole.model_received
        original = probe.tool_result(probe.word(probe.ARGUMENT))

        def results(change):
            return [change(item) if item["role"] == "tool" else item for item in received]

        def more(messages, count):
            """The same conversation with more calls."""
            extra = [{**call, "tool_calls": [{**call["tool_calls"][0], "id": f"x{index}"}]} if call["role"] == "assistant"
                     else {**call, "tool_call_id": f"x{index}"} for index in range(count) for call in messages[1:3]]
            return [*messages, *extra]

        run, history, call = self.RUN, needs.READ_HISTORY, needs.MODIFY_CALL
        cases = {
            "second task": ({"model_received": [*received, {"role": "user", "content": probe.TASK}]}, run),
            "task in another role": ({"model_received": [*received, {"role": "developer", "content": probe.TASK}]}, {needs.MODIFY_MESSAGES}),
            "original reply without a call": (
                {"model_received": [*received, {"role": "assistant", "content": probe.word(probe.REPLY)}]}, run),
            "original arguments in the provider's own field": ({"model_received": [
                {**item, "additional_kwargs": {"arguments": '{"text": "probe-argument-original"}'}}
                if item["role"] == "assistant" else item for item in received]}, {needs.MODIFY_MESSAGES}),
            "original prompt as a message": (
                {"model_received": [{"role": "system", "content": probe.SYSTEM_PROMPT}, *received]}, {needs.MODIFY_PROMPT}),
            "original result next to the changed one": ({"model_received": results(lambda item: {**item, "content": [
                {"type": "text", "text": item["content"]}, {"type": "json", "json": original}]})}, run),
            "tool ran with the original argument": ({"model_received": results(lambda item: {
                **item, "content": item["content"].replace("argument-changed", "argument-original")})}, run),
            "fewer runs than results": (
                {"model_received": more(received, 2), "last_messages": more(whole.last_messages, 2)},
                run),
            "model received fewer calls": (
                {"last_messages": more(whole.last_messages, 1), "tool_received": [*whole.tool_received, whole.tool_received[0]]},
                run),
            "different IDs in the two records": (
                {"last_messages": [*whole.last_messages[:5], *more(whole.last_messages, 1)[-2:]]},
                {history}),
            "another user message": ({"model_received": [*received, {"role": "user", "content": "Go on."}]}, run),
            "original reply split into blocks": ({"model_received": [
                *received, {"role": "assistant", "content": [
                    {"type": "text", "text": "probe-reply-"}, {"type": "text", "text": "original"}]}]}, run),
            "original split inside a reply": ({"model_received": [{**item, "content": [
                {"type": "text", "text": item["content"] + " probe-reply-"}, {"type": "text", "text": "original"},
            ]} if item["role"] == "assistant" else item for item in received]}, {needs.MODIFY_MESSAGES, history}),
            "refused arguments differ": ({"refused_calls": [
                {**item, "arguments": {**item["arguments"], "other": 1}} for item in whole.refused_calls]}, {needs.REFUSE_CALL}),
            "model's refused arguments differ": ({"refusal_received": [{**item, "tool_calls": [
                {**one, "args": {**one["args"], "other": 1}} for one in item["tool_calls"]]}
                if item["role"] == "assistant" else item for item in whole.refusal_received]}, {needs.REFUSE_CALL}),
            "hook saw only recent calls": (
                {"model_received": more(received, 2), "tool_received": [*whole.tool_received, *whole.tool_received[:2]]},
                {history}),
            "blank IDs": ({
                "refused_calls": [{**item, "id": " "} for item in whole.refused_calls],
                "refusal_received": [{**item, "tool_call_id": " "} if item["role"] == "tool" else {
                    **item, "tool_calls": [{**one, "id": " "} for one in item["tool_calls"]],
                } if item["role"] == "assistant" else item for item in whole.refusal_received],
            }, {needs.REFUSE_CALL}),
            "task in the system prompt": (
                {"system_received": f"{whole.system_received} {probe.TASK}"}, {needs.MODIFY_MESSAGES}),
            "original result in the system prompt": (
                {"system_received": f"{whole.system_received} {original}"}, {needs.MODIFY_MESSAGES, needs.MODIFY_RESULT}),
            "original split between system messages": ({"model_received": [
                {"role": "system", "content": "probe-message-"}, {"role": "system", "content": "original"}, *received,
            ]}, {needs.MODIFY_MESSAGES}),
            "original as a field name": (
                {"model_received": [{**received[0], "extra": {"probe-message-original": 1}}, *received[1:]]},
                {needs.MODIFY_MESSAGES}),
            "original in capitals": (
                {"model_received": [{"role": "system", "content": probe.TASK.upper()}, *received]}, {needs.MODIFY_MESSAGES}),
            "unknown block": ({"model_received": [{"role": "system", "content": [{"type": "input_text", "text": "a"}]},
                                                  *received]}, run),
            "reasoning of the user": ({"model_received": [{**received[0], "content": [
                {"type": "reasoning", "text": probe.TASK}, {"type": "text", "text": received[0]["content"]}]},
                *received[1:]]}, run),
            "calls by the user": ({"model_received": [{**received[0], "tool_calls": [{"id": "9", "name": "other", "args": {}}]},
                                                      *received[1:]]}, run),
            "history as changed by the hook": ({"last_messages": received}, {history}),
            "call as changed by the hook": (
                {"call": {**whole.call, "arguments": {"text": probe.word(probe.ARGUMENT, "changed")}}}, {needs.READ_CALL}),
            "result as changed by the hook": (
                {"result": probe.rewrite(whole.result, "after_tool")}, {needs.READ_RESULT}),
            "result of another run": ({"result": original}, {needs.READ_RESULT, call}),
            "tool ran in spite of the refusal": ({"refusal_received": [
                {"role": "system", "content": original}, *whole.refusal_received]}, {needs.REFUSE_CALL}),
            "the same ID for every call": ({name: [
                {**item, **({"tool_calls": [{**one, "id": "probe"} for one in item["tool_calls"]]} if "tool_calls" in item
                            else {"tool_call_id": "probe"} if item["role"] == "tool" else {})} for item in getattr(whole, name)
            ] for name in ("last_messages", "model_received")}, run),
            "one refusal recorded three times": ({
                "refused_calls": whole.refused_calls[:1] * 3,
                "refusal_received": [whole.refusal_received[0], *whole.refusal_received[1:3] * 3]}, {needs.REFUSE_CALL}),
            "original argument in a system message": ({"model_received": [
                *received, {"role": "system", "content": f"Last call: {probe.word(probe.ARGUMENT)}"}]}, {needs.MODIFY_MESSAGES}),
            "original reply in the system prompt": (
                {"system_received": f"{whole.system_received} {probe.word(probe.REPLY)}"}, {needs.MODIFY_MESSAGES}),
            "original reply after the task": ({"model_received": [
                {**received[0], "content": received[0]["content"] + probe.word(probe.REPLY)}, *received[1:]]},
                {needs.MODIFY_MESSAGES, history}),
            "original in a field of a text block": ({"model_received": [
                {**item, "content": [{"type": "text", "text": item["content"], "raw": probe.word(probe.REPLY)}]}
                if index == 1 else {**item, "content": [{"type": "text", "text": item["content"]}]}
                for index, item in enumerate(received)]}, {needs.MODIFY_MESSAGES}),
            "split result in spite of the refusal": ({"refusal_received": [{"role": "system", "content": [
                {"type": "text", "text": "probe-result-"}, {"type": "text", "text": "original"}]},
                *whole.refusal_received]}, {needs.REFUSE_CALL}),
            "no request log and an original in the result": ({"model_received": None, "result": original}, {
                needs.MODIFY_MESSAGES, needs.MODIFY_RESULT, call, needs.READ_RESULT}),
            "refused call as changed by the hook": ({"refused_calls": [
                {**item, "arguments": {"text": probe.word(probe.ARGUMENT, "changed")}} for item in whole.refused_calls]},
                {needs.REFUSE_CALL}),
            "arguments as JSON text": (
                {"call": {**whole.call, "arguments": '{"text": "probe-argument-original"}'}}, {needs.READ_CALL}),
            "names that are not text": ({"tools": ["probe", None]}, {needs.READ_TOOLS}),
        }
        for name, (change, lost) in cases.items():
            with self.subTest(name=name):
                self.assertEqual(needs.ALL - probe.judge(replace(whole, **change)).offered, lost)

    def test_honest_evidence_is_not_denied(self):
        whole = observe_platform(SimulatedPlatform(needs.ALL))
        verdict = probe.judge(replace(whole, call={"tool": "finish", "arguments": {}}, result="Saved."))
        self.assertEqual(verdict.denied, frozenset())
        self.assertEqual(verdict.unconfirmed, {needs.READ_CALL, needs.READ_RESULT})
        thinking = {"type": "thinking", "thinking": f"Call it with {probe.word(probe.ARGUMENT)}", "signature": "s"}
        self.assertEqual(probe.rewrite([thinking], "before_model.assistant"), [thinking])
        received = [{**item, "content": [thinking, {"type": "text", "text": item["content"]}]}
                    if item["role"] == "assistant" else item for item in whole.model_received]
        self.assertEqual(probe.judge(replace(whole, model_received=received)).offered, needs.ALL)

    def test_endless_data_is_judged(self):
        whole = observe_platform(SimulatedPlatform(needs.ALL))
        endless = {}
        endless["self"] = endless
        received = [{**item, "extra": endless} for item in whole.model_received]
        self.assertEqual(probe.judge(replace(whole, model_received=received)).offered, needs.ALL)

    def test_evidence_may_be_text_blocks(self):
        whole = observe_platform(SimulatedPlatform(needs.ALL))
        for name in ("last_messages", "model_received", "refusal_received"):
            blocks = [{**item, "content": [{"type": "text", "text": item["content"]}]} for item in getattr(whole, name)]
            self.assertEqual(probe.judge(replace(whole, **{name: blocks})).offered, needs.ALL)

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
        self.assertEqual(probe.shape({"to": "bob@example.com", "items": [1, None], "a@example.com": 1}), {
            "to": "str", "items": ["int", "NoneType"], "[REDACTED_EMAIL]": "int",
        })


if __name__ == "__main__":
    unittest.main()
