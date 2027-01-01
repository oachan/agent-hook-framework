"""The portable logic on its own. This module imports nothing but the package and the standard library."""

import base64
import json
import struct
import subprocess
import sys
import time
import tracemalloc
import unittest
import zlib
from copy import deepcopy
from functools import partial
from pathlib import Path

SOURCE = Path(__file__).parents[1] / "packages" / "portable_hooks" / "src"
sys.path.insert(0, str(SOURCE))
# Bytes that read "/0912345678/" in Base64, where they start at a multiple of three.
PHONE = base64.b64decode("AAA/0912345678/AAAAA")


def chunk(name, data):
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


FILES = {
    "png": b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", bytes(13)) + chunk(b"IDAT", b"\0" + PHONE) + chunk(b"IEND", b""),
    "jpeg": b"\xff\xd8\xff\xc0\0\4\0\0\xff\xda\0\x08\1\0\0\0\0\0" + PHONE + b"\xff\xd9",
    "gif": b"GIF89a" + bytes(7) + b"!\xfe\x11\0\0" + PHONE + b"\0;",
    "wav": b"RIFF\0\0\0\0WAVEfmt \2\0\0\0\0\0data\x12\0\0\0\0\0\0" + PHONE,
    "webp": b"RIFF\0\0\0\0WEBPVP8 \x10\0\0\0\0" + PHONE,
    "pdf": b"%PDF-1.7\n%aa" + PHONE + b"\nxref\nstartxref\n28\n%%EOF\n",
    "ogg": b"OggS\0\2" + bytes(20) + b"\1\x11\0\0" + PHONE,
    "mp4": b"\0\0\0\x0cftypisom\0\0\0\x18mdat\0" + PHONE,
}
from portable_hooks import (  # noqa: E402
    NotSupported,
    check_tool_call,
    compose_prompt,
    context,
    needs,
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
            f"import sys; sys.path.insert(0, {str(SOURCE)!r}); import portable_hooks; "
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
        self.assertEqual(redact_content([block], *rule, from_model=True), [{**block, "input": {"id": "[REDACTED_REFERENCE]"}}])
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
        self.assertEqual(redact_content([signed], from_model=True), [signed])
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

    def test_replies_keep_what_the_provider_checks(self):
        signed = {"type": "thinking", "thinking": "bob@example.com", "signature": "s"}
        replies = partial(redact_content, from_model=True)
        self.assertEqual(replies([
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
        # Any kind of call and result, also those that are not known yet.
        rule = ([], {"reference": r"srv-\d+"})
        for call, answer, key in (
            ("server_tool_use", "advisor_tool_result", "tool_use_id"), ("tool_search_call", "tool_search_output", "call_id"),
            ("new_call", "new_output", "call_id"),
        ):
            pair = [{"type": call, "id": "srv-1", key: "srv-1"}, {"type": answer, key: "srv-1", "content": [{"type": "x", "id": "srv-1"}]}]
            self.assertEqual(replies(pair, *rule), pair)

    def test_who_wrote_a_message_decides_what_stays(self):
        mail, label = "bob@example.com", "[REDACTED_EMAIL]"
        block = {"type": "tool_result", "tool_use_id": mail, "id": mail, "signature": mail, "content": [{"type": "text", "text": mail}]}
        clean = [{"type": "text", "text": label}]
        hidden = {"type": "tool_result", "tool_use_id": label, "id": label, "signature": label, "content": clean}
        for message, expected in (
            ({"role": "assistant"}, {**block, "content": clean}),
            ({"type": "ai"}, {**block, "content": clean}),
            ({"role": "tool", "tool_call_id": "c"}, hidden),
            ({"role": "user"}, hidden),
        ):
            with self.subTest(message=message):
                self.assertEqual(redact_message({**message, "content": [block]})["content"], [expected])
        self.assertEqual(redact_content([block]), [hidden])
        # A tool can not pass its message off as a reply.
        for claim in (
            {"role": "assistant", "type": "tool"}, {"role": "assistant", "tool_call_id": "c"}, {"role": "assistant", "type": "human"},
        ):
            self.assertEqual(redact_message({**claim, "content": [block]})["content"], [hidden])
        kept = {"type": "non_standard", "value": {"type": "thinking", "thinking": mail, "signature": "s"}}
        self.assertEqual(redact_content([kept], from_model=True), [kept])
        # The ID that pairs a result with its call stays in the content too, but nowhere else.
        paired = {"role": "tool", "tool_call_id": mail, "content": [{**block, "by": mail}]}
        self.assertEqual(redact_message(paired)["content"][0]["tool_use_id"], mail)
        for field in ("by", "id", "signature"):
            self.assertEqual(redact_message(paired)["content"][0][field], label)
        for claim in ({"role": "user", "tool_call_id": mail}, {"type": "human", "tool_call_id": mail}):
            self.assertEqual(redact_message({**claim, "content": [block]})["content"], [hidden])
        self.assertEqual(redact_message(paired, call_ids=())["content"][0]["tool_use_id"], label)
        results = redact_message({"role": "user", "content": [block]}, call_ids={mail})["content"]
        self.assertEqual(results, [{**hidden, "tool_use_id": mail}])
        # Any other type is data.
        for kind in ("contact_0912345678", "a123456789"):
            self.assertIn("[REDACTED_", redact_content([{"type": kind}])[0]["type"])

    def test_replies_keep_provider_fields_at_any_depth(self):
        rule = ([], {"digits": r"\d+"})
        reply = [
            {"type": "tool_use", "id": "t1", "name": "f2", "caller": {"type": "code_execution", "tool_id": "s3"}, "input": {"id": "4"}},
            {"type": "text", "text": "5", "thought_signature": "AA/6", "extras": {"thoughtSignature": "7"}},
            {"type": "web_search_tool_result", "tool_use_id": "s8", "content": [{"type": "web_search_result", "encrypted_content": "9"}]},
        ]
        hidden = "[REDACTED_DIGITS]"
        self.assertEqual(redact_content(reply, *rule, from_model=True), [
            {**reply[0], "input": {"id": hidden}}, {**reply[1], "text": hidden}, reply[2],
        ])

    def test_nesting_costs_no_more_than_its_size(self):
        def text(value, **fields):
            return {"type": "text", "text": value, **fields}

        mail, levels = "bob@example.com", 60
        shapes = {
            "records": lambda inner: [text("a@b.co", child=inner), text("x")],
            "split records": lambda inner: [text("a@b", child=inner), text(".co x")],
            "blocks": lambda inner: [{"type": "tool_result", "content": [text("a@b.co", extras=inner), text("x")]}],
            "media": lambda inner: [{"type": "image", "image": {"type": "image", "image": inner}}, text("a@b.co"), text("x")],
            "provider": lambda inner: [{"type": "non_standard", "value": inner}, text("a@b.co"), text("x")],
        }
        for name, wrap in shapes.items():
            value = mail
            for _ in range(levels):
                value = wrap(value)
            written = json.dumps(value)
            for run in (
                lambda: redact(value), lambda: redact_content(value), lambda: redact_content(value, from_model=True),
                lambda: redact(written), lambda: redact_content(["a ", written]), lambda: redact(f"a {written}", (), {"own": "x"}),
                lambda: redact_content([written[:50], written[50:]]),
            ):
                with self.subTest(shape=name):
                    started = time.perf_counter()
                    run()
                    self.assertLess(time.perf_counter() - started, 1)
        logged = "".join(f"EMP-{number} " for number in range(20000))
        started = time.perf_counter()
        self.assertNotIn("EMP-", redact(f'log {{"m":"{logged}"}}', patterns={"emp": r"EMP-\d+"}))
        redact(f'log {{"m":"{logged} {logged.replace("EMP", "xEMP")}"}}', patterns={"emp": r"\bEMP-\d+"})
        self.assertLess(time.perf_counter() - started, 3)
        tokens = " ".join(f"TOK-{number:03}" + "a" * 5000 for number in range(25))
        written = f'log {{"m":"{tokens} {" ".join(map(str, range(40000)))}"}}'
        tracemalloc.start()
        try:
            self.assertNotIn("TOK-", redact(written, patterns={"token": r"TOK-\w+"}))
            self.assertLess(tracemalloc.get_traced_memory()[1], 100 * len(written))
        finally:
            tracemalloc.stop()
        for wrap in (lambda inner: json.dumps({"a": inner}), lambda inner: "a " + json.dumps([text("a@b.co"), text(inner)])):
            value = mail
            for _ in range(12):  # Each level about doubles the length, by its escapes.
                value = wrap(value)
            started = time.perf_counter()
            self.assertNotIn(mail, str(redact_content([value, "x"])))
            self.assertLess(time.perf_counter() - started, 3)

    def test_unusual_blocks_do_not_stop_the_agent(self):
        for value in (["pdf"], {"a": 1}, None, 5, True):
            for block in (
                {"type": "document", "source": {"type": value}}, {"type": value, "source": value, "content": value},
                *({"type": kind, kind: {"type": value, "url": value}, "data": value, "file_id": value, "tool_use_id": value}
                  for kind in ("image", "file", "audio", "tool_result", "tool_use")),
            ):
                for from_model in (False, True):
                    self.assertEqual(redact_content([block], from_model=from_model), [block])
        started = time.perf_counter()
        self.assertNotIn("@", redact("a@b.co1" * 10000))
        self.assertLess(time.perf_counter() - started, 5)

    def test_media_in_a_tool_result(self):
        mail, label, data = "bob@example.com", "[REDACTED_EMAIL]", base64.b64encode(FILES["png"]).decode()
        for block in (
            {"type": "image", "base64": data, "mime_type": "image/png"}, {"type": "image", "url": f"https://x.test/a.png?by={mail}"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}},
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": data}},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}, {"type": "file", "file": {"file_id": "file-0912345678-AbCdEfGh"}},
            {"type": "tool_result", "tool_use_id": "c", "content": [{"type": "image", "base64": data}]},
        ):
            with self.subTest(block=block):
                self.assertEqual(redact_content([block]), [block])
        wrapped = "\n".join([data[:64], data[64:]]) + "\n"
        for name, whole in FILES.items():
            with self.subTest(file=name):
                self.assertIn(b"/0912345678/", base64.b64encode(whole))
                for field in (base64.b64encode(whole).decode(), base64.urlsafe_b64encode(whole).decode().rstrip("=")):
                    self.assertEqual(redact_content([{"type": "file", "data": field}]), [{"type": "file", "data": field}])
                start = base64.b64encode(whole[:-3]).decode()  # Only a part of a file, or text after its first bytes.
                for field in (start, start[:16] + "-0912345678-report", start[:24] + "/0912345678/report"):
                    self.assertNotIn("0912345678", str(redact_content([{"type": "file", "data": field}])))
        encoded = {"type": "file", "source_type": "base64", "mime_type": "text/plain", "data": data}
        text = {"type": "file", "base64": base64.b64encode("全形\u3000空白，以及 👨\u200d👩".encode()).decode()}
        for block in ({"type": "image", "base64": wrapped}, encoded, text):
            self.assertEqual(redact_content([block]), [block])
        # Text in the place of bytes is checked, even without any punctuation.
        note = f"Customer Bob Lee phone 0912345678 please call back tomorrow {'and again ' * 5}"
        for block in (
            {"type": "file", "data": mail}, {"type": "image", "url": mail}, {"type": "file", "file": {"file_data": f"data:,{mail}"}},
            {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": note}},
            {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "0912345678-" * 8}},
            {"type": "file", "mime_type": "text/plain", "data": "0912345678-" * 8},
            {"type": "file", "data": note}, {"type": "file", "data": note.replace(" ", "\n")},
            {"type": "file", "data": "file-0912345678"}, {"type": "file", "file_id": "file-0912345678"},
            {"type": "file", "data": "0912345678-" * 6}, {"type": "file", "data": "0912345678-" * 8},
            {"type": "file", "data": "https://x.test/0912345678"}, {"type": "file", "url": "//server/0912345678/documents/report"},
            {"type": "file", "data": "//server/0912345678/documents/report"}, {"type": "audio", "url": "//server/0912345678/a/b"},
            {"type": "file", "data": "T2dnUwAC-0912345678-report"},
            {"type": "file", "data": "iVBORw0KGgowMDAwSUhEUnh4-0912345678-report"},
            {"type": "file", "data": "R0lGODlhAQABAAAAADs7-0912345678-report"},
            {"type": "file", "data": "iVBORw0KGgoAAAAASUVORK5CYII7-0912345678-report"},
            {"type": "file", "data": "_9j_2gAA-0912345678-report-to-Bob-xx_9k"},
            {"type": "file", "data": "UklGRhkAAABXRUJQ-0912345678-report-to-Bob-xx"},
            {"type": "file", "data": "JVBERi0xLjQg-0912345678-report-to-Bob-xxIHN0YXJ0eHJlZiAwICUlRU9G"},
            {"type": "file", "data": "AAAADGZ0eXBpc29tAAAAADs7-0912345678-report"},
            *({"type": "file", "data": base64.b64encode(whole + bytes(-len(whole) % 3)).decode() + "/0912345678/report"}
              for whole in FILES.values()),
            {"type": "file", "data": "R0lGODlh-0912345678-report"}, {"type": "file", "data": "/9j/0912345678/customers/list"},
            {"type": "image", "data": "reports_0912345678_quarterly_x"},
            {"type": "file", "url": f"data:text/plain;base64,{note}"},
        ):
            with self.subTest(block=block):
                changed = str(redact_content([block]))
                self.assertIn("[REDACTED_", changed)
                self.assertNotIn(mail, changed)
                self.assertNotIn("0912345678", changed)
        started = time.perf_counter()
        for value in ("a" * 64 + " " * 200000 + "!", ("a" * 64 + "\n") * 5000 + "!", "a" * 400000 + "!"):
            redact_content([{"type": "image", "data": value}])
        self.assertLess(time.perf_counter() - started, 5)

    def test_own_patterns_and_unsafe_settings(self):
        self.assertEqual(redact("EMP-123 bob@example.com", [], {"employee": r"EMP-\d+"}), "[REDACTED_EMPLOYEE] bob@example.com")
        for kinds, patterns in (
            (["emial"], {}), ([], {}), ("email", {}), ([], {"x": "("}), ([], {"x": "a*"}), ([], {"x": "REDACTED"}),
            ([], {"email": "a"}), ([], {"x": "EMAIL"}), ([], {"x": "SECOND", "second": "abc"}),
        ):
            with self.subTest(kinds=kinds, patterns=patterns), self.assertRaises(ValueError):
                redaction.check_settings(kinds, patterns)

    def test_data_after_an_escape_or_a_backslash_is_found(self):
        samples = {"probe@example.com": "EMAIL", "4111111111111111": "CREDIT_CARD", "A123456789": "TW_ID", "0912345678": "TW_MOBILE"}
        for sample, kind in samples.items():
            for before in ("\n", "\t", "\x1f", "\xa0", "\u200b", "信箱", "\U0001f600", "\\"):
                written = [
                    str({"value": before + sample}), str([(before + sample).encode()]), ascii(before + sample),
                    "text " + json.dumps(before + sample), "text " + json.dumps(str({"value": before + sample})),
                ]
                for text in written:
                    with self.subTest(text=text):
                        self.assertEqual(redact(text), text.replace(sample, f"[REDACTED_{kind}]"))
        self.assertEqual(redact(r"CORP\probe@example.com"), r"CORP\[REDACTED_EMAIL]")
        self.assertEqual(redact(r"CORP\u1234@example.com"), r"CORP\[REDACTED_EMAIL]")
        self.assertEqual(redact(r"CORP\xavier@example.com"), r"CORP\[REDACTED_EMAIL]")
        # This may be a line break, so its letter stays.
        self.assertEqual(redact(r"CORP\nancy@example.com"), r"CORP\n[REDACTED_EMAIL]")

    def test_plain_data_in_content_is_not_taken_for_a_provider_block(self):
        mail, label = "probe@example.com", "[REDACTED_EMAIL]"
        record = {"signature": {mail: mail}, "mail": mail, "id": mail, "call_id": [mail], "cache_control": {"by": mail}}
        hidden = {"signature": {label: label}, "mail": label, "id": label, "call_id": [label], "cache_control": {"by": label}}
        for block, expected in (
            ({"type": "json", "content": [record]}, {"type": "json", "content": [hidden]}),
            ({"type": "customer", **record}, {"type": "customer", **hidden}),
            (record, hidden),
            *(({"type": kind, **record}, {"type": kind, **hidden}) for kind in ("phone_call", "input_form", "document")),
            ({"type": "document", "extras": {"id": mail}}, {"type": "document", "extras": {"id": label}}),
            ({"type": "document", "content": [{"type": "phone_call", **record}]},
             {"type": "document", "content": [{"type": "phone_call", **hidden}]}),
            ({"type": {mail: mail}}, {"type": {label: label}}),
            ({"type": "tool_result", "tool_use_id": mail, "content": [record]},
             {"type": "tool_result", "tool_use_id": label, "content": [hidden]}),
            ({"type": "document", "content": [{"type": "text", "id": mail, "signature": "contact:0912345678:xxxxxxxxxxxxxxxx"}]},
             {"type": "document", "content": [
                 {"type": "text", "id": label, "signature": "contact:[REDACTED_TW_MOBILE]:xxxxxxxxxxxxxxxx"}]}),
            ({"type": "tool_call", "name": {mail: mail}}, {"type": "tool_call", "name": {label: label}}),
            *(({"type": kind, "name": mail, kind: mail}, {"type": kind, "name": label, kind: label})
              for kind in ("tool_use", "reasoning", "thinking", "function_call_output")),
            ({"type": "text", "text": "a", "signature": mail}, {"type": "text", "text": "a", "signature": label}),
            ({"type": "text", "text": "a", "extras": {"signature": {mail: 1}}},
             {"type": "text", "text": "a", "extras": {"signature": {label: 1}}}),
            ({"type": "file", "data": "eA==", "by": record}, {"type": "file", "data": "eA==", "by": hidden}),
        ):
            with self.subTest(block=block):
                self.assertEqual(redaction.redact_content([block]), [expected])

    def test_split_text_is_found_in_every_form(self):
        label = "[REDACTED_EMAIL]"
        for fields in ({"type": "input_text"}, {"type": "output_text"}, {}):
            split = [{**fields, "text": "bob@"}, {**fields, "text": "example.com"}]
            self.assertEqual(redaction.redact_content(split), [{**fields, "text": label}])
        inner = json.dumps([{"type": "text", "text": "bob@"}, {"type": "text", "text": "example.com"}])
        for blocks in (["result: ", inner], [inner, " end"], ["a ", inner, " end"]):
            found = redaction.redact_content(blocks)
            self.assertEqual(json.loads(found[blocks.index(inner)]), [{"type": "text", "text": text} for text in (label, "")])
        separate = [{"type": "text", "text": text} for text in ("bob@example.com", "paid 300", "amy@example.com", "paid 0912", "345678")]
        self.assertEqual([item["text"] for item in redact(separate)], [label, f"paid {label}", "", "paid [REDACTED_TW_MOBILE]", ""])
        self.assertEqual(redact("bob@example.com0912345678"), f"{label}[REDACTED_TW_MOBILE]")
        # Records keep their other fields.
        rows = [{"type": "text", "text": text, "row": row} for row, text in enumerate(("a probe@", "example.com b"))]
        hidden = [{**rows[0], "text": f"a {label}"}, {**rows[1], "text": " b"}]
        self.assertEqual(redact(rows), hidden)
        self.assertEqual(json.loads(redact(f"prefix {json.dumps(rows)}")[7:]), hidden)
        # Records in plain data stay separate, whatever they look like.
        for fields in ({}, {"type": "output_text"}, {"n": 1}):
            comments = [{**fields, "text": text} for text in ("bob@example.com", "paid 300", "amy@example.com")]
            hidden = [{**fields, "text": text} for text in (label, "paid 300", label)]
            self.assertEqual(redact({"comments": comments}), {"comments": hidden})
            self.assertEqual(json.loads(redaction.redact_content(["a ", json.dumps(comments)])[1]), hidden)
        data = json.dumps({"r": [{"type": "text", "text": "bob@"}, {"type": "text", "text": "example.com"}], "keep": "data"})
        self.assertEqual(redaction.redact_content(["a ", data])[1], redact(data))

    def test_json_beside_other_text_may_be_nested_deeply(self):
        deep = '{"a":' * 600 + "4111111111111111" + "}" * 600
        self.assertNotIn("4111111111111111", str(redaction.redact_content([deep, "x"])))
        text = "bob@example.com"
        for _ in range(10):
            text = json.dumps([{"type": "text", "text": text}, {"type": "text", "text": "x"}])
        started = time.perf_counter()
        self.assertNotIn("bob@example.com", str(redaction.redact_content([text, "x"])))
        self.assertLess(time.perf_counter() - started, 5)

    def test_merging_blocks_loses_no_entry(self):
        first, second, label = "probe@example.com", "other@example.com", "[REDACTED_EMAIL]"

        def text(value, **fields):
            return {"type": "text", "text": value, **fields}

        [merged] = redaction.redact_content([
            text("bob@exa", **{first: 1, "extras": {first: 1}}), text("mple.com", **{second: 2, "extras": {second: 2}}),
        ])
        self.assertEqual(merged, text(label, **{label: 1, f"{label}#2": 2, "extras": {label: 1, f"{label}#2": 2}}))
        [merged] = redaction.redact_content([text("bob@exa", **{first: 1}), text("mple.com", **{second: None})])
        self.assertEqual(merged, text(label, **{label: 1, f"{label}#2": None}))
        data = {first: 1, second: 2, "list": [{first: second, "n": {second: 3, first: 4}}], "a": "{"}
        for around in (["prefix "], ["prefix ", " suffix"], [json.dumps(data)]):
            blocks = redaction.redact_content([text(around[0]), text(json.dumps(data)), *map(text, around[1:])])
            self.assertEqual(json.loads(blocks[1]["text"]), redact(data))
            self.assertEqual(redact(data)["list"][0]["n"], {label: 3, f"{label}#2": 4})
        # A card number that one block shows is hidden, also when the text goes on. Equal keys are kept.
        for blocks, expected in (
            (['prefix {"n":4111111111111111', '2,"keep":1}'], {"n": "[REDACTED_CREDIT_CARD]", "keep": 1}),
            (['prefix {"4111111111111111', '2":1,"4111111111111111', '3":2}'],
             {"[REDACTED_CREDIT_CARD]2": 1, "[REDACTED_CREDIT_CARD]3": 2}),
            (['{"m":"tel', '0912345678"}'], {"m": "tel[REDACTED_TW_MOBILE]"}),
            (['"', "\\u4e", '2dbob@example.com"'], "\u4e2d[REDACTED_EMAIL]"),
            (['"tel', '0912345678"'], "tel[REDACTED_TW_MOBILE]"),
            (['{"id":1', '0912345678}'], {"id": "[REDACTED_TW_MOBILE]"}),
            (['prefix {"a":1,"a":2,"b":"probe@example.com"}'], {"a": 1, "a#2": 2, "b": label}),
            (["[" * 180 + "!" + '{"mail":"probe\\u0040example.com","n":4111111111111111}'], {"mail": label, "n": "[REDACTED_CREDIT_CARD]"}),
        ):
            joined = "".join(block if isinstance(block, str) else block["text"] for block in redaction.redact_content(blocks))
            self.assertEqual(json.loads(joined if joined[0] == '"' else joined[joined.index("{"):]), expected)
        written = 'log {"m":"\\u738bbob@example.com","\\nbob@example.com":1}'
        for cut in range(len(written) + 1):  # Also inside an escape.
            blocks = redaction.redact_content([written[:cut], written[cut:]])
            joined = "".join(block if isinstance(block, str) else block["text"] for block in blocks)
            self.assertEqual(json.loads(joined[4:]), {"m": "\u738b" + label, "\n" + label: 1}, cut)
        self.assertEqual(redact('prefix {"a":1,"a":2}'), 'prefix {"a":1,"a":2}')
        # JSON in text stays valid, and keeps every entry, wherever the text is split.
        for written in (json.dumps(data), json.dumps(data, indent=1), json.dumps([data, data]), '{"n":4111111111111111.5,"keep":1}'):
            expected, whole = redact(json.loads(written)), f"prefix [ {written} suffix"
            for cut in range(len(whole) + 1):
                blocks = redaction.redact_content([whole[:cut], whole[cut:]])
                joined = "".join(block if isinstance(block, str) else block["text"] for block in blocks)
                self.assertEqual((joined[:9], joined[-7:]), ("prefix [ ", " suffix"))
                self.assertEqual(json.loads(joined[9:-7]), expected, cut)
        self.assertEqual(redact('{"a": [ {"a": ' * 3), '{"a": [ {"a": ' * 3)
        # Own patterns leave JSON valid too, unless a match goes beyond one string or number.
        for pattern, written, expected in (
            (r"\d+", '{"x":1.234}', {"x": "[REDACTED_OWN].[REDACTED_OWN]"}), (r"\d+", '{"x":"\\u0041"}', {"x": "A"}),
            (r"\d+\.\d+", '{"x":1.0}', {"x": "[REDACTED_OWN]"}),
            (r"\d+", '{"x":"\\u00417"}', {"x": "A[REDACTED_OWN]"}), (r"\d+", '{"x":"{\\"y\\":\\"\\\\u0041\\"}"}', {"x": '{"y":"\\u0041"}'}),
            ('"secret"', '{"x":"secret"}', {"x": "[REDACTED_OWN]"}), (r'(?<="x":)\w+', '{"x":12,"y":12}', {"x": "[REDACTED_OWN]", "y": 12}),
            (r'(?<="x":")\w+', '{"x":"ab","y":"ab"}', {"x": "[REDACTED_OWN]", "y": "ab"}), ("null", '{"x":null}', {"x": "[REDACTED_OWN]"}),
        ):
            with self.subTest(pattern=pattern, written=written):
                self.assertEqual(json.loads(redact(f"prefix {written}", (), {"own": pattern})[7:]), expected)
        # Equal keys in one object are all kept too.
        repeated = '{"probe@example.com": 1, "probe@example.com": 2}'
        self.assertEqual(redaction.redact_content(["a ", repeated])[1], redact(repeated))

    def test_keys_of_content_blocks_are_covered_too(self):
        mail = "bob@example.com"
        block = {"type": "text", "text": mail, mail: "ok", "amy@example.com": mail, "extras": {mail: mail, "id": mail}}
        self.assertEqual(redaction.redact_content([block]), [{
            "type": "text", "text": "[REDACTED_EMAIL]", "[REDACTED_EMAIL]": "ok", "[REDACTED_EMAIL]#2": "[REDACTED_EMAIL]",
            "extras": {"[REDACTED_EMAIL]": "[REDACTED_EMAIL]", "id": "[REDACTED_EMAIL]"},
        }])
        # A custom pattern does not rename the fields that a provider needs.
        plain = [{"type": "text", "text": "a"}]
        self.assertEqual(redaction.redact_content(plain, (), {"word": "text"}), plain)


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

    def test_results_without_one_certain_call_are_kept(self):
        def chosen(calls, results, **settings):
            messages = [{"role": "assistant", "content": "", "tool_calls": [{"id": i, "name": n, "args": {}} for i, n in calls]}]
            messages += [{"role": "tool", "content": "x", "tool_call_id": i} for i in results]
            return results_to_clear(messages, trigger_tokens=0, keep=0, **settings)

        self.assertEqual(chosen([("a", "find"), ("b", "find")], ["a", "b"]), [1, 2])
        for missing in (None, "", " ", 0, []):
            with self.subTest(id=missing):
                self.assertEqual(chosen([(missing, "find"), ("b", "find")], [missing, "b"]), [2])
        self.assertEqual(chosen([("a", "find"), ("b", "find")], ["a", "a", "b"]), [3])
        self.assertEqual(chosen([("a", "find"), ("a", "log"), ("b", "find")], ["a", "b"], exclude=["log"]), [2])
        self.assertEqual(chosen([("a", None), ("b", "find")], ["a", "b"]), [2])
        # The newest result makes the older one uncertain, even though only the older one could be cleared.
        messages = conversation(1)
        messages.append(dict(messages[-1]))
        self.assertEqual(results_to_clear(messages, trigger_tokens=0, keep=1), [])

    def test_the_type_of_a_block_decides_what_counts(self):
        def size(content):
            return context.estimate_tokens([{"role": "tool", "content": content}])

        long, image = "z" * 4000, {"type": "image", "base64": "z" * 4000}
        for kind in ("image", "image_url", "input_image", "audio", "file", "input_file", "media", "reasoning", "thinking", "tool_use"):
            with self.subTest(kind=kind):
                self.assertEqual(size([{"type": kind, "text": long, "data": long}]), 0)
        for block in (
            {"type": "document", "source": {"type": "base64", "data": long}},
            {"type": "document", "source": {"type": "content", "content": [image]}},
            {"type": "document", "source": {"type": []}},
            {"type": "non_standard", "value": image}, {"type": "text-plain", "base64": long},
        ):
            self.assertEqual(size([block]), 0)
        self.assertLess(size([{"type": "tool_result", "tool_use_id": "c", "content": [image]}]), 100)
        for block in (
            {"type": "text", "text": long}, {"type": "output_text", "text": long}, {"text": long}, long,
            {"type": "json", "json": {"k": long}}, {"type": "json", "text": "x", "json": {"k": long}}, {"k": long},
            {"text": "x", "data": {"k": long}}, {"type": "json", "json": [{"type": "file", "name": long}]},
            {"type": "json", "text": "x", "content": [{"type": "file", "name": long}]},
            {"type": "document", "source": {"type": "text", "data": long}}, {"type": "text-plain", "text": long},
            {"type": "document", "title": long, "source": {"type": "url", "url": long}},
            {"type": "tool_result", "tool_use_id": "c", "content": [{"type": "text", "text": long}, image]},
            {"type": "server_tool_use", "id": "c", "name": "search", "input": {"q": long}},
        ):
            with self.subTest(block=str(block)[:60]):
                self.assertTrue(1000 <= size([block]) <= 1050, size([block]))
        self.assertGreater(size({"k": long}), 1000)
        self.assertEqual(size([{"type": "text", "text": "z" * 40, "cache_control": {"type": "ephemeral"}}]), 10)
        self.assertGreater(size([{("a", 1): long}]), 1000)  # JSON does not allow this key.
        self.assertEqual(size(None), 0)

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
        self.assertIsNone(check_tool_call("pay", {**good, "amount": 1}, rules))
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

    Like a real one, it ignores a hook that does more, without an error.
    """

    def __init__(self, allowed):
        self.allowed = allowed

    def model(self, event, hook):
        patch = hook(deepcopy(event) if needs.READ_HISTORY in self.allowed else {**event, "messages": event["messages"][-1:]})
        return {**event, **patch} if needs.MODIFY_MESSAGES in self.allowed else event

    def call(self, tool, arguments, before, after):
        """Return what the tool received, or None when it did not run, and the result for the model."""
        patch = before({"tool": tool.__name__, "arguments": deepcopy(arguments)}) or {}
        if "deny" in patch and needs.REFUSE_CALL in self.allowed:
            return None, patch["deny"]
        result = tool(**arguments)
        return arguments, after(deepcopy(result)) if needs.MODIFY_RESULT in self.allowed else result


class PlatformPermissions(unittest.TestCase):
    READS = frozenset(need for need in needs.ALL if need.endswith(":read"))
    CAPABILITIES = {
        "redaction": needs.REDACTION, "clearing": needs.CLEARING, "rules": needs.TOOL_RULES,
        "prompt": prompt_needs([{"text": "a", "tool": "pay", "model": "m"}]), "skills": needs.SKILLS,
    }

    def run_hooks(self, allowed):
        """Run redaction and tool rules on a platform. Return the model's messages, and each call with its result."""
        platform = SimulatedPlatform(allowed)

        def pay(amount):
            return {"paid": amount, "receipt": "bob@example.com"}

        def before(event):
            reason = check_tool_call(event["tool"], event["arguments"], [{"tool": "pay", "argument": "amount", "max": 100}])
            return {"deny": reason} if reason else None

        event = {"messages": [{"role": "user", "content": "amy@example.com"}, {"role": "user", "content": "0912345678"}]}
        received = platform.model(event, lambda shown: {
            "messages": [{**message, **redact_message(message)} for message in shown["messages"]],
        })
        return received["messages"], [platform.call(pay, {"amount": amount}, before, redact) for amount in (1, 500)]

    def test_a_platform_that_allows_everything(self):
        messages, [allowed, refused] = self.run_hooks(needs.ALL)
        self.assertEqual([message["content"] for message in messages], ["[REDACTED_EMAIL]", "[REDACTED_TW_MOBILE]"])
        self.assertEqual(allowed, ({"amount": 1}, {"paid": 1, "receipt": "[REDACTED_EMAIL]"}))
        self.assertIsNone(refused[0])

    def test_a_platform_that_only_shows_ignores_the_hooks_so_they_must_not_be_enabled(self):
        messages, calls = self.run_hooks(self.READS)
        self.assertEqual([message["content"] for message in messages], ["amy@example.com", "0912345678"])
        self.assertEqual([arguments for arguments, _ in calls], [{"amount": 1}, {"amount": 500}])
        self.assertIn("bob@example.com", str(calls))
        for name, required in self.CAPABILITIES.items():
            with self.subTest(name=name), self.assertRaisesRegex(NotSupported, name):
                require(name, required, self.READS)
        require("audit", {needs.READ_CALL, needs.READ_RESULT}, self.READS)

    def test_a_platform_that_shows_only_the_newest_message_cannot_protect_older_ones(self):
        messages, _ = self.run_hooks(needs.ALL - {needs.READ_HISTORY})
        self.assertNotIn("amy@example.com", str(messages[-1:]))
        self.assertNotEqual([message["content"] for message in messages], ["[REDACTED_EMAIL]", "[REDACTED_TW_MOBILE]"])

    def test_what_each_capability_needs(self):
        self.assertEqual(self.CAPABILITIES, {
            "redaction": {
                "before_model.history:read", "before_model.messages:modify", "after_tool.result:read", "after_tool.result:modify",
            },
            "clearing": {"before_model.history:read", "before_model.messages:modify"},
            "rules": {"before_tool.call:read", "before_tool.call:refuse"},
            "prompt": {"before_model.system_prompt:modify", "before_model.tools:read", "before_model.model:read"},
            "skills": {"before_model.system_prompt:modify", "before_model.tools:read", "agent.tools:register"},
        })
        self.assertIn(needs.READ_HISTORY, prompt_needs([{"text": "a", "after_tool_results": 1}]))

    def test_each_missing_or_unconfirmed_permission_stops_what_needs_it(self):
        # What is not confirmed is left out of the list, so it counts as missing.
        for name, required in self.CAPABILITIES.items():
            require(name, required, needs.ALL)
            for need in needs.ALL:
                with self.subTest(name=name, need=need):
                    if need in required:
                        with self.assertRaisesRegex(NotSupported, need):
                            require(name, required, needs.ALL - {need})
                    else:
                        require(name, required, needs.ALL - {need})

    def test_a_misspelled_permission_is_an_error(self):
        for required, offered in (({"before_tool.cal:refuse"}, needs.ALL), ({needs.READ_CALL}, {"before_tool.cal:read"})):
            with self.assertRaises(ValueError):
                require("typo", required, offered)

    def test_a_prompt_needs_only_what_its_conditions_use(self):
        self.assertEqual(prompt_needs([{"text": "a"}]), {needs.MODIFY_PROMPT})
        self.assertEqual(prompt_needs([{"text": "a", "tool": "x"}]), {needs.MODIFY_PROMPT, needs.READ_TOOLS})


if __name__ == "__main__":
    unittest.main()
