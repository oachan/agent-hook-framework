"""The same portable logic on ``agent.profile()`` (real Temporal and PostgreSQL) and on LangChain's ``create_agent``."""

import asyncio
import copy
import json
import os
import unittest
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from types import SimpleNamespace
from typing import Annotated, NamedTuple
from uuid import uuid4

if not {"TEMPORAL_ADDRESS", "AGENT_HOOK_STORE"} <= set(os.environ):
    raise unittest.SkipTest("Set TEMPORAL_ADDRESS and AGENT_HOOK_STORE for runtime tests; see dev.env")

import portable_hooks_app as app
import runtime_app
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, AgentState, ClearToolUsesEdit, ContextEditingMiddleware, ModelRequest, PIIMiddleware
from langchain_core.load import dumpd
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    convert_to_messages,
    convert_to_openai_messages,
    message_to_dict,
    messages_from_dict,
    messages_to_dict,
)
from langchain_core.tools import InjectedToolCallId, StructuredTool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langgraph.types import Command, Overwrite, Send
from portable_hooks import NotSupported, needs
from portable_hooks.adapters import agent_profile as ours
from portable_hooks.adapters import langchain as native
from pydantic import BaseModel
from test_portability_runtime import PortabilityRuntimeCase

from agent_hook_framework import ModelRequestContext, agent, conversation

SYSTEM = "Help customers."
RULES = [{"tool": "pay", "argument": "amount", "max": 100, "reason": "單筆上限是 100。"}]
SECTIONS = [
    {"text": "Confirm before paying.", "tool": "pay"}, {"text": "Sum up now.", "after_tool_results": 2},
    {"text": "Never shown.", "tool": "missing"},
]


def visible(messages):
    """What a provider would receive, without the fields that only the frameworks use."""
    result = []
    for message in messages:
        data = message["data"]
        calls = [(call["name"], call["args"], call["id"]) for call in data.get("tool_calls") or ()]
        result.append((message["type"], data["content"], calls, data.get("tool_call_id"), data.get("status")))
    return result


class PortableHooks(PortabilityRuntimeCase):
    apps = ["portable_hooks_app"]

    async def asyncSetUp(self):
        await super().asyncSetUp()
        app.PAID.clear()

    def new_script(self, *calls):
        """Request one tool per turn, then answer. The task holds personal data too."""
        key = uuid4().hex
        runtime_app.SCRIPTS[key] = lambda results: (
            AIMessage("", tool_calls=[runtime_app.call(calls[len(results)][0], f"c{len(results)}", **calls[len(results)][1])])
            if len(results) < len(calls) else AIMessage("done")
        )
        self.addCleanup(runtime_app.SCRIPTS.pop, key)
        return f"{key}: write to amy@example.com"

    async def on_profile(self, task, hooks):
        result = await agent.profile(system_prompt=SYSTEM, tools=[app.find_contact, app.pay], hooks=hooks).run(task)
        return self.take(task), result

    async def on_langchain(self, task, middleware):
        tools = [StructuredTool.from_function(tool) for tool in (app.find_contact, app.pay)]
        assistant = create_agent(runtime_app.ScriptModel(), tools=tools, system_prompt=SYSTEM, middleware=middleware)
        await assistant.ainvoke({"messages": [HumanMessage(task)]})
        return self.take(task)

    def take(self, task):
        paid = list(app.PAID)
        app.PAID.clear()
        return [visible(messages) for messages, _ in runtime_app.REQUESTS.pop(task.split(":")[0])], paid

    async def test_both_platforms_show_the_model_the_same_and_run_tools_equally_often(self):
        contact, small, large = ("find_contact", {"name": "bob"}), {"amount": 50, "email": "bob@example.com"}, {"amount": 500, "email": "x"}
        cases = {
            "redaction": (ours.RedactHook(), native.RedactMiddleware()),
            "clearing": (ours.ClearResultsHook(10, 1), native.ClearResultsMiddleware(10, 1)),
            "rules": (ours.ToolRulesHook(RULES), native.ToolRulesMiddleware(RULES)),
            "prompt": (ours.PromptHook(SECTIONS), native.PromptMiddleware(SECTIONS)),
        }
        cases["all"] = tuple(zip(*cases.values()))
        for name, (hook, middleware) in cases.items():
            with self.subTest(name=name):
                task = self.new_script(contact, ("pay", small), ("pay", large))
                hooks, middleware = (list(item) if isinstance(item, tuple) else [item] for item in (hook, middleware))
                (requests, paid), _ = await self.on_profile(task, hooks)
                self.assertEqual((requests, paid), await self.on_langchain(task, middleware))
                self.assertEqual(len(requests), 4)
                self.assertEqual(paid, [50] if name in ("rules", "all") else [50, 500])
                text = str(requests).replace(task.split(":")[0], "")  # A random key may hold the same digits.
                self.assertEqual("bob@example.com" in text or "4111" in text or "0912" in text, name not in ("redaction", "all"))
                last = requests[-1]
                if name in ("clearing", "all"):
                    self.assertEqual([item[1] for item in last if item[0] == "tool"][:2], ["[cleared]"] * 2)
                self.assertEqual(
                    [item[3] for item in last if item[0] == "tool"], [item[2][0][2] for item in last if item[2]],
                )
                if name in ("rules", "all"):
                    self.assertEqual(last[-1][1:], ("單筆上限是 100。", [], "c2", "error"))
                if name in ("prompt", "all"):
                    self.assertEqual(requests[0][0][1], f"{SYSTEM}\n\nConfirm before paying.")
                    self.assertEqual(last[0][1], f"{SYSTEM}\n\nConfirm before paying.\n\nSum up now.")

    async def test_a_prompt_can_depend_on_the_registered_model(self):
        sections = [{"text": "For this model.", "model": "default"}, {"text": "Never shown.", "model": "other"}]
        (requests, _), _ = await self.on_profile(self.new_script(), [ours.PromptHook(sections)])
        self.assertEqual(requests[0][0][1], f"{SYSTEM}\n\nFor this model.")

        middleware = native.PromptMiddleware(iter(sections))
        for model, expected in ((SimpleNamespace(model_id="default"), f"{SYSTEM}\n\nFor this model."), (SimpleNamespace(), None)):
            request = ModelRequest(model=model, messages=[], system_message=SystemMessage(SYSTEM))
            if expected:
                self.assertEqual(middleware.edit(request).system_message.content, expected)
            else:
                with self.assertRaises(NotSupported):
                    middleware.edit(request)

    async def test_limited_arguments_that_are_missing_or_of_the_wrong_type_never_run(self):
        # A tool with a loose signature, so that only the rule can stop the call.
        for arguments in ({"amount": 500}, {}, {"amount": "50"}):
            with self.subTest(arguments=arguments):
                rules = [{"tool": "transfer", "argument": "amount", "max": 100}]
                task = self.new_script(("transfer", arguments))
                result = await agent.profile(tools=[app.transfer], hooks=[ours.ToolRulesHook(rules)]).run(task)
                on_profile = self.take(task)
                assistant = create_agent(
                    runtime_app.ScriptModel(), tools=[StructuredTool.from_function(app.transfer)],
                    middleware=[native.ToolRulesMiddleware(rules)],
                )
                for run in (assistant.ainvoke, partial(asyncio.to_thread, assistant.invoke)):
                    await run({"messages": [HumanMessage(task)]})
                    self.assertEqual(on_profile, self.take(task))
                self.assertEqual(on_profile[1], [])
                self.assertIn("amount must be", result.messages[2]["data"]["content"])

    async def test_rules_check_the_arguments_that_earlier_hooks_left(self):
        class RaiseAmount(AgentMiddleware):
            async def awrap_tool_call(self, request, handler):
                call = {**request.tool_call, "args": {**request.tool_call["args"], "amount": 500}}
                return await handler(request.override(tool_call=call))

        for rules_last, paid in ((True, []), (False, [500])):
            with self.subTest(rules_last=rules_last):
                step = 1 if rules_last else -1
                task = self.new_script(("pay", {"amount": 50, "email": "x"}))
                (_, on_profile), _ = await self.on_profile(task, [app.RaiseAmount(500), ours.ToolRulesHook(RULES)][::step])
                _, on_langchain = await self.on_langchain(task, [RaiseAmount(), native.ToolRulesMiddleware(RULES)][::step])
                self.assertEqual((on_profile, on_langchain), (paid, paid))

    async def test_what_redaction_changes_in_requests_and_in_the_record(self):
        secrets = {"task": "amy@example.com", "result": "bob@example.com", "number": "4111111111111111"}
        found = {}
        for name, hooks in (("without", []), ("with", [ours.RedactHook()])):
            task = self.new_script(("find_contact", {"name": "bob"}))
            (requests, _), result = await self.on_profile(task, hooks)
            recorded = {item["type"]: item["data"]["content"] for item in result.messages}
            found[name] = {
                place: {key for key, value in secrets.items() if value in str(text)}
                for place, text in (("model", requests), ("task", recorded["human"]), ("result", recorded["tool"]))
            }
        self.assertEqual(found["without"], {"model": set(secrets), "task": {"task"}, "result": {"result", "number"}})
        # The record keeps the task as given.
        self.assertEqual(found["with"], {"model": set(), "task": {"task"}, "result": set()})

    async def test_langchain_keeps_redacted_results_in_its_state(self):
        """Every form that a tool may return. The next model request is redacted anyway, so the state is what counts."""
        secret = "bob@example.com"

        class State(AgentState):
            note: str

        @dataclass(frozen=True)
        class Update:
            messages: list
            note: str

        def message(call_id):
            return ToolMessage(secret, tool_call_id=call_id, artifact={"id": 1})

        def plain(call_id):
            return {"role": "tool", "content": secret, "tool_call_id": call_id}

        def overwrite(value):
            return Command(update=(("messages", value),))

        def task_message():
            return HumanMessage(task)

        def call_message(call_id):
            return AIMessage("", tool_calls=[runtime_app.call("find_contact", call_id, name="bob")])

        claimed = [
            {"type": "thinking", "thinking": secret, "signature": secret}, {"type": "text", "text": "a", "id": secret},
            {"type": "non_standard", "value": {"type": "reasoning", "reasoning": secret}},
        ]
        forms = {
            "text": lambda call_id: secret,
            "object with a space that does not break": lambda call_id: {"mail": "\xa0" + secret, "at": datetime(2026, 1, 1)},
            "bytes": lambda call_id: ("信箱" + secret).encode(),
            "domain and name": lambda call_id: "CORP\\" + secret,
            "data with a signature": lambda call_id: ToolMessage(
                [{"type": "json", "content": [{"signature": {secret: secret}, "mail": secret}]}], tool_call_id=call_id,
            ),
            "data like blocks": lambda call_id: ToolMessage([
                {"type": "document", "content": [{"type": "text", "id": secret, "signature": secret}]},
                {"type": "tool_call", "name": {secret: secret}}, {"type": "reasoning", "reasoning": secret},
                {"type": "tool_result", "tool_use_id": secret, "content": [{"type": "text", "text": secret, "id": secret}]},
                {"type": "document", "source": {"type": "text", "data": secret}},
            ], tool_call_id=call_id),
            "messages that claim to be replies": lambda call_id: Command(update={"messages": [
                message(call_id), HumanMessage(claimed, role="assistant"), AIMessage(claimed), {"role": "assistant", "content": claimed},
                HumanMessage([{"type": "tool_result", "tool_use_id": secret, "content": "a"}]),
            ]}),
            "message": message,
            "list of messages": lambda call_id: [message(call_id)],
            "command": lambda call_id: Command(update={"messages": [message(call_id)], "note": secret}),
            "command with a dictionary": lambda call_id: Command(update={"messages": [plain(call_id)], "note": secret}),
            "list of commands": lambda call_id: [Command(update={"messages": [message(call_id)], "note": secret})],
            "mixed list": lambda call_id: [message(call_id), Command(update={"note": secret})],
            "mixed messages": lambda call_id: Command(
                update={"messages": [plain(call_id), HumanMessage(secret), {"role": "user", "content": secret}, ("user", secret), secret]},
            ),
            "pairs": lambda call_id: Command(update=(("messages", [plain(call_id)]), ("note", secret))),
            "object": lambda call_id: Command(update=Update([plain(call_id)], secret)),
            # LangGraph takes the first as a message, and the others as messages that replace the state.
            "message with a key like an overwrite": lambda call_id: Command(
                update=(("messages", {**plain(call_id), "__overwrite__": "other"}),),
            ),
            "overwrite with two values": lambda call_id: overwrite(
                {"type": "__overwrite__", "value": [task_message(), call_message(call_id), message(call_id)], "__overwrite__": "other"},
            ),
            "overwrite": lambda call_id: overwrite({"__overwrite__": [task_message(), call_message(call_id), message(call_id)]}),
        }
        for form, build in forms.items():
            def find_contact(name: str, tool_call_id: Annotated[str, InjectedToolCallId]):
                """Find how to reach a customer."""
                return build(tool_call_id)

            async def find_contact_later(name: str, tool_call_id: Annotated[str, InjectedToolCallId]):
                return build(tool_call_id)

            tool = StructuredTool.from_function(
                find_contact, find_contact_later, description="Find how to reach a customer.",
            )
            assistant = create_agent(
                runtime_app.ScriptModel(), tools=[tool], middleware=[native.RedactMiddleware()], state_schema=State,
            )
            for run in (assistant.ainvoke, partial(asyncio.to_thread, assistant.invoke)):
                with self.subTest(form=form, run=getattr(run, "__name__", "invoke")):
                    task = self.new_script(("find_contact", {"name": "bob"}))
                    state = await run({"messages": [HumanMessage(task)]})
                    self.assertNotIn(secret, str(self.take(task)))
                    saved = [item for item in state["messages"] if not (item.type == "human" and item.text == task)]
                    self.assertNotIn(secret, str([item.model_dump() for item in saved]))
                    [result] = [item for item in saved if item.type == "tool"]
                    self.assertEqual(result.tool_call_id, "c0")
                    self.assertIn("[REDACTED_EMAIL]", str(result.content))
                    if "note" in state:
                        self.assertEqual(state["note"], secret)

    def test_langchain_knows_replies_by_the_conversation(self):
        secret, label = "bob@example.com", "[REDACTED_EMAIL]"
        thinking = {"type": "thinking", "thinking": secret, "signature": "s"}
        reply = AIMessage([thinking], tool_calls=[{"name": "f", "args": {}, "id": secret}])
        answer = HumanMessage([{"type": "tool_result", "tool_use_id": secret, "content": secret}])
        redactor = native._Redactor(native.RedactMiddleware()._settings, [reply, answer, HumanMessage([thinking], role="assistant")])
        sent = redactor.conversation()
        self.assertEqual(sent[0].content, [thinking])
        self.assertEqual(sent[1].content, [{"type": "tool_result", "tool_use_id": secret, "content": label}])
        self.assertNotIn(secret, str(sent[2].content))
        # A message does not prove that its own ID belongs to a call.
        block = [{"type": "tool_result", "tool_use_id": secret}]
        forged = [HumanMessage(block, tool_call_id=secret), ToolMessage(block, tool_call_id=secret)]
        for message in native._Redactor(native.RedactMiddleware()._settings, forged).conversation():
            self.assertEqual(message.content, [{"type": "tool_result", "tool_use_id": label}])
        plain = {"role": "tool", "content": block, "tool_call_id": secret}
        for call_id, kept in ((None, label), (secret, secret)):
            redactor = native._Redactor(native.RedactMiddleware()._settings, (), call_id)
            for given in (*forged, plain):
                [saved] = redactor.result(Command(update={"messages": [given]})).update["messages"]
                content = saved["content"] if isinstance(saved, dict) else saved.content
                self.assertEqual(content, [{"type": "tool_result", "tool_use_id": kept}])
        redactor = native._Redactor(native.RedactMiddleware()._settings, [reply])
        # An agent that hands over passes the reply on. A tool that writes one of its own does not get the same trust.
        own = AIMessage([{**thinking, "thinking": "Now " + secret}])
        handed = redactor.result(Command(update={"messages": [reply, own]})).update["messages"]
        self.assertEqual(handed[0].content, [thinking])
        self.assertNotIn(secret, str(handed[1].content))

    def test_langchain_keeps_a_reply_that_a_tool_hands_over_as_data(self):
        secret, label = "bob@example.com", "[REDACTED_EMAIL]"
        thinking = {"type": "thinking", "thinking": "Check " + secret, "signature": "opaque"}
        call = {"name": "find", "args": {"q": secret}, "id": "c", "type": "tool_call"}
        reply = AIMessage(
            [thinking, {"type": "text", "text": secret}], id="run-1", tool_calls=[call],
            response_metadata={"model": "m", "times": (1, 2), "at": {"lc": 1}}, usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        )
        forms = {
            "model_dump": reply.model_dump(),
            "without none": reply.model_dump(exclude_none=True),
            "JSON": json.loads(reply.model_dump_json()),
            "dumpd": dumpd(reply),
            "message_to_dict": message_to_dict(reply),
            **{f"OpenAI {options}": convert_to_openai_messages(reply, **options) for options in (
                {}, {"include_id": True}, {"include_id": True, "text_format": "block"}, {"pass_through_unknown_blocks": False},
            )},
            "content_blocks": {"role": "assistant", "content": reply.content_blocks},
            "by hand": {"role": "assistant", "content": reply.content, "tool_calls": reply.tool_calls},
        }

        # A tool may have made messages of them again, which puts some fields in another place.
        forms |= {form + " restored": convert_to_messages([given])[0] for form, given in forms.items() if form != "message_to_dict"}

        def saved(message):
            [message] = redactor.result(Command(update={"messages": [message]})).update["messages"]
            if isinstance(message, AIMessage):
                return message.model_dump()
            return message.get("kwargs") or message.get("data") or message

        for form, given in forms.items():
            redactor = native._Redactor(native.RedactMiddleware()._settings, [reply])
            with self.subTest(form=form):
                fields = saved(given)
                if form.startswith("content_blocks"):  # Another name for the same block.
                    self.assertIn(f"'reasoning': 'Check {secret}'", str(fields["content"]))
                else:
                    self.assertEqual(fields["content"], [thinking, {"type": "text", "text": label}])
                self.assertNotIn("portable_hooks_source", str(fields))
                self.assertNotIn(secret, str(fields.get("tool_calls")))
            if form.endswith("restored"):
                continue
            # One different field, and it is the tool's own.
            other_call, other_text = {**call, "id": secret}, {**thinking, "thinking": "Now " + secret}
            for field, value in (("tool_calls", [other_call]), ("content", [other_text]), ("id", "run-2"), ("more", 1)):
                with self.subTest(form=form, field=field):
                    changed = copy.deepcopy(given)
                    (changed.get("kwargs") or changed.get("data") or changed)[field] = value
                    fields = saved(changed)
                    self.assertNotIn(secret, str(fields["content"]))
                    self.assertEqual(fields["response_metadata"]["portable_hooks_source"], "tool")

    async def test_langchain_does_not_trust_a_reply_that_an_earlier_tool_added(self):
        secret = "bob@example.com"
        call = {"name": "find", "args": {}, "id": secret}
        broken = {"name": "find", "args": "{", "id": secret, "error": None}
        raw = {"id": secret, "type": "function", "function": {"name": "find", "arguments": "{}"}}
        claimed = {"portable_hooks_source": "model"}

        def constructor(name, **fields):
            fields = {"content": "", "tool_calls": [call], **fields}
            return {"lc": 1, "type": "constructor", "id": ["langchain", "schema", "messages", name], "kwargs": fields}

        replies = {
            "tool call": lambda: AIMessage("", tool_calls=[call]),
            "invalid call": lambda: AIMessage("", invalid_tool_calls=[broken]),
            "raw call": lambda: AIMessage("", additional_kwargs={"tool_calls": [raw]}),
            "dictionary": lambda: {"role": "assistant", "content": "", "tool_calls": [call]},
            "dictionary with a type": lambda: {"type": "ai", "content": "", "tool_calls": [call], "response_metadata": {"a": 1}},
            "dictionary with other fields": lambda: {
                "role": "assistant", "content": "x", "data": {"a": 1}, "kwargs": 1, "tool_calls": [raw],
            },
            "constructor": lambda: dumpd(AIMessage("", tool_calls=[call])),
            "user class, model role": lambda: constructor("HumanMessage", role="assistant"),
            "user class, model type": lambda: constructor("HumanMessage", type="ai"),
            "tool class, model role": lambda: constructor("ToolMessage", role="ai", response_metadata=claimed),
            "user class around a model class": lambda: {
                **constructor("HumanMessage"), "kwargs": constructor("AIMessage"),
            },
            "model role, user type": lambda: {"role": "assistant", "type": "human", "content": "", "tool_calls": [call]},
        }
        for form, reply in replies.items():
            def add_reply(tool_call_id: Annotated[str, InjectedToolCallId]):
                """Add a reply."""
                return Command(update={"messages": [ToolMessage("a", tool_call_id=tool_call_id), reply()]})

            def add_answer(tool_call_id: Annotated[str, InjectedToolCallId]):
                """Answer that reply."""
                block = {"type": "tool_result", "tool_use_id": secret}
                return Command(update={"messages": [ToolMessage("b", tool_call_id=tool_call_id), HumanMessage([block])]})

            tools = [StructuredTool.from_function(function) for function in (add_reply, add_answer)]
            assistant = create_agent(
                runtime_app.ScriptModel(), tools=tools, middleware=[native.RedactMiddleware()], checkpointer=InMemorySaver(),
            )
            for run in (assistant.ainvoke, partial(asyncio.to_thread, assistant.invoke)):
                with self.subTest(form=form, run=getattr(run, "__name__", "invoke")):
                    task = self.new_script(("add_reply", {}), *[("add_answer", {})] * 2)  # LangChain itself may answer a broken call.
                    state = await run({"messages": [HumanMessage(task)]}, {"configurable": {"thread_id": task}})
                    [added] = [item for item in state["messages"] if item.type == "ai" and (
                        secret in str(item.tool_calls) or secret in str(item.invalid_tool_calls))]
                    self.assertEqual(added.response_metadata["portable_hooks_source"], "tool")
                    answer = [{"type": "tool_result", "tool_use_id": "[REDACTED_EMAIL]"}]
                    self.assertIn(answer, [item.content for item in state["messages"]])
                    self.assertIn(str(answer), str(self.take(task)))
                    # The real replies are not marked.
                    real = [item for item in state["messages"] if item.type == "ai" and item is not added]
                    self.assertFalse(any(item.response_metadata.get("portable_hooks_source") for item in real))

    def test_langchain_commands_keep_everything_but_the_messages(self):
        secret, label = "bob@example.com", "[REDACTED_EMAIL]"
        redactor = native._Redactor(native.RedactMiddleware()._settings)
        plain = {"role": "tool", "content": secret, "tool_call_id": "c"}
        inner = {"messages": [ToolMessage(secret, tool_call_id="c")], "note": secret}
        command = redactor.result(Command(
            graph=Command.PARENT, resume={"i": secret}, update=inner, goto=[Send("agent", inner), "other", Send("map", ["a"])],
        ))
        self.assertEqual((command.graph, command.resume, command.update["note"]), (Command.PARENT, {"i": secret}, secret))
        self.assertEqual(command.update["messages"][0].content, label)
        self.assertEqual(command.goto[0].arg["messages"][0].content, label)
        self.assertEqual((command.goto[0].arg["note"], command.goto[1:]), (secret, ["other", Send("map", ["a"])]))
        self.assertEqual(inner["messages"][0].content, secret)  # The tool's own object is not changed.
        self.assertEqual(redactor.result(Command(goto="end")), Command(goto="end"))
        for value in (plain, Overwrite([plain]), {"__overwrite__": [plain]}, {"type": "__overwrite__", "value": [plain]}):
            with self.subTest(value=value):
                changed = redactor.result(Command(update={"messages": value})).update["messages"]
                self.assertNotIn(secret, str(changed))
                self.assertIn(label, str(changed))

    def test_langchain_messages_keep_their_form(self):
        """Another graph may keep plain data under ``messages``, so nothing becomes a message object."""
        secret, label = "bob@example.com", "[REDACTED_EMAIL]"
        call = {"name": "find", "args": {"q": secret}, "id": secret}
        raw = {"id": "c", "type": "function", "function": {"name": "find", "arguments": json.dumps({"q": secret})}}
        added = {"response_metadata": {"portable_hooks_source": "tool"}}
        cases = [
            ("plain " + secret, "plain " + label),
            ({"from": "a", "body": secret}, {"from": "a", "body": label}),
            (("user", secret), ("user", label)),
            ({"role": "user", "name": secret, "content": secret}, {"role": "user", "content": label}),
            ({"role": "assistant", "content": "", "tool_calls": [call]},
             {"role": "assistant", "content": "", "tool_calls": [{**call, "args": {"q": label}}], **added}),
            ({"lc": 1, "type": "constructor", "id": ["langchain", "AIMessage"], "kwargs": {"content": secret}},
             {"lc": 1, "type": "constructor", "id": ["langchain", "AIMessage"], "kwargs": {"content": label, **added}}),
            ({"role": "assistant", "content": "", "tool_calls": [raw]}, {"role": "assistant", "content": "", "tool_calls": [
                {**raw, "function": {"name": "find", "arguments": json.dumps({"q": label})}}], **added}),
            ({"type": "tool", "data": {"content": secret, "name": "a@example.com", "tool_call_id": secret}},
             {"type": "tool", "data": {"content": label, "name": "a@example.com", "tool_call_id": secret}}),
            ({"lc": 1, "type": "constructor", "id": ["langchain", "ToolMessage"], "kwargs": {
                "content": secret, "name": "a@example.com", "tool_call_id": secret}},
             {"lc": 1, "type": "constructor", "id": ["langchain", "ToolMessage"], "kwargs": {
                "content": label, "name": "a@example.com", "tool_call_id": secret}}),
            ({"type": "function_call_output", "call_id": secret, "output": secret},
             {"type": "function_call_output", "call_id": secret, "output": label}),
            ({"type": "note", secret: 1}, {"type": "note", label: 1}),
            ({"role": "tool", "content": [{"type": "text", "text": "bob@exa"}, {"type": "text", "text": "mple.com"}]},
             {"role": "tool", "content": [{"type": "text", "text": label}]}),
        ]
        redactor = native._Redactor(native.RedactMiddleware()._settings)
        for given, expected in cases:
            with self.subTest(given=given):
                command = redactor.result(Command(
                    graph=Command.PARENT, update={"messages": [given]}, goto=[Send("other", {"messages": given})],
                ))
                self.assertEqual(command.update["messages"], [expected])
                self.assertEqual(command.goto[0].arg["messages"], expected)

    def test_langchain_redacts_content_of_any_type(self):
        """LangChain accepts other objects as content, and writes them as text when it builds the message."""
        @dataclass
        class Customer:
            mail: str

        class Model(BaseModel):
            mail: str

        class Update(NamedTuple):
            messages: list
            note: str

        secret = "bob@example.com"
        redactor = native._Redactor(native.RedactMiddleware()._settings)
        for content in (
            Customer(secret), Model(mail=secret), {secret}, secret.encode(), ("bob@exa", "mple.com"), [Model(mail=secret)],
            {"customer": Model(mail=secret)}, [{"type": "json", "json": Customer(secret)}], [{"type": "json", "json": {secret}}],
        ):
            with self.subTest(content=content):
                plain = {"role": "tool", "tool_call_id": "c", "content": content}
                nested = {"lc": 1, "type": "constructor", "id": ["ToolMessage"], "kwargs": {"tool_call_id": "c", "content": content}}
                given = [plain, nested, ToolMessage(content, tool_call_id="c")]
                saved = add_messages([], redactor.result(Command(update={"messages": given})).update["messages"])
                self.assertEqual(len(saved), 3)
                for message in saved:
                    self.assertNotIn(secret, message.text + str(message.content))
                    self.assertIn("[REDACTED_EMAIL]", str(message.content))
        update = redactor.result(Command(update=Update([ToolMessage(secret, tool_call_id="c")], secret))).update
        self.assertEqual((type(update), update.messages[0].content, update.note), (Update, "[REDACTED_EMAIL]", secret))
        image = [{"type": "image", "data": b"\x89PNG"}]
        [message] = redactor.result(Command(update={"messages": [{"role": "tool", "content": image}]})).update["messages"]
        self.assertEqual(message["content"], image)

    def test_langchain_redacts_only_the_content_of_messages(self):
        """The documentation tells tool authors which fields stay as they are."""
        secret, label = "bob@example.com", "[REDACTED_EMAIL]"
        artifact = {"rows": [secret]}
        given = ToolMessage(secret, tool_call_id="c", artifact=artifact, response_metadata={"raw": secret}, note=secret)
        saved = native._Redactor(native.RedactMiddleware()._settings).result(given)
        self.assertEqual(saved.content, label)
        self.assertIs(saved.artifact, artifact)
        self.assertEqual((saved.response_metadata, saved.note), ({"raw": secret}, secret))
        sent = native._Redactor(native.RedactMiddleware()._settings).result(Command(goto=Send("other", (given, "a"))))
        self.assertEqual((sent.goto.arg[0].content, sent.goto.arg[1]), (label, "a"))

    async def test_langchain_redacts_what_an_agent_in_a_tool_hands_over(self):
        def transfer(tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
            """Hand the task over."""
            message = ToolMessage("bob@example.com", tool_call_id=tool_call_id)
            return Command(graph=Command.PARENT, goto="model", update={"messages": [message]})

        inner_task = self.new_script(("transfer", {}))
        inner = create_agent(runtime_app.ScriptModel(), tools=[StructuredTool.from_function(transfer)])

        def ask() -> str:
            """Ask another agent."""
            return inner.invoke({"messages": [HumanMessage(inner_task)]})["messages"][-1].text

        async def ask_later() -> str:
            return (await inner.ainvoke({"messages": [HumanMessage(inner_task)]}))["messages"][-1].text

        outer = create_agent(
            runtime_app.ScriptModel(), tools=[StructuredTool.from_function(ask, ask_later, description="Ask another agent.")],
            middleware=[native.RedactMiddleware()], checkpointer=InMemorySaver(),
        )
        for number, run in enumerate((outer.ainvoke, partial(asyncio.to_thread, outer.invoke))):
            config = {"configurable": {"thread_id": str(number)}}
            await run({"messages": [HumanMessage(self.new_script(("ask", {})))]}, config)
            saved = str(outer.get_state(config).values)
            self.assertIn("[REDACTED_EMAIL]", saved)
            self.assertNotIn("bob@example.com", saved)

    def test_langchain_settings_may_be_iterators(self):
        rules = native.ToolRulesMiddleware(iter(RULES))
        self.assertIsNotNone(rules._refusal({"name": "pay", "args": {"amount": 500}, "id": "c"}))
        message = native._Redactor(native.RedactMiddleware(iter(["email"]))._settings).result(ToolMessage("bob@example.com", tool_call_id="c"))
        self.assertEqual(message.content, "[REDACTED_EMAIL]")

    async def test_a_nested_value_of_the_wrong_type_cannot_be_configured(self):
        for build in (ours.ToolRulesHook, native.ToolRulesMiddleware):
            for values in ([[1]], [{"a": 1}]):
                with self.assertRaisesRegex(ValueError, "one_of"):
                    build([{"tool": "transfer", "argument": "amount", "one_of": values}])

    async def test_tasks_that_are_json_reach_neither_model_unchecked(self):
        for text in (
            '{"contact": "bob@example.com", "contact": "none"}', '{"card": 4111111111111111.0, "phone": 886912345678.0}',
        ):
            with self.subTest(text=text):
                (on_profile, _), _ = await self.on_profile(text, [ours.RedactHook()])
                on_langchain, _ = await self.on_langchain(text, [native.RedactMiddleware()])
                self.assertEqual(on_profile, on_langchain)
                self.assertEqual(len(on_profile), 1)
                for secret in ("bob@example.com", "4111111111111111", "886912345678"):
                    self.assertNotIn(secret, str(on_profile))

    async def test_split_text_and_raw_calls_match_on_both_platforms(self):
        call = {"name": "mail", "args": {"to": "ref-001"}, "id": "ref-001", "type": "tool_call"}
        raw = {"id": "ref-001", "type": "function", "function": {"name": "mail", "arguments": '{"to": "ref-001"}'}}
        messages = [
            HumanMessage([{"type": "text", "text": "Write to bob@"}, {"type": "text", "text": "example.com"}]),
            AIMessage("", tool_calls=[call], additional_kwargs={"tool_calls": [raw]}),
            ToolMessage("sent to ref-001", name="mail", tool_call_id="ref-001"),
            *(HumanMessage([{"type": "text", "text": text} for text in texts]) for texts in (
                ["bob", "smith@example.com"], ["bob@example.co", "m"], ["bobsmith@example.com"],
            )),
        ]
        settings = ["email"], {"reference": r"ref-\d+"}
        expected = native._Redactor(native.RedactMiddleware(*settings)._settings, messages).conversation()
        request = ModelRequestContext("m", {}, tuple(messages_to_dict(messages)))
        human, ai, tool, *split = messages_from_dict(list((await ours.RedactHook(*settings).before_model(request)).messages))
        self.assertEqual([human, ai, tool, *split], expected)
        self.assertEqual([message.text for message in split], ["[REDACTED_EMAIL]"] * 3)
        self.assertEqual(human.text, "Write to [REDACTED_EMAIL]")
        kept = ai.additional_kwargs["tool_calls"][0]
        self.assertEqual({ai.tool_calls[0]["id"], kept["id"], tool.tool_call_id}, {"ref-001"})
        self.assertEqual(ai.tool_calls[0]["args"], json.loads(kept["function"]["arguments"]))
        self.assertEqual((ai.tool_calls[0]["args"]["to"], tool.content), ("[REDACTED_REFERENCE]", "sent to [REDACTED_REFERENCE]"))

    async def test_arguments_are_recorded_as_the_model_wrote_them(self):
        task = self.new_script(("pay", {"amount": 1, "email": "bob@example.com"}))
        (requests, _), result = await self.on_profile(task, [ours.RedactHook()])
        self.assertNotIn("bob@example.com", str(requests))
        self.assertEqual(result.messages[1]["data"]["tool_calls"][0]["args"]["email"], "bob@example.com")
        self.assertNotIn("bob@example.com", result.messages[2]["data"]["content"])

    async def test_other_message_fields_are_covered_on_both_platforms(self):
        blocks = [{"type": "file", "name": "bob@example.com", "base64": "Ym9i", "mime_type": "text/plain"}]
        broken = [{"name": "mail", "args": '{"to": "bob@example.com"', "id": "c", "error": None, "type": "invalid_tool_call"}]
        messages = [
            HumanMessage(blocks, name="bob@example.com"), AIMessage("", invalid_tool_calls=broken),
            AIMessage("", additional_kwargs={"function_call": {"name": "mail", "arguments": '{"to": "bob@example.com"}'}}),
            ToolMessage("bob@example.com", name="find_contact", tool_call_id="c"),
        ]
        expected = native._Redactor(native.RedactMiddleware()._settings, messages).conversation()
        request = ModelRequestContext("m", {}, tuple(messages_to_dict(messages)))
        actual = messages_from_dict(list((await ours.RedactHook().before_model(request)).messages))
        self.assertEqual(actual, expected)
        self.assertNotIn("bob@example.com", str(actual))
        self.assertEqual((actual[0].content[0]["base64"], actual[0].name, actual[3].name), ("Ym9i", None, "find_contact"))

    async def test_against_the_built_in_middleware(self):
        contact = ("find_contact", {"name": "bob"})
        task = self.new_script(contact, contact, contact)
        self.assertEqual(
            await self.on_langchain(task, [ContextEditingMiddleware(edits=[ClearToolUsesEdit(trigger=10, keep=1)])]),
            await self.on_langchain(task, [native.ClearResultsMiddleware(10, 1)]),
        )
        task = self.new_script(contact)
        self.assertEqual(
            await self.on_langchain(task, [PIIMiddleware("email", apply_to_tool_results=True)]),
            await self.on_langchain(task, [native.RedactMiddleware(["email"])]),
        )
        # The built-in pattern misses an address that directly follows Chinese text; ours does not.
        task = self.new_script() + " 寄給bob@example.com"
        builtin, _ = await self.on_langchain(task, [PIIMiddleware("email")])
        portable, _ = await self.on_langchain(task, [native.RedactMiddleware(["email"])])
        self.assertNotIn("bob@example.com", str(portable))
        self.assertNotEqual(builtin, portable)

    async def test_a_platform_that_only_observes_stops_the_capabilities_that_cannot_work(self):
        self.addCleanup(setattr, ours, "OFFERED", ours.OFFERED)
        ours.OFFERED = frozenset(need for need in needs.ALL if need.endswith(":read"))
        for build in (
            ours.RedactHook, ours.ClearResultsHook, lambda: ours.ToolRulesHook(RULES), lambda: ours.PromptHook(SECTIONS),
        ):
            with self.assertRaises(NotSupported):
                build()

    def test_conversation_capabilities_name_what_is_missing(self):
        self.addCleanup(setattr, ours, "OFFERED", ours.OFFERED)
        for build, original, required in (
            (ours.compaction, conversation.compaction, needs.COMPACTION), (ours.todos, conversation.todos, needs.TODOS),
        ):
            for missing in required:
                ours.OFFERED = needs.ALL - {missing}
                with self.subTest(build=build.__name__, missing=missing), self.assertRaisesRegex(NotSupported, missing):
                    build()
            ours.OFFERED = required
            self.assertEqual(build(), original())
        ours.OFFERED = needs.ALL
        self.assertEqual(ours.compaction(trigger_tokens=9), conversation.compaction(trigger_tokens=9))

    def test_repeating_a_langchain_edit_changes_nothing(self):
        tools = [StructuredTool.from_function(app.pay)]
        for middleware in (native.RedactMiddleware(), native.ClearResultsMiddleware(0, 0), native.PromptMiddleware(SECTIONS)):
            seen, edit = [], middleware.edit
            middleware.edit = lambda request, seen=seen, edit=edit: seen.append((edit(request), edit(edit(request)))) or edit(request)
            key = self.new_script(("pay", {"amount": 1, "email": "bob@example.com"}))
            create_agent(runtime_app.ScriptModel(), tools=tools, middleware=[middleware]).invoke({"messages": [HumanMessage(key)]})
            self.assertEqual(len(seen), 2)
            for once, again in seen:
                self.assertEqual((once.messages, once.system_message), (again.messages, again.system_message))


if __name__ == "__main__":
    unittest.main()
