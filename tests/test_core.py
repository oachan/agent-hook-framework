import asyncio
import unittest
from dataclasses import replace

from agent_hook_framework.core import (
    HookDispatcher,
    ModelRequestContext,
    ModelResponseContext,
    ToolRequestContext,
    ToolResponseContext,
)

from agent_hook_framework.errors import ToolError


class DispatcherTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_dispatcher_returns_isolated_projection(self):
        context = ModelRequestContext("model", {}, ({"content": [{"text": "original"}]},))
        result = await HookDispatcher().before_model(context)
        self.assertEqual(result, context)
        result.messages[0]["content"][0]["text"] = "changed"
        self.assertEqual(context.messages[0]["content"][0]["text"], "original")

    async def test_transforms_run_in_order_and_concurrent_requests_are_isolated(self):
        class SelectModel:
            async def before_model(self, context):
                return replace(context, model=f"{context.model}-selected")

        class Annotate:
            async def before_model(self, context):
                context.messages[0]["content"].append(context.model)
                await asyncio.sleep(0)
                return context

        dispatcher = HookDispatcher([SelectModel(), Annotate()])
        history = ({"content": ["original"]},)
        left, right = await asyncio.gather(
            dispatcher.before_model(ModelRequestContext("left", {}, history)),
            dispatcher.before_model(ModelRequestContext("right", {}, history)),
        )
        self.assertEqual(left.messages[0]["content"], ["original", "left-selected"])
        self.assertEqual(right.messages[0]["content"], ["original", "right-selected"])
        self.assertEqual(history[0]["content"], ["original"])


class AfterModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_pipeline_dispatches_partial_hooks_in_order(self):
        observed = []

        class SelectModel:
            async def before_model(self, context):
                return replace(context, model="selected")

        class NormalizeResponse:
            async def after_model(self, context):
                return replace(context, response={"text": context.response["text"].strip()})

        class RecordResponse:
            async def after_model(self, context):
                observed.append((context.response["text"], context.usage["output_tokens"]))
                context.response["text"] = "event mutation"
                context.tool_calls[0]["arguments"]["page"] = 999

        class FormatResponse:
            async def after_model(self, context):
                return replace(context, response={"text": context.response["text"].upper()})

        dispatcher = HookDispatcher([SelectModel(), NormalizeResponse(), RecordResponse(), FormatResponse()])
        request = await dispatcher.before_model(
            ModelRequestContext("default", {}, (), execution_id="run", agent_id="agent", invocation_id="call")
        )
        raw_response = ModelResponseContext(
            response={"text": f" {request.model} "},
            tool_calls=({"id": "tool-call", "arguments": {"page": 1}},),
            usage={"output_tokens": 1},
            provider_metadata={"finish_reason": "tool_calls"},
            execution_id=request.execution_id,
            agent_id=request.agent_id,
            invocation_id=request.invocation_id,
        )
        result = await dispatcher.after_model(raw_response)

        self.assertEqual(observed, [("selected", 1)])
        self.assertEqual(result, replace(raw_response, response={"text": "SELECTED"}))
        self.assertEqual(raw_response.response, {"text": " selected "})
        self.assertEqual(raw_response.tool_calls[0]["arguments"], {"page": 1})

    async def test_empty_dispatcher_preserves_refusal_and_error_payloads(self):
        dispatcher = HookDispatcher()
        for context in (
            ModelResponseContext(None, refusal={"reason": "provider_refusal"}),
            ModelResponseContext(None, error={"kind": "provider_error", "details": {"retryable": False}}),
        ):
            with self.subTest(context=context):
                result = await dispatcher.after_model(context)
                self.assertEqual(result, context)
                self.assertIsNot(result, context)
                self.assertIsNot(result.refusal or result.error, context.refusal or context.error)

    async def test_concurrent_calls_use_separate_response_projections(self):
        class AnnotateResponse:
            async def after_model(self, context):
                context.response["calls"].append(context.invocation_id)
                await asyncio.sleep(0)
                return context

        raw_response = {"calls": []}
        dispatcher = HookDispatcher([AnnotateResponse()])
        left, right = await asyncio.gather(
            dispatcher.after_model(ModelResponseContext(raw_response, invocation_id="left")),
            dispatcher.after_model(ModelResponseContext(raw_response, invocation_id="right")),
        )
        self.assertEqual((left.invocation_id, left.response), ("left", {"calls": ["left"]}))
        self.assertEqual((right.invocation_id, right.response), ("right", {"calls": ["right"]}))
        self.assertEqual(raw_response, {"calls": []})

    async def test_rejects_wrong_context_type_and_changed_ids(self):
        class WrongContext:
            async def after_model(self, context):
                return ModelRequestContext("model", {}, ())

        class ChangeIdentity:
            async def after_model(self, context):
                return replace(context, invocation_id="different")

        context = ModelResponseContext({"text": "original"}, invocation_id="call")
        with self.assertRaisesRegex(TypeError, "after_model must return ModelResponseContext"):
            await HookDispatcher([WrongContext()]).after_model(context)
        with self.assertRaisesRegex(ValueError, "after_model cannot change call identifiers"):
            await HookDispatcher([ChangeIdentity()]).after_model(context)


class AnsweredToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.request = ToolRequestContext(
            {"amount": 200}, tool_name="pay", tool_call_id="tool", invocation_id="call", run_id="run", agent_id="agent",
        )
        self.seen = seen = []

        class Guard:
            async def before_tool(self, context):
                if context.arguments["amount"] > 100:
                    raise ToolError("limit is 100")

        class Cache:
            async def before_tool(self, context):
                return context.respond({"cached": context.arguments["amount"]})

        class Later:
            async def before_tool(self, context):
                seen.append(context)

        self.guard, self.cache, self.later = Guard(), Cache(), Later()

    async def test_the_first_answer_wins_and_later_hooks_are_skipped(self):
        allowed = replace(self.request, arguments={"amount": 1})
        for hooks, request, result, status in (
            ([self.guard, self.cache, self.later], self.request, "limit is 100", "error"),
            ([self.guard, self.cache, self.later], allowed, {"cached": 1}, "success"),
            # A cache in front of the guard answers calls that the guard would refuse.
            ([self.cache, self.guard, self.later], self.request, {"cached": 200}, "success"),
        ):
            with self.subTest(result=result):
                answer = await HookDispatcher(hooks).before_tool(request)
                self.assertIsInstance(answer, ToolResponseContext)
                self.assertEqual((answer.result, answer.result_metadata), (result, {"status": status, "tool_executed": False}))
                self.assertEqual((answer.run_id, answer.tool_call_id, answer.agent_id), ("run", "tool", "agent"))
        self.assertEqual(self.seen, [])

    async def test_answers_are_validated_and_only_before_tool_can_give_them(self):
        class ChangeCall:
            async def before_tool(self, context):
                return replace(context.respond("x"), tool_call_id="other")

        class NotPlain:
            async def before_tool(self, context):
                return context.respond({1, 2})

        class RejectLate:
            async def after_tool(self, context):
                raise ToolError("too late")

        with self.assertRaisesRegex(ValueError, "cannot change call identifiers"):
            await HookDispatcher([ChangeCall()]).before_tool(self.request)
        with self.assertRaisesRegex(TypeError, "not JSON serializable"):
            await HookDispatcher([NotPlain()]).before_tool(self.request)
        with self.assertRaisesRegex(ToolError, "too late"):
            await HookDispatcher([RejectLate()]).after_tool(self.request.respond("x"))


class ToolHookTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.identity = {
            "execution_id": "run-1",
            "agent_id": "agent-1",
            "invocation_id": "invocation-1",
            "tool_call_id": "tool-call-1",
            "tool_name": "read_page",
        }

    async def test_tool_execution_consumes_transformed_arguments_and_returns_transformed_result(self):
        events = []

        class ModelOnly:
            async def before_model(self, context):
                raise AssertionError("model hook ran during tool execution")

        class AdjustPage:
            async def before_tool(self, context):
                return replace(context, arguments={"page": context.arguments["page"] + 1})

        class Observe:
            async def before_tool(self, context):
                events.append(("request", context.invocation_id, context.arguments["page"]))
                context.arguments["page"] = -1

            async def after_tool(self, context):
                events.append(("response", context.tool_call_id, context.result["text"]))
                context.result_metadata["source"]["page"] = -1

        class Format:
            async def before_tool(self, context):
                return replace(context, arguments={"page": context.arguments["page"] * 2})

            async def after_tool(self, context):
                return replace(context, result={"text": context.result["text"].upper()})

        class Render:
            async def after_tool(self, context):
                return replace(context, result=context.result["text"] + "!")

        dispatcher = HookDispatcher([ModelOnly(), AdjustPage(), Format(), Observe(), Render()])
        request = ToolRequestContext({"page": 2}, **self.identity)
        invocation = await dispatcher.before_tool(request)

        # Stand-in for the tool Activity's execution step.
        raw_response = ToolResponseContext(
            {"text": f"page {invocation.arguments['page']}"},
            result_metadata={"source": {"page": invocation.arguments["page"]}},
            tool_name=invocation.tool_name,
            tool_call_id=invocation.tool_call_id,
            invocation_id=invocation.invocation_id,
            execution_id=invocation.execution_id,
            agent_id=invocation.agent_id,
        )
        result = await dispatcher.after_tool(raw_response)

        self.assertEqual(request.arguments, {"page": 2})
        self.assertEqual(invocation, replace(request, arguments={"page": 6}))
        self.assertEqual(events, [("request", "invocation-1", 6), ("response", "tool-call-1", "PAGE 6")])
        self.assertEqual(raw_response.result_metadata, {"source": {"page": 6}})
        self.assertEqual(result, replace(raw_response, result="PAGE 6!"))

    async def test_empty_dispatcher_returns_isolated_tool_contexts(self):
        dispatcher = HookDispatcher()
        request = ToolRequestContext({"filters": ["old"]}, **self.identity)
        response = ToolResponseContext(["old"], **self.identity)
        invocation = await dispatcher.before_tool(request)
        outcome = await dispatcher.after_tool(response)
        self.assertEqual(invocation, request)
        self.assertEqual(outcome, response)
        invocation.arguments["filters"].append("new")
        outcome.result.append("new")
        self.assertEqual(request.arguments, {"filters": ["old"]})
        self.assertEqual(response.result, ["old"])

    async def test_tool_hooks_protect_call_identifiers_and_context_types(self):
        class RewriteToolCallId:
            async def before_tool(self, context):
                return replace(context, tool_call_id="other-call")

        class RewriteInvocationId:
            async def after_tool(self, context):
                return replace(context, invocation_id="other-invocation")

        class WrongType:
            async def after_tool(self, context):
                return ModelResponseContext({"text": "wrong"})

        request = ToolRequestContext({}, **self.identity)
        response = ToolResponseContext(None, **self.identity)
        with self.assertRaisesRegex(ValueError, "before_tool cannot change call identifiers"):
            await HookDispatcher([RewriteToolCallId()]).before_tool(request)
        with self.assertRaisesRegex(ValueError, "after_tool cannot change call identifiers"):
            await HookDispatcher([RewriteInvocationId()]).after_tool(response)
        with self.assertRaisesRegex(TypeError, "after_tool must return ToolResponseContext"):
            await HookDispatcher([WrongType()]).after_tool(response)

    async def test_after_tool_reads_the_final_arguments_but_cannot_change_them(self):
        class Refuse:
            async def before_tool(self, context):
                raise ToolError("no")

        class Answer:
            async def before_tool(self, context):
                return ToolResponseContext("mine", **identity)

        class Replace:
            async def after_tool(self, context):
                return ToolResponseContext("new", **identity)

        class Forge:
            async def after_tool(self, context):
                return replace(context, arguments={"page": 1})

        class Observe:
            async def after_tool(self, context):
                context.arguments["page"] = 1

        identity = self.identity
        request = ToolRequestContext({"page": 2}, **identity)
        for hook in (Refuse(), Answer()):
            self.assertEqual((await HookDispatcher([hook]).before_tool(request)).arguments, {"page": 2})
        seen = []

        class Read:
            async def after_tool(self, context):
                seen.append(context.arguments)

        class Retype:
            async def after_tool(self, context):
                return replace(context, arguments={"page": 2.0})

        response = request.respond("old")
        await HookDispatcher([Replace(), Read(), Observe(), Read()]).after_tool(response)
        self.assertEqual(seen, [{"page": 2}] * 2)
        for hook in (Forge(), Retype()):
            with self.assertRaisesRegex(ValueError, "after_tool cannot change the arguments"):
                await HookDispatcher([hook, Read()]).after_tool(response)
        self.assertEqual(len(seen), 2)  # No later hook read the changed arguments.
        for hook in (Replace(), Observe()):
            self.assertEqual((await HookDispatcher([hook]).after_tool(response)).arguments, {"page": 2})

    async def test_request_helpers_cover_both_schema_and_prompt_forms(self):
        request = ModelRequestContext("m", {}, (), tools=({"type": "function", "function": {"name": "a"}}, {"name": "b"}, {}))
        self.assertEqual(request.tool_names, ("a", "b"))
        once = request.append_system_text("one")
        self.assertEqual(once.system_message["data"]["content"], "one")
        self.assertEqual(once.append_system_text("two").system_message["data"]["content"], "one\n\ntwo")
        blocks = replace(request, system_message={"type": "system", "data": {"content": [{"type": "text", "text": "one"}]}})
        self.assertEqual(blocks.append_system_text("two").system_message["data"]["content"][1:], [{"type": "text", "text": "\n\ntwo"}])
        self.assertEqual(len(blocks.system_message["data"]["content"]), 1)
        self.assertIsNone(request.system_message)

    async def test_concurrent_tool_calls_isolate_shared_input_and_output(self):
        class AddCallId:
            async def before_tool(self, context):
                context.arguments["calls"].append(context.tool_call_id)
                await asyncio.sleep(0)
                return context

            async def after_tool(self, context):
                context.result.append(context.invocation_id)
                await asyncio.sleep(0)
                return context

        dispatcher = HookDispatcher([AddCallId()])
        arguments = {"calls": []}
        raw_result = []

        async def call_tool(suffix):
            identity = self.identity | {"tool_call_id": f"tool-{suffix}", "invocation_id": f"invocation-{suffix}"}
            request = await dispatcher.before_tool(ToolRequestContext(arguments, **identity))
            result = await dispatcher.after_tool(ToolResponseContext(raw_result, **identity))
            return request.arguments, result.result

        left, right = await asyncio.gather(call_tool("left"), call_tool("right"))
        self.assertEqual(left, ({"calls": ["tool-left"]}, ["invocation-left"]))
        self.assertEqual(right, ({"calls": ["tool-right"]}, ["invocation-right"]))
        self.assertEqual(arguments, {"calls": []})
        self.assertEqual(raw_result, [])
