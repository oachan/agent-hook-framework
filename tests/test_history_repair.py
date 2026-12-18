import unittest
from copy import deepcopy
from unittest.mock import patch

from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, message_to_dict, messages_to_dict
from langgraph.runtime import Runtime

from agent_hook_framework.history_repair import ToolCallStatus, repair_tool_call_history


def tool_call(call_id):
    return {"name": "read", "args": {}, "id": call_id, "type": "tool_call"}


def invalid_call(call_id):
    return {"name": "read", "args": "{", "id": call_id, "type": "invalid_tool_call"}


class ToolHistoryRepairTests(unittest.TestCase):
    def setUp(self):
        self.middleware = PatchToolCallsMiddleware()

    def test_interrupted_and_malformed_match_native_and_repair_is_repeatable(self):
        messages = [
            HumanMessage(content="read both", id="human"),
            AIMessage(content="", id="assistant", tool_calls=[tool_call("cancel")], invalid_tool_calls=[invalid_call("malformed")]),
        ]
        history = messages_to_dict(messages)
        original = deepcopy(history)
        statuses = {"cancel": ToolCallStatus.CANCELLED}
        result = repair_tool_call_history(self.middleware, history, statuses=statuses)

        native = self.middleware.before_agent({"messages": messages}, Runtime())
        self.assertEqual(result.repaired_tool_call_ids, ("cancel", "malformed"))
        self.assertTrue(result.ready_for_model)
        self.assertEqual(result.messages[:2], tuple(original))
        for actual, expected in zip(result.messages[2:], native["messages"][3:], strict=True):
            self.assertEqual(actual["data"], message_to_dict(expected.model_copy(update={"id": actual["data"]["id"]}))["data"])
        self.assertEqual(history, original)
        self.assertEqual(repair_tool_call_history(self.middleware, history, statuses=statuses), result)
        resumed = repair_tool_call_history(self.middleware, result.messages, statuses=statuses)
        self.assertEqual(resumed.messages, result.messages)
        self.assertEqual(resumed.repaired_tool_call_ids, ())
        self.assertTrue(resumed.ready_for_model)

    def test_parallel_pending_calls_and_completed_without_result_block_model(self):
        identifiers = ["stopped", "running", "queued", "untracked", "awaiting-result", "done"]
        history = messages_to_dict([
            AIMessage(content="", tool_calls=[tool_call(call_id) for call_id in identifiers]),
            ToolMessage(content="actual", tool_call_id="done", id="tool-result"),
        ])
        statuses = {
            "stopped": ToolCallStatus.INTERRUPTED,
            "running": ToolCallStatus.RUNNING,
            "queued": ToolCallStatus.PENDING,
            "awaiting-result": ToolCallStatus.COMPLETED,
            "done": ToolCallStatus.CANCELLED,
        }
        result = repair_tool_call_history(self.middleware, history, statuses=statuses)
        self.assertEqual(result.repaired_tool_call_ids, ("stopped",))
        self.assertEqual(result.unresolved_tool_call_ids, ("running", "queued", "untracked", "awaiting-result"))
        self.assertFalse(result.ready_for_model)
        self.assertEqual(result.messages[-1], history[-1])

        new_history = (*result.messages, *messages_to_dict([
            ToolMessage(content="late actual", tool_call_id=call_id)
            for call_id in result.unresolved_tool_call_ids
        ]))
        resumed = repair_tool_call_history(self.middleware, new_history, statuses=statuses)
        self.assertEqual(resumed.messages, new_history)
        self.assertTrue(resumed.ready_for_model)

    def test_unidentified_and_explicitly_running_malformed_calls_stay_unresolved(self):
        history = messages_to_dict([
            AIMessage(content="", invalid_tool_calls=[invalid_call(None), invalid_call("active")]),
        ])
        result = repair_tool_call_history(self.middleware, history, statuses={"active": ToolCallStatus.RUNNING})
        self.assertEqual(result.messages, tuple(history))
        self.assertEqual(result.unresolved_tool_call_ids, ("active",))
        self.assertEqual(result.unidentified_tool_calls, 1)
        self.assertFalse(result.ready_for_model)

    def test_rejects_ambiguous_and_incomplete_histories(self):
        cases = [
            ([AIMessage(content="", tool_calls=[tool_call("dup"), tool_call("dup")])], "Duplicate tool call ID"),
            ([ToolMessage(content="result", tool_call_id="missing-request")], "Unexpected tool result"),
        ]
        for messages, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                repair_tool_call_history(self.middleware, messages_to_dict(messages), statuses={})

    def test_version_gate_is_shared_with_request_adapters(self):
        with patch("agent_hook_framework.deepagents_adapter.version", return_value="0.8.0"):
            with self.assertRaisesRegex(ValueError, "Unsupported Deep Agents version"):
                repair_tool_call_history(self.middleware, [], statuses={})
