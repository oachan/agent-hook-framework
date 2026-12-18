"""Prepare a conversation for resume using a complete message and tool-state snapshot."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, uuid5

from .deepagents_adapter import _require_supported_deepagents

if TYPE_CHECKING:
    from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware


class ToolCallStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, slots=True)
class HistoryRepair:
    messages: tuple[dict[str, Any], ...]
    repaired_tool_call_ids: tuple[str, ...]
    unresolved_tool_call_ids: tuple[str, ...]
    unidentified_tool_calls: int

    @property
    def ready_for_model(self) -> bool:
        return not self.unresolved_tool_call_ids and self.unidentified_tool_calls == 0


def repair_tool_call_history(
    middleware: "PatchToolCallsMiddleware",
    history: Sequence[dict[str, Any]],
    *,
    statuses: Mapping[str, ToolCallStatus],
) -> HistoryRepair:
    """Repair confirmed terminal gaps, returning a new snapshot for the caller to commit."""
    _require_supported_deepagents()

    from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
    from langchain_core.messages import AIMessage, ToolMessage, message_to_dict, messages_from_dict
    from langgraph.runtime import Runtime

    if type(middleware) is not PatchToolCallsMiddleware:
        raise TypeError(f"Unsupported history middleware {type(middleware).__qualname__}")

    snapshot = tuple(deepcopy(history))
    messages = messages_from_dict(snapshot)
    calls: dict[str, bool] = {}
    answered_ids: set[str] = set()
    unidentified = 0
    for message in messages:
        if isinstance(message, AIMessage):
            for call in (*message.tool_calls, *message.invalid_tool_calls):
                call_id = call["id"]
                if not call_id:
                    unidentified += 1
                    continue
                if call_id in calls:
                    raise ValueError(f"Duplicate tool call ID in history: {call_id!r}")
                calls[call_id] = call.get("type") == "invalid_tool_call"
        elif isinstance(message, ToolMessage):
            if message.tool_call_id not in calls or message.tool_call_id in answered_ids:
                raise ValueError(f"Unexpected tool result in history: {message.tool_call_id!r}")
            answered_ids.add(message.tool_call_id)

    repair_ids: set[str] = set()
    unresolved = []
    for call_id, malformed in calls.items():
        if call_id in answered_ids:
            continue
        status = statuses.get(call_id)
        if status in (ToolCallStatus.CANCELLED, ToolCallStatus.INTERRUPTED) or (malformed and status is None):
            repair_ids.add(call_id)
        else:
            unresolved.append(call_id)

    if not repair_ids:
        return HistoryRepair(snapshot, (), tuple(unresolved), unidentified)

    update = middleware.before_agent({"messages": messages}, Runtime())
    if update is None:
        raise RuntimeError("Native middleware did not return expected tool repairs")

    # Preserve the original serialized messages, including provider fields. The
    # pinned middleware emits new ToolMessages in place after the requesting AI message.
    originals = {id(message): original for message, original in zip(messages, snapshot, strict=True)}
    message_ids = {message.id for message in messages}
    repaired = []
    result = []
    for message in update["messages"]:
        if id(message) in originals:
            result.append(originals[id(message)])
        elif isinstance(message, ToolMessage) and message.tool_call_id in repair_ids:
            call_id = message.tool_call_id
            message_id = str(uuid5(NAMESPACE_URL, f"agent-hook-framework/tool-repair/{call_id}"))
            if message_id in message_ids:
                raise ValueError(f"Repair message ID already exists in history: {message_id!r}")
            result.append(message_to_dict(message.model_copy(update={"id": message_id})))
            repaired.append(call_id)
            message_ids.add(message_id)

    if set(repaired) != repair_ids or len(result) != len(snapshot) + len(repair_ids):
        raise RuntimeError("Native middleware did not preserve the expected history and repairs")
    return HistoryRepair(tuple(result), tuple(repaired), tuple(unresolved), unidentified)
