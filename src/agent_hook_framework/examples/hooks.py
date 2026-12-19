"""Small RAG, guardrail, and observability hooks for the reference Worker."""

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import Any

from langchain_core.messages import SystemMessage, message_to_dict, messages_from_dict
from temporalio.exceptions import ApplicationError, is_cancelled_exception

from ..core import ModelRequestContext, ModelResponseContext, ToolRequestContext, ToolResponseContext

logger = logging.getLogger(__name__)


class RetrievalHook:
    def __init__(self, retrieve: Callable[[tuple[dict[str, Any], ...]], Awaitable[Sequence[str]]]) -> None:
        self._retrieve = retrieve

    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext:
        documents = await self._retrieve(context.messages)
        if not documents:
            return context
        system = SystemMessage(content="")
        if context.system_message is not None:
            (system,) = messages_from_dict([context.system_message])
        content = system.content
        if isinstance(content, str):
            content = [{"type": "text", "text": content}] if content else []
        evidence = {"type": "text", "text": "Retrieved references:\n" + "\n".join(documents)}
        system = system.model_copy(update={"content": [*content, evidence]})
        return replace(context, system_message=message_to_dict(system))


class NoteGuardrail:
    def __init__(self, max_length: int = 240) -> None:
        self._max_length = max_length

    async def before_tool(self, context: ToolRequestContext) -> None:
        if context.tool_name == "save_note":
            text = context.arguments.get("text")
            if not isinstance(text, str) or not 1 <= len(text.strip()) <= self._max_length:
                raise ApplicationError(
                    "Note length is outside the allowed range", type="NotePolicyRejected", non_retryable=True
                )


class ObserveCompletion:
    def __init__(self, emit: Callable[[str, str], Awaitable[None]]) -> None:
        self._emit = emit

    async def after_model(self, context: ModelResponseContext) -> None:
        await self._observe("after_model", context.invocation_id)

    async def after_tool(self, context: ToolResponseContext) -> None:
        await self._observe("after_tool", context.invocation_id)

    async def _observe(self, hook_point: str, invocation_id: str | None) -> None:
        if invocation_id is None:
            return
        try:
            await self._emit(hook_point, invocation_id)
        except Exception as exc:
            if is_cancelled_exception(exc):
                raise
            logger.warning("%s observation failed for %s", hook_point, invocation_id, exc_info=True)
