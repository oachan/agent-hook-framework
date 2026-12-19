"""Load a session's Deep Agents memory once and project it into model requests."""

from collections.abc import Mapping
from copy import copy
from dataclasses import replace
from typing import TYPE_CHECKING

from ..core import BeforeModelHook, ModelRequestContext
from ._compat import require_supported_deepagents, select_model

if TYPE_CHECKING:
    from deepagents.middleware.memory import MemoryMiddleware
    from langchain_core.language_models import BaseChatModel


async def load_session_memory(
    middleware: "MemoryMiddleware",
    *,
    session_id: str,
    models: Mapping[str, "BaseChatModel"],
) -> BeforeModelHook:
    """Load memory with a backend already scoped to this session, and bind a Hook to it."""
    require_supported_deepagents()

    from deepagents.middleware.memory import MemoryMiddleware
    from langgraph.runtime import Runtime

    if type(middleware) is not MemoryMiddleware:
        raise TypeError(f"Unsupported memory middleware {type(middleware).__qualname__}")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("A non-empty session_id is required to load session memory")

    configured = copy(middleware)
    configured.sources = list(middleware.sources)
    update = await configured.abefore_agent({}, Runtime(), {})
    if update is None:
        raise RuntimeError("Native MemoryMiddleware did not provide a session snapshot")
    return _SessionMemoryHook(configured, session_id, update["memory_contents"], models)


class _SessionMemoryHook:
    def __init__(
        self,
        middleware: "MemoryMiddleware",
        session_id: str,
        contents: dict[str, str],
        models: Mapping[str, "BaseChatModel"],
    ) -> None:
        self._middleware = middleware
        self._session_id = session_id
        self._contents = contents
        self._models = dict(models)

    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext:
        from langchain.agents.middleware.types import ModelRequest
        from langchain_core.messages import SystemMessage, message_to_dict, messages_from_dict

        if context.session_id != self._session_id:
            raise ValueError("Model request does not belong to this memory session")

        system = None
        if context.system_message is not None:
            (system,) = messages_from_dict([context.system_message])
            if not isinstance(system, SystemMessage):
                raise TypeError("Session memory requires a serialized SystemMessage")

        request = ModelRequest(
            model=select_model(context, self._models),
            messages=[],
            system_message=system,
            state={"memory_contents": self._contents},
        )
        projected = self._middleware.modify_request(request)
        tagged = projected.system_message
        if tagged is None or tagged is request.system_message:
            return context
        if system is not None and self._middleware.system_prompt is not None:
            # Native memory appends one text block. Reapplying the Hook to an
            # already projected request keeps that block and any later additions.
            memory_block = tagged.content_blocks[-1]
            memory_text = memory_block["text"].lstrip("\n")
            if any(
                block.get("type") == "text" and block["text"].lstrip("\n") == memory_text
                for block in system.content_blocks
            ):
                return context
        if system is not None:
            tagged = system.model_copy(update={"content": tagged.content})
        return replace(context, system_message=message_to_dict(tagged))
