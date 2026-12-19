"""Anthropic prompt-caching adapter."""

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from ..core import ModelRequestContext
from ._compat import select_model
from .tool_exclusion import _tool_name

if TYPE_CHECKING:
    from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
    from langchain_core.language_models import BaseChatModel
    from langchain_core.tools import BaseTool


class _AnthropicPromptCachingHook:
    def __init__(
        self,
        middleware: "AnthropicPromptCachingMiddleware",
        models: Mapping[str, "BaseChatModel"],
        registered_tools: Mapping[str, "BaseTool"],
    ) -> None:
        self._middleware = middleware
        self._models = dict(models)
        self._tools = dict(registered_tools)

    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext:
        from langchain.agents.middleware.types import ModelRequest
        from langchain_anthropic.chat_models import convert_to_anthropic_tool
        from langchain_core.messages import message_to_dict, messages_from_dict

        system = None
        if context.system_message is not None:
            (system,) = messages_from_dict([context.system_message])
        request = ModelRequest(
            model=select_model(context, self._models),
            messages=messages_from_dict(context.messages),
            system_message=system,
            tools=[self._tools.get(_tool_name(schema), schema) for schema in context.tools],
            model_settings=context.parameters,
        )
        if not self._middleware._should_apply_caching(request):
            return context
        cached = self._middleware._apply_caching(request)
        tools = context.tools
        if cached.tools and cached.tools is not request.tools:
            control = convert_to_anthropic_tool(cached.tools[-1]).get("cache_control")
            if control is not None:
                # Use the native BaseTool marker but keep the request schema,
                # including any modifications made by previous Hooks.
                schema = convert_to_anthropic_tool(tools[-1])
                tools = (*tools[:-1], {**schema, "cache_control": control})
        system_message = context.system_message
        if system is not None and cached.system_message is not system:
            tagged = system.model_copy(update={"content": cached.system_message.content})
            system_message = message_to_dict(tagged)
        return replace(
            context,
            system_message=system_message,
            parameters=dict(cached.model_settings),
            tools=tools,
        )
