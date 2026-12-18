"""Version-locked adapters for explicitly supported Deep Agents middleware."""

from collections.abc import Mapping
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from .core import BeforeModelHook, ModelRequestContext, ToolRequestContext

if TYPE_CHECKING:
    from deepagents.middleware import UnsupportedContentMiddleware
    from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import ToolMessage

SUPPORTED_DEEPAGENTS_VERSION = "0.7.53"
SUPPORTED_ANTHROPIC_VERSION = "1.9.1"


def _require_supported_deepagents() -> None:
    try:
        installed = version("deepagents")
    except PackageNotFoundError as exc:
        raise ValueError("Install the deepagents extra before registering its adapter") from exc
    if installed != SUPPORTED_DEEPAGENTS_VERSION:
        raise ValueError(
            f"Unsupported Deep Agents version {installed}; expected {SUPPORTED_DEEPAGENTS_VERSION}"
        )


def from_middleware(
    middleware: object, *, models: Mapping[str, "BaseChatModel"]
) -> BeforeModelHook:
    """Register a known middleware against the configured model instances."""
    _require_supported_deepagents()

    from deepagents.middleware import UnsupportedContentMiddleware

    if type(middleware) is UnsupportedContentMiddleware:
        return _UnsupportedContentHook(middleware, models)

    from deepagents.middleware._tool_exclusion import _ToolExclusionMiddleware

    if type(middleware) is _ToolExclusionMiddleware:
        return _ToolExclusionHook(middleware._excluded)

    from deepagents.middleware._prompt_caching import _LazyAnthropicPromptCachingMiddleware
    from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware

    if type(middleware) in {AnthropicPromptCachingMiddleware, _LazyAnthropicPromptCachingMiddleware}:
        installed = version("langchain-anthropic")
        if installed != SUPPORTED_ANTHROPIC_VERSION:
            raise ValueError(
                f"Unsupported langchain-anthropic version {installed}; expected {SUPPORTED_ANTHROPIC_VERSION}"
            )
        if type(middleware) is _LazyAnthropicPromptCachingMiddleware:
            middleware = AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore")
        return _AnthropicPromptCachingHook(middleware, models)
    raise TypeError(f"Unsupported middleware {type(middleware).__qualname__}")


def _select_model(
    context: ModelRequestContext, models: Mapping[str, "BaseChatModel"]
) -> "BaseChatModel":
    try:
        model = models[context.model]
    except KeyError as exc:
        raise ValueError(f"Model {context.model!r} is absent from the Worker model registry") from exc
    if (model.profile or {}) != context.capability_profile:
        raise ValueError(f"Capability profile for {context.model!r} differs from the selected model")
    return model


class _UnsupportedContentHook:
    def __init__(
        self,
        middleware: "UnsupportedContentMiddleware",
        models: Mapping[str, "BaseChatModel"],
    ) -> None:
        self._middleware = middleware
        self._models = dict(models)

    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext:
        from langchain.agents.middleware.types import ModelRequest
        from langchain_core.messages import messages_from_dict, messages_to_dict

        # The pinned filter reads model and messages only. Using the actual model
        # keeps provider-specific checks, while the remaining request stays in Core.
        request = ModelRequest(
            model=_select_model(context, self._models),
            messages=messages_from_dict(context.messages),
        )
        filtered = self._middleware._filter_request(request)
        if filtered is request:
            return context
        return replace(context, messages=tuple(messages_to_dict(filtered.messages)))


class _AnthropicPromptCachingHook:
    def __init__(
        self,
        middleware: "AnthropicPromptCachingMiddleware",
        models: Mapping[str, "BaseChatModel"],
    ) -> None:
        self._middleware = middleware
        self._models = dict(models)

    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext:
        from langchain.agents.middleware.types import ModelRequest
        from langchain_core.messages import message_to_dict, messages_from_dict

        system = None
        if context.system_message is not None:
            (system,) = messages_from_dict([context.system_message])
        request = ModelRequest(
            model=_select_model(context, self._models),
            messages=messages_from_dict(context.messages),
            system_message=system,
            tools=list(context.tools),
            model_settings=context.parameters,
        )
        if not self._middleware._should_apply_caching(request):
            return context
        cached = self._middleware._apply_caching(request)
        system_message = context.system_message
        if system is not None and cached.system_message is not system:
            tagged = system.model_copy(update={"content": cached.system_message.content})
            system_message = message_to_dict(tagged)
        return replace(
            context,
            system_message=system_message,
            parameters=dict(cached.model_settings),
        )


class ToolExcludedError(RuntimeError):
    """A rejected tool call that the executor can turn into a normal tool result."""

    def __init__(self, tool_name: str, tool_call_id: str) -> None:
        super().__init__(f"Error: {tool_name} is not available.")
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id

    def to_tool_message(self) -> "ToolMessage":
        from langchain_core.messages import ToolMessage

        return ToolMessage(content=str(self), name=self.tool_name, tool_call_id=self.tool_call_id, status="error")


class _ToolExclusionHook:
    def __init__(self, excluded: frozenset[str]) -> None:
        self._excluded = excluded

    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext:
        kept = []
        for tool in context.tools:
            function = tool.get("function")
            name = tool.get("name")
            if not isinstance(name, str) and isinstance(function, dict):
                name = function.get("name")
            if not isinstance(name, str) or name not in self._excluded:
                kept.append(tool)
        return replace(context, tools=tuple(kept))

    async def before_tool(self, context: ToolRequestContext) -> None:
        if context.tool_name in self._excluded:
            raise ToolExcludedError(context.tool_name, context.tool_call_id)
