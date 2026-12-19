"""Register the supported Deep Agents middleware classes."""

from collections.abc import Mapping
from typing import TYPE_CHECKING

from ..core import AfterModelHook, BeforeModelHook
from ._compat import require_supported_anthropic, require_supported_deepagents
from .model_refusal import _ModelRefusalHook
from .prompt_caching import _AnthropicPromptCachingHook
from .tool_exclusion import _ToolExclusionHook
from .unsupported_content import _UnsupportedContentHook

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.tools import BaseTool


def from_middleware(
    middleware: object, *, models: Mapping[str, "BaseChatModel"],
    registered_tools: Mapping[str, "BaseTool"] | None = None,
) -> BeforeModelHook | AfterModelHook:
    """Register a known middleware against the configured model instances."""
    require_supported_deepagents()

    from deepagents.middleware import UnsupportedContentMiddleware

    if type(middleware) is UnsupportedContentMiddleware:
        return _UnsupportedContentHook(middleware, models)

    from deepagents.middleware._tool_exclusion import _ToolExclusionMiddleware

    if type(middleware) is _ToolExclusionMiddleware:
        return _ToolExclusionHook(middleware._excluded)

    from langchain.agents.middleware import ModelRefusalMiddleware

    if type(middleware) is ModelRefusalMiddleware:
        return _ModelRefusalHook()

    from deepagents.middleware._prompt_caching import _LazyAnthropicPromptCachingMiddleware
    from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware

    if type(middleware) in {AnthropicPromptCachingMiddleware, _LazyAnthropicPromptCachingMiddleware}:
        require_supported_anthropic()
        if type(middleware) is _LazyAnthropicPromptCachingMiddleware:
            middleware = AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore")
        return _AnthropicPromptCachingHook(middleware, models, registered_tools or {})
    raise TypeError(f"Unsupported middleware {type(middleware).__qualname__}")
