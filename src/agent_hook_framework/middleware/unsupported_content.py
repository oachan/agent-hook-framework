"""Project model-compatible content while preserving the original history."""

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from ..core import ModelRequestContext
from ._compat import select_model

if TYPE_CHECKING:
    from deepagents.middleware import UnsupportedContentMiddleware
    from langchain_core.language_models import BaseChatModel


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
            model=select_model(context, self._models),
            messages=messages_from_dict(context.messages),
        )
        filtered = self._middleware._filter_request(request)
        if filtered is request:
            return context
        return replace(context, messages=tuple(messages_to_dict(filtered.messages)))
