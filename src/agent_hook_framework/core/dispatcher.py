"""Run registered Hooks in order on isolated call contexts."""

import json
from collections.abc import Awaitable, Callable, Iterable
from copy import deepcopy
from dataclasses import replace
from typing import Any, Protocol, TypeVar, runtime_checkable

from ..errors import ToolError
from .contexts import CallContext, ModelRequestContext, ModelResponseContext, ToolRequestContext, ToolResponseContext


@runtime_checkable
class BeforeModelHook(Protocol):
    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext | None: ...


@runtime_checkable
class AfterModelHook(Protocol):
    async def after_model(self, context: ModelResponseContext) -> ModelResponseContext | None: ...


@runtime_checkable
class BeforeToolHook(Protocol):
    async def before_tool(self, context: ToolRequestContext) -> ToolRequestContext | ToolResponseContext | None:
        """Return ``context.respond(result)`` or raise ``ToolError`` to answer the call without running the tool."""


@runtime_checkable
class AfterToolHook(Protocol):
    async def after_tool(self, context: ToolResponseContext) -> ToolResponseContext | None: ...


ContextT = TypeVar("ContextT", bound=CallContext)


class HookDispatcher:
    def __init__(
        self,
        hooks: Iterable[BeforeModelHook | AfterModelHook | BeforeToolHook | AfterToolHook] = (),
    ) -> None:
        registered = tuple(hooks)
        self._before_model = tuple(
            hook.before_model for hook in registered if isinstance(hook, BeforeModelHook)
        )
        self._after_model = tuple(
            hook.after_model for hook in registered if isinstance(hook, AfterModelHook)
        )
        self._before_tool = tuple(
            hook.before_tool for hook in registered if isinstance(hook, BeforeToolHook)
        )
        self._after_tool = tuple(
            hook.after_tool for hook in registered if isinstance(hook, AfterToolHook)
        )

    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext:
        return await self._dispatch(context, self._before_model, ModelRequestContext, "before_model")

    async def after_model(self, context: ModelResponseContext) -> ModelResponseContext:
        return await self._dispatch(context, self._after_model, ModelResponseContext, "after_model")

    async def before_tool(self, context: ToolRequestContext) -> ToolRequestContext | ToolResponseContext:
        """Prepare the call. A ``ToolResponseContext`` means that a hook answered it: skip the tool, keep ``after_tool``."""
        current = context
        for hook in self._before_tool:
            try:
                answer = await self._dispatch(current, [hook], (ToolRequestContext, ToolResponseContext), "before_tool")
            except ToolError as exc:
                answer = replace(current.respond(str(exc)), result_metadata={"status": "error"})
            if isinstance(answer, ToolResponseContext):
                # Checked here, while it is still known which hook answered.
                json.dumps(answer.result, allow_nan=False)
                metadata = {**(answer.result_metadata or {}), "tool_executed": False}
                return replace(answer, tool_name=current.tool_name, arguments=current.arguments, result_metadata=metadata)
            current = answer
        return deepcopy(context) if current is context else current

    async def after_tool(self, context: ToolResponseContext) -> ToolResponseContext:
        current = deepcopy(context)
        for hook in self._after_tool:
            current = await self._dispatch(current, [hook], ToolResponseContext, "after_tool")
            # Checked after each hook, so that the next one never reads other arguments.
            if current.arguments is None:  # The hook built its own response.
                current = replace(current, arguments=deepcopy(context.arguments))
            elif not _same(current.arguments, context.arguments):
                raise ValueError("after_tool cannot change the arguments; the call is already over")
        return current

    @staticmethod
    async def _dispatch(
        context: ContextT,
        hooks: Iterable[Callable[[ContextT], Awaitable[ContextT | None]]],
        context_type: type[ContextT] | tuple[type[CallContext], ...],
        hook_point: str,
    ) -> ContextT:
        current = deepcopy(context)
        for hook in hooks:
            # Event hooks return None. A copy keeps their observations from mutating the pipeline.
            result = await hook(deepcopy(current))
            if result is None:
                continue
            if not isinstance(result, context_type):
                types = context_type if isinstance(context_type, tuple) else (context_type,)
                raise TypeError(f"{hook_point} must return {', '.join(item.__name__ for item in types)} or None")
            if result._identity() != context._identity():
                raise ValueError(f"{hook_point} cannot change call identifiers")
            current = result
        return current


def _same(left: Any, right: Any) -> bool:
    """Compare plain data. Unlike ``==``, tell 1, 1.0, and True apart."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(map(_same, left, right))
    return left is right or left == right
