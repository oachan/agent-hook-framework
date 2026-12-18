"""Framework-independent Hook contracts for model and tool calls."""

from collections.abc import Awaitable, Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar, runtime_checkable


@dataclass(frozen=True, slots=True, kw_only=True)
class CallContext:
    execution_id: str | None = None
    agent_id: str | None = None
    invocation_id: str | None = None

    def _identity(self) -> tuple[str | None, ...]:
        return self.execution_id, self.agent_id, self.invocation_id


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelCallContext(CallContext):
    """Shared fields for the model request and response."""


@dataclass(frozen=True, slots=True)
class ModelRequestContext(ModelCallContext):
    """One model request projection, with serialized messages and model capabilities."""

    model: str
    capability_profile: dict[str, Any]
    messages: tuple[dict[str, Any], ...]
    system_message: dict[str, Any] | None = None
    tools: tuple[dict[str, Any], ...] = ()
    parameters: dict[str, Any] | None = None
    provider_extensions: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ModelResponseContext(ModelCallContext):
    """Serialized output and provider details for one model invocation."""

    response: dict[str, Any] | None
    tool_calls: tuple[dict[str, Any], ...] = ()
    usage: dict[str, Any] | None = None
    provider_metadata: dict[str, Any] | None = None
    refusal: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallContext(CallContext):
    """Tool routing information and the identifiers supplied by the caller."""

    tool_name: str
    tool_call_id: str
    invocation_id: str = field()

    def _identity(self) -> tuple[str | None, ...]:
        return self.execution_id, self.agent_id, self.invocation_id, self.tool_call_id


@dataclass(frozen=True, slots=True)
class ToolRequestContext(ToolCallContext):
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolResponseContext(ToolCallContext):
    result: Any
    result_metadata: dict[str, Any] | None = None


@runtime_checkable
class BeforeModelHook(Protocol):
    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext | None: ...


@runtime_checkable
class AfterModelHook(Protocol):
    async def after_model(self, context: ModelResponseContext) -> ModelResponseContext | None: ...


@runtime_checkable
class BeforeToolHook(Protocol):
    async def before_tool(self, context: ToolRequestContext) -> ToolRequestContext | None: ...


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

    async def before_tool(self, context: ToolRequestContext) -> ToolRequestContext:
        return await self._dispatch(context, self._before_tool, ToolRequestContext, "before_tool")

    async def after_tool(self, context: ToolResponseContext) -> ToolResponseContext:
        return await self._dispatch(context, self._after_tool, ToolResponseContext, "after_tool")

    @staticmethod
    async def _dispatch(
        context: ContextT,
        hooks: Iterable[Callable[[ContextT], Awaitable[ContextT | None]]],
        context_type: type[ContextT],
        hook_point: str,
    ) -> ContextT:
        current = deepcopy(context)
        for hook in hooks:
            # Event hooks return None. A copy keeps their observations from mutating the pipeline.
            result = await hook(deepcopy(current))
            if result is None:
                continue
            if not isinstance(result, context_type):
                raise TypeError(f"{hook_point} must return {context_type.__name__} or None")
            if result._identity() != context._identity():
                raise ValueError(f"{hook_point} cannot change call identifiers")
            current = result
        return current
