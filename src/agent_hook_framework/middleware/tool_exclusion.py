"""Keep tool schemas and execution consistent with the selected model profile."""

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

from ..core import ModelRequestContext, ToolRequestContext
from ._compat import require_supported_deepagents

if TYPE_CHECKING:
    from deepagents import HarnessProfile
    from langchain_core.messages import ToolMessage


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
    def __init__(self, excluded: frozenset[str], profiles: Mapping[str, frozenset[str]] | None = None) -> None:
        self._excluded = excluded
        self._profiles = dict(profiles) if profiles is not None else None

    def _for_model(self, model: str | None) -> frozenset[str]:
        if self._profiles is None:
            return self._excluded
        if model is None or model not in self._profiles:
            raise ValueError("Tool exclusion requires a configured final model identity")
        return self._profiles[model]

    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext:
        excluded = self._for_model(context.model)
        return replace(context, tools=tuple(tool for tool in context.tools if _tool_name(tool) not in excluded))

    async def before_tool(self, context: ToolRequestContext) -> None:
        if context.tool_name in self._for_model(context.model):
            raise ToolExcludedError(context.tool_name, context.tool_call_id)


def _tool_name(schema: dict) -> str | None:
    name = schema.get("name")
    function = schema.get("function")
    if not isinstance(name, str) and isinstance(function, dict):
        name = function.get("name")
    return name if isinstance(name, str) else None


def from_tool_exclusion_profiles(profiles: Mapping[str, "HarnessProfile"]) -> _ToolExclusionHook:
    """Use the same resolved model profile for advertisement and tool calls."""
    require_supported_deepagents()
    return _ToolExclusionHook(frozenset(), {name: profile.excluded_tools for name, profile in profiles.items()})
