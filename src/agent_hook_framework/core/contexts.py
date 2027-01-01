"""Typed contexts for model and tool calls."""

from dataclasses import dataclass, field, replace
from typing import Any


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolContext:
    """What a tool may know about its call. Declare a parameter of this type and the runtime fills it in."""

    run_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class CallContext:
    """Identifiers of one call. Hooks can read them but not change them."""

    # The Temporal run. A long task continues under a new one, so never use it as a key for stored data.
    execution_id: str | None = None
    agent_id: str | None = None
    invocation_id: str | None = None
    # The task: the same value as RunResult.run_id. None outside agent.profile().
    run_id: str | None = None

    def _identity(self) -> tuple[str | None, ...]:
        return self.execution_id, self.agent_id, self.invocation_id, self.run_id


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
    session_id: str | None = field(default=None, kw_only=True)

    @property
    def tool_names(self) -> tuple[str, ...]:
        """The names of the tools that this request offers to the model."""
        names = (schema["function"].get("name") if isinstance(schema.get("function"), dict) else schema.get("name")
                 for schema in self.tools)
        return tuple(name for name in names if name)

    def append_system_text(self, text: str) -> "ModelRequestContext":
        """Return a copy whose system message ends with ``text`` as its own paragraph."""
        message = self.system_message
        if message is None:
            return replace(self, system_message={"type": "system", "data": {"content": text}})
        content = message["data"]["content"]
        if isinstance(content, str):
            content = f"{content}\n\n{text}" if content else text
        else:
            content = [*content, {"type": "text", "text": f"\n\n{text}"}]
        return replace(self, system_message={**message, "data": {**message["data"], "content": content}})

    def _identity(self) -> tuple[str | None, ...]:
        return self.execution_id, self.agent_id, self.invocation_id, self.run_id, self.session_id


@dataclass(frozen=True, slots=True)
class ModelResponseContext(ModelCallContext):
    """Serialized output and provider details for one model invocation."""

    response: dict[str, Any] | None
    tool_calls: tuple[dict[str, Any], ...] = ()
    usage: dict[str, Any] | None = None
    provider_metadata: dict[str, Any] | None = None
    refusal: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    model: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallContext(CallContext):
    """Tool routing information and the identifiers supplied by the caller."""

    tool_name: str
    tool_call_id: str
    invocation_id: str = field()
    model: str | None = None

    def _identity(self) -> tuple[str | None, ...]:
        return self.execution_id, self.agent_id, self.invocation_id, self.run_id, self.tool_call_id, self.model


@dataclass(frozen=True, slots=True)
class ToolRequestContext(ToolCallContext):
    arguments: dict[str, Any]

    def respond(self, result: Any) -> "ToolResponseContext":
        """Answer the call without running the tool: return this from ``before_tool``."""
        return ToolResponseContext(
            result, {"status": "success"}, tool_name=self.tool_name, tool_call_id=self.tool_call_id, model=self.model,
            execution_id=self.execution_id, agent_id=self.agent_id, invocation_id=self.invocation_id, run_id=self.run_id,
            arguments=self.arguments,
        )


@dataclass(frozen=True, slots=True)
class ToolResponseContext(ToolCallContext):
    result: Any
    result_metadata: dict[str, Any] | None = None
    # The arguments of the call after every before_tool hook. They are not yet converted to the types of the tool, and
    # defaults that the model left out are absent. Hooks can read them but not change them.
    arguments: dict[str, Any] | None = field(default=None, kw_only=True)
