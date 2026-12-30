"""Framework-independent Hook contracts and dispatcher."""

from .contexts import (
    CallContext,
    ModelCallContext,
    ModelRequestContext,
    ModelResponseContext,
    ToolCallContext,
    ToolContext,
    ToolRequestContext,
    ToolResponseContext,
)
from .dispatcher import (
    AfterModelHook,
    AfterToolHook,
    BeforeModelHook,
    BeforeToolHook,
    HookDispatcher,
)

__all__ = [
    "AfterModelHook",
    "AfterToolHook",
    "BeforeModelHook",
    "BeforeToolHook",
    "CallContext",
    "HookDispatcher",
    "ModelCallContext",
    "ModelRequestContext",
    "ModelResponseContext",
    "ToolCallContext",
    "ToolContext",
    "ToolRequestContext",
    "ToolResponseContext",
]
