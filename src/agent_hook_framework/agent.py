"""Define agents and the capabilities they select by name.

    from agent_hook_framework import agent

    assistant = agent.profile(name="order_support", tools=["lookup_order"])
    result = await assistant.run("Has order A123 arrived?")
"""

from .core import ToolContext
from .errors import (
    AgentError,
    CapabilityUnavailable,
    HookFailed,
    ModelFailed,
    ProfileError,
    RunOutcomeUnknown,
    RuntimeNotConfigured,
    RuntimeUnavailable,
    ToolError,
    ToolFailed,
    TurnLimitExceeded,
)
from .runtime.profile import Agent, RunResult, profile
from .runtime.registry import hook, model, skill, tool

__all__ = [
    "Agent",
    "AgentError",
    "CapabilityUnavailable",
    "HookFailed",
    "ModelFailed",
    "ProfileError",
    "RunOutcomeUnknown",
    "RunResult",
    "RuntimeNotConfigured",
    "RuntimeUnavailable",
    "ToolContext",
    "ToolError",
    "ToolFailed",
    "TurnLimitExceeded",
    "hook",
    "model",
    "profile",
    "skill",
    "tool",
]
