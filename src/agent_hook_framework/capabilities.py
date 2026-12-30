"""Package the hooks and tools of one capability, so that an agent mounts it as a unit.

A capability is a plain function that takes settings and returns the arguments ``agent.profile()`` expects:

    agent.profile(name="support", **skills(order_skills))
    agent.profile(name="support", **combine(skills(order_skills), hooks=[Audit()], tools=[lookup_order]))
"""

from collections.abc import Sequence
from typing import Any, TypedDict


class Capability(TypedDict, total=False):
    """Leave out the half that a capability does not need."""

    hooks: list[Any]
    tools: list[Any]


def combine(*capabilities: Capability, hooks: Sequence[Any] = (), tools: Sequence[Any] = ()) -> Capability:
    """Join capabilities in the given order, followed by the agent's own hooks and tools.

    Hooks run in that order. ``agent.profile()`` rejects two tools with the same name, so nothing is replaced silently.
    """
    for position, item in enumerate(capabilities):
        if not isinstance(item, dict) or not set(item) <= {"hooks", "tools"}:
            raise TypeError(f"capabilities[{position}] must be a capability holding only hooks and tools")
    return {
        "hooks": [hook for item in capabilities for hook in item.get("hooks", ())] + list(hooks),
        "tools": [tool for item in capabilities for tool in item.get("tools", ())] + list(tools),
    }
