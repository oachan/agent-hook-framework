"""Package the hooks and tools of one capability, so that an agent mounts it as a unit.

A capability is a plain function that takes settings and returns the arguments ``agent.profile()`` expects:

    def payment(limit: int = 100) -> Capability:
        return capability("payment", hooks=[PaymentLimit(limit)], tools=[pay], needs=["before_tool.call:refuse"])

    agent.profile(name="support", **payment())
    agent.profile(name="support", **combine(payment(), skills("skills"), hooks=[Audit()], tools=[lookup_order]))
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .errors import ProfileError
from .runtime.registry import check_hook_order, tool_name


# The same names as in portable_hooks.needs, which works without this package. A test keeps the two equal.
PERMISSIONS = frozenset({
    "before_model.model:read", "before_model.tools:read", "before_model.history:read",
    "before_model.messages:modify", "before_model.system_prompt:modify",
    "before_tool.call:read", "before_tool.arguments:modify", "before_tool.call:refuse",
    "after_tool.result:read", "after_tool.result:modify", "agent.tools:register",
})


class Capability(dict):
    """The ``hooks`` and ``tools`` to mount, and what ``combine()`` needs to explain a conflict.

    It holds no other keys, so it can be passed on with ``**``. Build one with ``capability()``.
    """

    name: str | None = None
    needs: frozenset[str] = frozenset()
    # The named capabilities inside. Combining a combined capability again keeps them apart.
    members: tuple["Capability", ...] = ()


def capability(
    name: str, *, hooks: Sequence[Any] | None = None, tools: Sequence[Any] | None = None, needs: Iterable[str] = (),
) -> Capability:
    """Name a capability. Leave out the half that it does not need.

    ``needs`` lists the platform permissions that it cannot work without, such as ``"before_tool.call:refuse"``. The
    names are in ``PERMISSIONS``.
    """
    if not isinstance(name, str) or not name.strip():
        raise ProfileError("A capability needs a name")
    # A half that is left out stays absent, so that ``profile(hooks=[...], **capability)`` works with a tools-only one.
    halves = {"hooks": hooks, "tools": tools}
    item = Capability({key: _list(f"{name}: {key}", value) for key, value in halves.items() if value is not None})
    item.name, item.needs, item.members = name, _permissions(f"{name}: needs", needs), (item,)
    return item


def combine(
    *capabilities: Mapping[str, Sequence[Any]], hooks: Sequence[Any] = (), tools: Sequence[Any] = (),
    offered: Iterable[str] | None = None,
) -> Capability:
    """Join capabilities in the given order, followed by the agent's own hooks and tools.

    Hooks run in that order. ``ProfileError`` names the capabilities that cannot be mounted like this: two that bring
    the same tool, one that is mounted twice, or hooks whose ``stage`` shows that one would bypass the other.

    ``offered`` lists the permissions that the platform grants. A capability that needs any other is refused. Leave it
    out for ``agent.profile()`` of this package, which grants them all.
    """
    members: list[Capability] = []
    all_hooks: list[tuple[str, Any]] = []
    all_tools: list[tuple[str, Any]] = []
    for position, item in enumerate(capabilities):
        if not isinstance(item, dict) or not set(item) <= {"hooks", "tools"}:
            raise TypeError(f"capabilities[{position}] must be a capability holding only hooks and tools")
        inside = item.members if isinstance(item, Capability) else ()
        members += inside
        for key, found in (("hooks", all_hooks), ("tools", all_tools)):
            for entry in item.get(key, ()):
                owner = next((part.name for part in inside if any(entry is other for other in part.get(key, ()))), None)
                found.append((owner or f"capabilities[{position}]", entry))
    all_hooks += [(f"hooks[{index}]", hook) for index, hook in enumerate(hooks)]
    all_tools += [(f"tools[{index}]", tool) for index, tool in enumerate(tools)]

    if offered is not None:
        granted = _permissions("offered", offered)
        for item in members:
            if missing := sorted(item.needs - granted):
                raise ProfileError(f"{item.name} cannot be enabled; the platform does not offer {', '.join(missing)}")
    _check_repeats(members)
    _check_tool_names(all_tools)
    check_hook_order(all_hooks)

    result = Capability(hooks=[hook for _, hook in all_hooks], tools=[tool for _, tool in all_tools])
    result.members = tuple(members)
    return result


def _check_repeats(members: Sequence[Capability]) -> None:
    """Refuse a capability that is mounted twice. The same one with other settings is fine, unless its tools collide."""
    for index, item in enumerate(members):
        for earlier in members[:index]:
            if item.name == earlier.name and _equal(item, earlier, "hooks") and _equal(item, earlier, "tools"):
                raise ProfileError(f"{item.name} is mounted twice; keep one")


def _equal(left: Capability, right: Capability, key: str) -> bool:
    mine, other = left.get(key, ()), right.get(key, ())
    return len(mine) == len(other) and all(type(a) is type(b) and a == b for a, b in zip(mine, other))


def _check_tool_names(tools: Sequence[tuple[str, Any]]) -> None:
    owners: dict[str, str] = {}
    for owner, item in tools:
        name = tool_name(item)
        if name is None:
            continue  # agent.profile() explains what is wrong with it.
        if name in owners:
            raise ProfileError(f"{owners[name]} and {owner} both provide the tool {name!r}; keep one")
        owners[name] = owner


def _list(label: str, value: Any) -> list[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ProfileError(f"{label} must be a list")
    return list(value)


def _permissions(label: str, value: Any) -> frozenset[str]:
    # A mapping such as {permission: False} would grant what it means to deny.
    names = None if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable) else list(value)
    if names is None or not all(isinstance(name, str) and name.strip() for name in names):
        raise ProfileError(f"{label} must be a list of permission names")
    if unknown := sorted(set(names) - PERMISSIONS):
        raise ProfileError(f"{label}: unknown permissions {', '.join(unknown)}; see capabilities.PERMISSIONS")
    return frozenset(names)
