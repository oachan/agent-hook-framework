"""Named capabilities. Only names, versions, and plain settings cross process boundaries."""

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from ..errors import ProfileError

HOOK_POINTS = ("before_model", "after_model", "before_tool", "after_tool")


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    function: Callable[..., Any]
    description: str | None
    idempotent: bool


HOOKS: dict[tuple[str, int], type] = {}
TOOLS: dict[str, ToolDefinition] = {}
SKILLS: dict[str, str] = {}
MODELS: dict[str, Callable[[], Any]] = {}


def _check_name(kind: str, name: object) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ProfileError(f"{kind} name must be a non-empty string")


def _same_origin(left: Any, right: Any) -> bool:
    # A script that is also imported as a module defines the same object twice.
    return left.__qualname__ == right.__qualname__ and (
        left.__module__ == right.__module__ or "__main__" in (left.__module__, right.__module__)
    )


def hook(name: str, *, version: int = 1) -> Callable[[type], type]:
    """Register a frozen dataclass under a stable name. Its fields are the settings sent to the Worker."""
    _check_name("Hook", name)
    if type(version) is not int or version < 1:
        raise ProfileError(f"Hook {name!r} version must be a positive integer")

    def register(cls: type) -> type:
        if not isinstance(cls, type) or not is_dataclass(cls) or "__dataclass_fields__" not in cls.__dict__:
            raise ProfileError(f"Hook {name!r} must be a dataclass; place @agent.hook above @dataclass(frozen=True)")
        if not cls.__dataclass_params__.frozen:
            raise ProfileError(f"Hook {name!r} must use @dataclass(frozen=True)")
        points = [point for point in HOOK_POINTS if hasattr(cls, point)]
        if not points:
            raise ProfileError(f"Hook {name!r} implements none of {', '.join(HOOK_POINTS)}")
        for point in points:
            if not inspect.iscoroutinefunction(getattr(cls, point)):
                raise ProfileError(f"Hook {name!r}: {point} must be an async method")
        existing = HOOKS.get((name, version))
        if existing is not None and not _same_origin(existing, cls):
            raise ProfileError(f"Hook {name}@{version} is already registered by {existing.__module__}.{existing.__qualname__}")
        HOOKS[name, version] = cls
        cls.__agent_hook__ = (name, version)
        return cls

    return register


def tool(name: str, *, description: str | None = None, idempotent: bool = False) -> Callable:
    """Register a function as a tool. Arguments come from its type hints, the description from its docstring.

    Set ``idempotent=True`` only when running the tool twice with the same arguments is harmless.
    """
    _check_name("Tool", name)

    def register(function: Callable) -> Callable:
        if not (description or inspect.getdoc(function)):
            raise ProfileError(f"Tool {name!r} needs a description or a docstring")
        existing = TOOLS.get(name)
        if existing is not None and not _same_origin(existing.function, function):
            raise ProfileError(f"Tool {name!r} is already registered")
        TOOLS[name] = ToolDefinition(name, function, description, idempotent)
        return function

    return register


def skill(name: str, instructions: str) -> None:
    """Register reusable instructions that a profile can select by name."""
    _check_name("Skill", name)
    if not isinstance(instructions, str) or not instructions.strip():
        raise ProfileError(f"Skill {name!r} needs instructions")
    if SKILLS.get(name, instructions) != instructions:
        raise ProfileError(f"Skill {name!r} is already registered with different instructions")
    SKILLS[name] = instructions


def model(name: str) -> Callable:
    """Register a factory returning a LangChain chat model. The Worker calls it once at startup."""
    _check_name("Model", name)

    def register(factory: Callable[[], Any]) -> Callable[[], Any]:
        existing = MODELS.get(name)
        if existing is not None and not _same_origin(existing, factory):
            raise ProfileError(f"Model {name!r} is already registered")
        MODELS[name] = factory
        return factory

    return register


def hook_reference(instance: object, position: int) -> dict[str, Any]:
    """Describe a hook instance as plain data, proving locally that the Worker can rebuild it."""
    cls = type(instance)
    label = f"hooks[{position}] {cls.__qualname__}"
    # Look at the class itself: an undecorated subclass is a different hook.
    identity = cls.__dict__.get("__agent_hook__")
    if identity is None:
        raise ProfileError(f"{label} is not registered; decorate its class with @agent.hook(name)")
    if cls.__module__ == "__main__" or "<locals>" in cls.__qualname__:
        raise ProfileError(f"{label} must be defined at the top level of an importable module so the Worker can load it")
    config = {item.name: getattr(instance, item.name) for item in fields(cls) if item.init}
    for key, value in config.items():
        _require_plain(value, f"{label}.{key}")
    encoded = json.dumps(config, allow_nan=False)
    try:
        rebuilt = cls(**json.loads(encoded))
    except Exception as exc:
        raise ProfileError(f"{label} cannot be rebuilt from its settings: {type(exc).__name__}: {exc}") from exc
    if any(getattr(rebuilt, key) != value for key, value in config.items()):
        raise ProfileError(f"{label} changes its settings when rebuilt")
    name, version = identity
    return {"name": name, "version": version, "config": json.loads(encoded)}


def _require_plain(value: Any, path: str) -> None:
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if value != value or value in (float("inf"), float("-inf")):
            raise ProfileError(f"{path} must be a finite number")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _require_plain(item, f"{path}[{index}]")
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for key, item in value.items():
            _require_plain(item, f"{path}[{key!r}]")
        return
    raise ProfileError(
        f"{path} is {type(value).__name__}; hook settings may only hold text, numbers, booleans, None, lists, "
        "and dictionaries with text keys"
    )
