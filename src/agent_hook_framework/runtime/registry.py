"""Named capabilities. Only names, versions, and plain settings cross process boundaries."""

import inspect
import json
import sys
import typing
from collections.abc import Callable, Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Protocol

from ..core import ToolContext
from ..errors import ProfileError

HOOK_POINTS = ("before_model", "after_model", "before_tool", "after_tool")
# What a hook does in before_tool, in the order that keeps one hook from bypassing another.
STAGES = ("rewrite", "check", "answer")


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    name: str
    target: Callable[..., Any]  # A function, or a frozen dataclass whose instances are callable.
    description: str
    idempotent: bool
    context_parameter: str | None = None  # Filled by the runtime and hidden from the model.


@dataclass(frozen=True, slots=True)
class ExternalTool:
    """A tool that is described by data instead of a Python signature, such as one offered by an MCP server.

    ``source`` names the builder that the Worker uses to call it. The description and the JSON Schema are stored
    with each run, so the tool does not change under an existing profile.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    source: str
    config: dict[str, Any]
    idempotent: bool = False


class ToolRunner(Protocol):
    """What a source supplies on the Worker for one external tool."""

    def problem(self, arguments: dict[str, Any]) -> str | None:
        """Say why the arguments do not fit, in words that the model can act on."""

    async def call(self, arguments: dict[str, Any]) -> Any:
        """Raise ``ToolError`` for a known failure and ``ToolNotRun`` when the tool certainly did not start."""


HOOKS: dict[tuple[str, int], type] = {}
TOOLS: dict[str, ToolDefinition] = {}
SOURCES: dict[str, Callable[[ExternalTool], ToolRunner]] = {}
SKILLS: dict[str, str] = {}
MODELS: dict[str, Callable[[], Any]] = {}


def _check_name(kind: str, name: object) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ProfileError(f"{kind} name must be a non-empty string")


def _same_origin(left: Any, right: Any) -> bool:
    # A script that is also imported as a module defines the same object twice. Two closures from
    # one factory share a qualified name too, but may behave differently, so they never match.
    return left is right or left.__qualname__ == right.__qualname__ and "<locals>" not in left.__qualname__ and (
        left.__module__ == right.__module__ or "__main__" in (left.__module__, right.__module__)
    )


def _require_frozen_dataclass(label: str, cls: type) -> None:
    if not is_dataclass(cls) or "__dataclass_fields__" not in cls.__dict__ or not cls.__dataclass_params__.frozen:
        raise ProfileError(f"{label} must be a frozen dataclass; put its decorator above @dataclass(frozen=True)")


def _context_parameter(name: str, call: Callable[..., Any]) -> str | None:
    """Find the parameter that receives the ToolContext, rejecting declarations that could not be filled."""
    label, found = f"Tool {name!r}", None
    for parameter in inspect.signature(call).parameters.values():
        annotation = parameter.annotation
        if isinstance(annotation, str):
            if "ToolContext" not in annotation:
                continue
            try:
                annotation = eval(annotation, vars(sys.modules[call.__module__]))  # As typing.get_type_hints does.
            except Exception as exc:
                raise ProfileError(
                    f"{label}: cannot resolve the type of {parameter.name}; import agent and annotate it as agent.ToolContext"
                ) from exc
        if annotation is not ToolContext:
            if _mentions_context(annotation):
                raise ProfileError(f"{label}: annotate {parameter.name} as exactly agent.ToolContext; it is always provided")
            continue
        if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
            raise ProfileError(f"{label}: {parameter.name} must be a normal parameter to receive the ToolContext")
        if found is not None:
            raise ProfileError(f"{label} declares agent.ToolContext twice, as {found} and {parameter.name}; keep one")
        found = parameter.name
    return found


def _mentions_context(annotation: Any) -> bool:
    return annotation is ToolContext or any(_mentions_context(item) for item in typing.get_args(annotation))


def hook(name: str, *, version: int = 1, stage: str | None = None) -> Callable[[type], type]:
    """Register a frozen dataclass under a stable name. Its fields are the settings sent to the Worker.

    ``stage`` says what ``before_tool`` does: ``"rewrite"`` changes arguments, ``"check"`` may refuse the call, and
    ``"answer"`` may respond in place of the tool. Hooks mounted in an order that bypasses a check are then refused. A
    hook may limit this to some tools with an ``applies_to`` attribute or property that lists their names.
    """
    _check_name("Hook", name)
    if type(version) is not int or version < 1:
        raise ProfileError(f"Hook {name!r} version must be a positive integer")
    if stage is not None and stage not in STAGES:
        raise ProfileError(f"Hook {name!r} stage must be one of {', '.join(STAGES)}")

    def register(cls: type) -> type:
        if not isinstance(cls, type):
            raise ProfileError(f"Hook {name!r} must be a class")
        _require_frozen_dataclass(f"Hook {name!r}", cls)
        points = [point for point in HOOK_POINTS if hasattr(cls, point)]
        if not points:
            raise ProfileError(f"Hook {name!r} implements none of {', '.join(HOOK_POINTS)}")
        for point in points:
            if not inspect.iscoroutinefunction(getattr(cls, point)):
                raise ProfileError(f"Hook {name!r}: {point} must be an async method")
        if stage is not None and "before_tool" not in points:
            raise ProfileError(f"Hook {name!r} has a stage but no before_tool")
        existing = HOOKS.get((name, version))
        if existing is not None and not _same_origin(existing, cls):
            raise ProfileError(f"Hook {name}@{version} is already registered by {existing.__module__}.{existing.__qualname__}")
        HOOKS[name, version] = cls
        cls.__agent_hook__ = (name, version)
        cls.__agent_stage__ = stage
        return cls

    return register


def tool(name: str, *, description: str | None = None, idempotent: bool = False) -> Callable:
    """Register a tool. Arguments come from type hints, the description from the docstring.

    Decorate a function, or, when each profile needs its own settings, a frozen dataclass with ``__call__``.
    A parameter annotated as ``ToolContext`` is filled by the runtime, and the model never sees it.
    Set ``idempotent=True`` only when running the tool twice with the same arguments is harmless.
    """
    _check_name("Tool", name)

    def register(target: Callable) -> Callable:
        if isinstance(target, type):
            _require_frozen_dataclass(f"Tool {name!r}", target)
            if not inspect.isfunction(getattr(target, "__call__", None)):
                raise ProfileError(f"Tool {name!r} must implement __call__")
            # Not the class docstring: dataclass fills a missing one with its signature.
            text = description or inspect.getdoc(target.__call__)
        else:
            text = description or inspect.getdoc(target)
        if not text:
            raise ProfileError(f"Tool {name!r} needs a docstring or a description, so the model knows when to use it")
        existing = TOOLS.get(name)
        if existing is not None and not _same_origin(existing.target, target):
            raise ProfileError(f"Tool {name!r} is already registered")
        if "<locals>" in target.__qualname__:
            raise ProfileError(f"Tool {name!r} must be at the top level of a module; use a dataclass tool for settings")
        parameter = _context_parameter(name, target.__call__ if isinstance(target, type) else target)
        TOOLS[name] = ToolDefinition(name, target, text, idempotent, parameter)
        target.__agent_tool__ = name
        return target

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


def check_hook_order(hooks: Sequence[tuple[str, object]]) -> None:
    """Refuse an order in which a call could skip a check, or change after it. ``hooks`` holds pairs of owner and hook.

    Only hooks with a ``stage`` can be judged, and only pairs that handle the same tool matter.
    """
    staged = []
    for owner, item in hooks:
        stage = type(item).__dict__.get("__agent_stage__")
        if stage is None:
            continue
        tools = getattr(item, "applies_to", None)
        if tools is not None:
            # A generator would be empty the next time that the order is checked.
            valid = isinstance(tools, (list, tuple, set, frozenset))
            if not valid or not all(isinstance(name, str) and name.strip() for name in tools):
                raise ProfileError(f"{owner} {type(item).__qualname__}.applies_to must be a list of tool names, or None for all")
            tools = set(tools)
        for earlier_owner, earlier, earlier_stage, earlier_tools in staged:
            if tools is None or earlier_tools is None:
                shared = tools != set() and earlier_tools != set()  # An empty list handles no tool at all.
            else:
                shared = bool(tools & earlier_tools)
            if shared and STAGES.index(stage) < STAGES.index(earlier_stage):
                raise ProfileError(
                    f"{owner} must come before {earlier_owner}: {type(item).__qualname__} ({stage}) has to run before "
                    f"{type(earlier).__qualname__} ({earlier_stage}). The order in before_tool is {', '.join(STAGES)}"
                )
        staged.append((owner, item, stage, tools))


def tool_name(item: object) -> str | None:
    """Return the name that the model will see, or None for something that is not a registered tool."""
    if isinstance(item, str):
        return item
    if isinstance(item, ExternalTool):
        return item.name
    return getattr(item, "__agent_tool__", None) if inspect.isfunction(item) else type(item).__dict__.get("__agent_tool__")


def hook_reference(instance: object, position: int) -> dict[str, Any]:
    """Describe a hook instance as plain data, proving locally that the Worker can rebuild it."""
    cls = type(instance)
    label = f"hooks[{position}] {cls.__qualname__}"
    if isinstance(instance, type):
        raise ProfileError(f"hooks[{position}] is a class; pass an instance such as {instance.__name__}()")
    # Look at the class itself: an undecorated subclass is a different hook.
    identity = cls.__dict__.get("__agent_hook__")
    if identity is None:
        raise ProfileError(f"{label} is not registered; decorate its class with @agent.hook(name)")
    name, version = identity
    return {"name": name, "version": version, "config": _settings(instance, label)}


def tool_reference(item: object, position: int) -> dict[str, Any]:
    """Describe a tool given by name, by its registered function, or as a configured instance."""
    if isinstance(item, str):
        if not item.strip():
            raise ProfileError(f"tools[{position}] must not be empty")
        definition = TOOLS.get(item)
        if definition is not None and isinstance(definition.target, type):
            raise ProfileError(f"tools[{position}] {item} takes settings; pass {definition.target.__name__}(...)")
        return {"name": item, "config": {}}
    if isinstance(item, ExternalTool):
        reference = {field.name: getattr(item, field.name) for field in fields(item)}
        _require_plain(reference, f"tools[{position}] {item.name}")
        return json.loads(json.dumps(reference))
    if isinstance(item, type):
        raise ProfileError(f"tools[{position}] is a class; pass an instance such as {item.__name__}(...)")
    if inspect.isfunction(item):
        if not hasattr(item, "__agent_tool__"):
            raise ProfileError(f"tools[{position}] {item.__name__} is not registered; decorate it with @agent.tool(name)")
        _require_importable(item, f"tools[{position}] {item.__qualname__}")
        return {"name": item.__agent_tool__, "config": {}}
    cls = type(item)
    label = f"tools[{position}] {cls.__qualname__}"
    name = cls.__dict__.get("__agent_tool__")
    if name is None:
        raise ProfileError(f"{label} is not a registered tool; use a name or decorate it with @agent.tool(name)")
    return {"name": name, "config": _settings(item, label)}


def _require_importable(definition: Any, label: str) -> None:
    if definition.__module__ == "__main__" or "<locals>" in definition.__qualname__:
        raise ProfileError(f"{label} must be at the top level of an importable module, not in the script being run")


def _settings(instance: object, label: str) -> dict[str, Any]:
    """Return the dataclass settings after proving that the Worker can rebuild the instance."""
    cls = type(instance)
    _require_importable(cls, label)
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
    return json.loads(encoded)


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
        f"{path} is {type(value).__name__}; settings may only hold text, numbers, booleans, None, lists, "
        "and dictionaries with text keys"
    )
