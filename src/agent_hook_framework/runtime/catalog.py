"""Capabilities loaded by a Worker, and their resolution for a stored profile."""

import importlib
import inspect
import typing
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any


from langchain_core.language_models import BaseChatModel
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from ..core import HookDispatcher, ToolContext, ToolResponseContext
from ..errors import CapabilityUnavailable, HookFailed
from . import registry

_MISSING = "is not installed on the Worker; start it with --app <the module that registers it>"


@dataclass(frozen=True, slots=True)
class LoadedTool:
    name: str
    native: StructuredTool
    schema: dict[str, Any]
    idempotent: bool

    def problem(self, arguments: dict[str, Any]) -> str | None:
        """Say why the arguments do not fit, in words that the model can act on."""
        unknown = set(arguments) - set(self.native.args)
        if unknown:
            return f"{self.name} does not accept {', '.join(sorted(unknown))}."
        try:
            self.native.args_schema.model_validate(arguments)
        except ValidationError as exc:
            problems = "; ".join(f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in exc.errors())
            return f"invalid arguments for {self.name}. {problems}"
        return None

    async def call(self, arguments: dict[str, Any]) -> Any:
        return await self.native.ainvoke(arguments)


@dataclass(frozen=True, slots=True)
class LoadedExternalTool:
    name: str
    schema: dict[str, Any]
    idempotent: bool
    runner: registry.ToolRunner

    def problem(self, arguments: dict[str, Any]) -> str | None:
        return self.runner.problem(arguments)

    async def call(self, arguments: dict[str, Any]) -> Any:
        return await self.runner.call(arguments)


class HookChain:
    """The dispatcher interface over named hooks, reporting which one failed and where."""

    def __init__(self, hooks: Iterable[tuple[str, object]]) -> None:
        self._hooks = [(label, HookDispatcher([hook])) for label, hook in hooks]

    async def before_model(self, context):
        return await self._run("before_model", context)

    async def after_model(self, context):
        return await self._run("after_model", context)

    async def before_tool(self, context):
        return await self._run("before_tool", context)

    async def after_tool(self, context):
        return await self._run("after_tool", context)

    async def _run(self, point: str, context):
        for label, dispatcher in self._hooks:
            try:
                context = await getattr(dispatcher, point)(context)
            except Exception as exc:
                raise HookFailed(
                    f"{label} failed in {point}: {type(exc).__name__}: {exc}", hook=label, point=point
                ) from exc
            if point == "before_tool" and isinstance(context, ToolResponseContext):
                break  # This hook answered the call.
        return context


@dataclass(frozen=True, slots=True)
class ResolvedProfile:
    model: str
    instructions: str
    tools: dict[str, LoadedTool | LoadedExternalTool]
    hooks: HookChain
    parameters: dict[str, Any]


class Catalog:
    def __init__(self, modules: Iterable[str]) -> None:
        for module in modules:
            importlib.import_module(module)
        if not registry.MODELS:
            raise ValueError("The loaded application modules register no model; use @agent.model(name)")
        self.models: dict[str, BaseChatModel] = {name: build() for name, build in registry.MODELS.items()}
        self._tools = {name: _load_tool(item) for name, item in registry.TOOLS.items()}
        self._skills = dict(registry.SKILLS)
        self._hooks = dict(registry.HOOKS)

    def resolve(self, spec: dict[str, Any], run_id: str) -> ResolvedProfile:
        """Resolve everything the profile names for one run, or fail before any of it is used."""
        if spec["model"] not in self.models:
            raise CapabilityUnavailable(f"model {spec['model']} {_MISSING}")
        for index, name in enumerate(spec["skills"]):
            if name not in self._skills:
                raise CapabilityUnavailable(f"skills[{index}] {name} {_MISSING}")
        tools = {}
        for index, item in enumerate(spec["tools"]):
            if "source" in item:
                tools[item["name"]] = self._external(item, f"tools[{index}] {item['name']}")
                continue
            loaded = self._tools.get(item["name"])
            if loaded is None:
                raise CapabilityUnavailable(f"tools[{index}] {item['name']} {_MISSING}")
            definition = registry.TOOLS[item["name"]]
            call = definition.target
            if isinstance(call, type):
                call = self._build(call, item["config"], f"tools[{index}] {item['name']}").__call__
            if definition.context_parameter:
                call = _bind_context(call, definition.context_parameter, ToolContext(run_id=run_id))
            if call is not definition.target:
                loaded = replace(loaded, native=_native(item["name"], call, loaded.native.description, loaded.native.args_schema))
            tools[item["name"]] = loaded
        hooks = []
        for index, item in enumerate(spec["hooks"]):
            label = f"{item['name']}@{item['version']}"
            cls = self._hooks.get((item["name"], item["version"]))
            if cls is None:
                raise CapabilityUnavailable(f"hooks[{index}] {label} {_MISSING}")
            hooks.append((label, self._build(cls, item["config"], f"hooks[{index}] {label}")))
        names = {"temperature": "temperature", "max_output_tokens": "max_tokens"}
        return ResolvedProfile(
            spec["model"],
            "\n\n".join(part for part in (spec["system_prompt"], *(self._skills[name] for name in spec["skills"])) if part),
            tools,
            HookChain(hooks),
            {names[key]: value for key, value in spec["model_settings"].items()},
        )

    @staticmethod
    def _external(reference: dict[str, Any], label: str) -> LoadedExternalTool:
        item = registry.ExternalTool(**reference)
        source = registry.SOURCES.get(item.source)
        if source is None:
            raise CapabilityUnavailable(f"{label}: tool source {item.source} {_MISSING}")
        schema = {"name": item.name, "description": item.description, "parameters": item.parameters}
        return LoadedExternalTool(
            item.name, {"type": "function", "function": schema}, item.idempotent, source(item),
        )

    @staticmethod
    def _build(cls: type, config: dict[str, Any], label: str) -> Any:
        try:
            return cls(**config)
        except Exception as exc:
            raise CapabilityUnavailable(
                f"{label} rejects its settings on the Worker: {type(exc).__name__}: {exc}"
            ) from exc


def _load_tool(item: registry.ToolDefinition) -> LoadedTool:
    call = item.target
    if isinstance(call, type):
        # Only the signature is read here; each run builds the instance from its own settings.
        call = call.__call__.__get__(object.__new__(call))
    if item.context_parameter:
        call = _bind_context(call, item.context_parameter, None)
    native = _native(item.name, call, item.description)
    return LoadedTool(item.name, native, convert_to_openai_tool(native), item.idempotent)


def _bind_context(call: Callable[..., Any], parameter: str, context: ToolContext | None) -> Callable[..., Any]:
    """Fill the context parameter and remove it from the signature, so that no schema or caller can reach it."""
    if inspect.iscoroutinefunction(call):
        async def bound(**arguments: Any) -> Any:
            return await call(**arguments, **{parameter: context})
    else:
        def bound(**arguments: Any) -> Any:
            return call(**arguments, **{parameter: context})
    hints = typing.get_type_hints(call, include_extras=True)
    hints.pop(parameter)
    signature = inspect.signature(call)
    bound.__annotations__ = hints
    bound.__signature__ = signature.replace(parameters=[
        item.replace(annotation=hints.get(name, item.annotation))
        for name, item in signature.parameters.items() if name != parameter
    ])
    return bound


def _native(name: str, call: Callable[..., Any], description: str, args_schema: Any = None) -> StructuredTool:
    asynchronous = inspect.iscoroutinefunction(call)
    return StructuredTool.from_function(
        func=None if asynchronous else call, coroutine=call if asynchronous else None,
        name=name, description=description, args_schema=args_schema,
    )
