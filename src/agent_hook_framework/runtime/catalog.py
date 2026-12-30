"""Capabilities loaded by a Worker, and their resolution for a stored profile."""

import importlib
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from ..core import HookDispatcher
from ..errors import CapabilityUnavailable, HookFailed
from . import registry


@dataclass(frozen=True, slots=True)
class LoadedTool:
    name: str
    native: StructuredTool
    schema: dict[str, Any]
    idempotent: bool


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
        return context


@dataclass(frozen=True, slots=True)
class ResolvedProfile:
    model: str
    instructions: str
    tools: dict[str, LoadedTool]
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

    def resolve(self, spec: dict[str, Any]) -> ResolvedProfile:
        """Resolve everything the profile names, or fail before any of it is used."""
        if spec["model"] not in self.models:
            raise CapabilityUnavailable(f"model {spec['model']} is not installed on the Worker")
        for field, installed in (("skills", self._skills), ("tools", self._tools)):
            for index, name in enumerate(spec[field]):
                if name not in installed:
                    raise CapabilityUnavailable(f"{field}[{index}] {name} is not installed on the Worker")
        hooks = []
        for index, item in enumerate(spec["hooks"]):
            label = f"{item['name']}@{item['version']}"
            cls = self._hooks.get((item["name"], item["version"]))
            if cls is None:
                raise CapabilityUnavailable(f"hooks[{index}] {label} is not installed on the Worker")
            try:
                hooks.append((label, cls(**item["config"])))
            except Exception as exc:
                raise CapabilityUnavailable(
                    f"hooks[{index}] {label} rejects its settings on the Worker: {type(exc).__name__}: {exc}"
                ) from exc
        names = {"temperature": "temperature", "max_output_tokens": "max_tokens"}
        return ResolvedProfile(
            spec["model"],
            "\n\n".join(part for part in (spec["system_prompt"], *(self._skills[name] for name in spec["skills"])) if part),
            {name: self._tools[name] for name in spec["tools"]},
            HookChain(hooks),
            {names[key]: value for key, value in spec["model_settings"].items()},
        )


def _load_tool(item: registry.ToolDefinition) -> LoadedTool:
    import inspect

    function: Callable[..., Any] | None = item.function
    coroutine: Callable[..., Awaitable[Any]] | None = None
    if inspect.iscoroutinefunction(function):
        function, coroutine = None, function
    native = StructuredTool.from_function(
        func=function, coroutine=coroutine, name=item.name, description=item.description,
    )
    return LoadedTool(item.name, native, convert_to_openai_tool(native), item.idempotent)
