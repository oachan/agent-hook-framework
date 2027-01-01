"""Validated, immutable agent definitions."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..errors import ProfileError
from .registry import check_hook_order, hook_reference, tool_reference

DEFAULT_MODEL = "default"
DEFAULT_MAX_TURNS = 8


@dataclass(frozen=True, slots=True)
class RunResult:
    text: str
    run_id: str
    turns: int
    # The recorded conversation, as the model saw it before any before_model changes.
    messages: tuple[dict[str, Any], ...] = field(repr=False)


class Agent:
    """A runnable agent. The definition is fixed when the profile is created."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self._spec = json.dumps(spec, ensure_ascii=False, allow_nan=False)
        self.name: str = spec["name"]

    @property
    def spec(self) -> dict[str, Any]:
        """A copy of the plain data that is stored with each run."""
        return json.loads(self._spec)

    async def run(self, task: str) -> RunResult:
        """Run one independent task on the configured runtime and return its answer."""
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        try:
            from .client import run_agent
        except ModuleNotFoundError as exc:
            if exc.name is None or exc.name.partition(".")[0] not in {"asyncpg", "langchain_core", "temporalio"}:
                raise
            from ..errors import RuntimeNotConfigured

            raise RuntimeNotConfigured("Install agent-hook-framework[runtime] to run agents") from exc
        return await run_agent(self.spec, task)


def profile(
    *,
    name: str = "agent",
    model: str = DEFAULT_MODEL,
    system_prompt: str = "",
    skills: Sequence[str] = (),
    tools: Sequence[object] = (),
    hooks: Sequence[object] = (),
    model_settings: Mapping[str, Any] | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> Agent:
    """Define an agent. No request is made and no hook runs here.

    Every argument is optional. ``tools`` takes functions decorated with ``@agent.tool``, instances of a
    decorated dataclass, or the name of a tool that is only installed on the Worker.
    """
    for label, value in (("name", name), ("model", model)):
        if not isinstance(value, str) or not value.strip():
            raise ProfileError(f"{label} must be a non-empty string")
    if not isinstance(system_prompt, str):
        raise ProfileError("system_prompt must be a string")
    if type(max_turns) is not int or max_turns < 1:
        raise ProfileError("max_turns must be a positive integer")
    if not isinstance(hooks, Sequence) or isinstance(hooks, (str, bytes)):
        raise ProfileError("hooks must be a list of hook instances")
    references = [hook_reference(item, position) for position, item in enumerate(hooks)]
    check_hook_order([(f"hooks[{position}]", item) for position, item in enumerate(hooks)])
    return Agent({
        "name": name,
        "model": model,
        "system_prompt": system_prompt,
        "skills": _names("skills", skills),
        "tools": _tools(tools),
        "hooks": references,
        "model_settings": _model_settings(model_settings or {}),
        "max_turns": max_turns,
    })


def _tools(items: Sequence[Any]) -> list[dict[str, Any]]:
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise ProfileError("tools must be a list of tools")
    references = [tool_reference(item, index) for index, item in enumerate(items)]
    names = [item["name"] for item in references]
    for index, name in enumerate(names):
        if name in names[:index]:
            raise ProfileError(f"tools[{index}] repeats {name!r}")
    return references


def _names(field: str, values: Sequence[str]) -> list[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ProfileError(f"{field} must be a list of names")
    names = []
    for index, value in enumerate(values):
        if not isinstance(value, str) or not value.strip():
            raise ProfileError(f"{field}[{index}] must be a name")
        if value in names:
            raise ProfileError(f"{field}[{index}] repeats {value!r}")
        names.append(value)
    return names


def _model_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(settings, Mapping):
        raise ProfileError("model_settings must be a mapping")
    unknown = set(settings) - {"temperature", "max_output_tokens"}
    if unknown:
        raise ProfileError(f"model_settings does not support {', '.join(sorted(map(str, unknown)))}")
    temperature = settings.get("temperature")
    if temperature is not None and (type(temperature) not in (int, float) or not 0 <= temperature <= 2):
        raise ProfileError("model_settings.temperature must be between 0 and 2")
    limit = settings.get("max_output_tokens")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ProfileError("model_settings.max_output_tokens must be a positive integer")
    return {key: value for key, value in settings.items() if value is not None}
