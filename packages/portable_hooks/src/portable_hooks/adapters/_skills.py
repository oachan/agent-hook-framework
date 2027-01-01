"""The skill tool that also carries the catalog, for both adapters."""

import inspect
from collections.abc import Sequence
from typing import Any


def parameters() -> dict[str, Any]:
    """The arguments of ``ReadSkill``. A new dict each time, since each agent may change its own."""
    return {
        "type": "object",
        "properties": {"name": {"type": "string"}, "file": {"type": "string", "default": "SKILL.md"}},
        "required": ["name"],
    }


def name() -> str:
    from agent_hook_framework.skills import READ_SKILL

    return READ_SKILL


def reader_and_description(source: Any, only: Sequence[str] | None) -> tuple[Any, str]:
    """Return the tool that reads the allowed skills, and a description that lists exactly those."""
    # Imported here, because it takes the tool name read_skill, and so that LangChain can do without this package.
    from agent_hook_framework.skills import skills

    capability = skills(source, only=only)
    [catalog], [reader] = capability["hooks"], capability["tools"]
    parts = (inspect.getdoc(type(reader).__call__), catalog.text([]))
    return reader, "\n\n".join(part for part in parts if part)
