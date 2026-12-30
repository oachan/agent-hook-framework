"""Add instructions to the system prompt that apply only to some requests."""

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from .needs import MODIFY_PROMPT, READ_HISTORY, READ_MODEL, READ_TOOLS

_CONDITIONS = {"model": READ_MODEL, "tool": READ_TOOLS, "after_tool_results": READ_HISTORY}


def check_settings(sections: Sequence[Mapping[str, Any]]) -> None:
    if not sections:
        raise ValueError("Give at least one section")
    for index, section in enumerate(sections):
        label = f"sections[{index}]"
        if unknown := sorted(set(section) - {"text", *_CONDITIONS}):
            raise ValueError(f"{label} has unknown keys: {', '.join(unknown)}")
        if not isinstance(section.get("text"), str) or not section["text"].strip():
            raise ValueError(f"{label} needs text")
        if any(not isinstance(section[key], str) or not section[key] for key in ("model", "tool") if key in section):
            raise ValueError(f"{label} model and tool must be names")
        count = section.get("after_tool_results", 1)
        if type(count) is not int or count < 1:
            raise ValueError(f"{label} after_tool_results must be a positive integer")


def prompt_needs(sections: Sequence[Mapping[str, Any]]) -> frozenset[str]:
    """Only the conditions in use add to what the platform must show."""
    return frozenset({MODIFY_PROMPT, *(need for key, need in _CONDITIONS.items() if any(key in item for item in sections))})


def compose_prompt(
    prompt: str | list[Any], sections: Sequence[Mapping[str, Any]], *,
    model: str | None = None, tools: Collection[str] = (), tool_results: int = 0,
) -> str | list[Any]:
    """Return the system prompt with every section whose conditions all hold, in the given order.

    ``{"text": ..., "tool": "refund"}`` applies when that tool is offered, ``model`` when that model is used, and
    ``after_tool_results`` once the conversation holds that many results. A section already present is not repeated.
    The prompt may be text or a list of content blocks, and keeps its form.
    """
    present = prompt if isinstance(prompt, str) else "\n\n".join(
        block["text"] if isinstance(block, dict) and "text" in block else str(block) for block in prompt
    )
    added = []
    for section in sections:
        applies = (
            section.get("model", model) == model
            and ("tool" not in section or section["tool"] in tools)
            and tool_results >= section.get("after_tool_results", 0)
        )
        text = section["text"]
        # Compare whole paragraphs: a short section may also occur inside another sentence.
        if applies and text not in added and f"\n\n{text}\n\n" not in f"\n\n{present}\n\n":
            added.append(text)
    if not added:
        return prompt
    text = "\n\n".join(added)
    if isinstance(prompt, str):
        return f"{prompt}\n\n{text}" if prompt else text
    return [*prompt, {"type": "text", "text": text}]
