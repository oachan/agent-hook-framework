"""Skills that an agent discovers from a short catalog and reads in full on demand.

    assistant = agent.profile(**skills("skills", only=["order_summary"]))

The model sees names and descriptions in every request. It reads the full text with a tool, and only of these
skills. ``Skills`` offers the hook and the tool separately, for the rare agent that needs just one of them.

The Worker's ``--app`` module must import this module, which registers the hooks and the tool.
"""

import logging
import posixpath
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import agent
from .capabilities import Capability
from .core import ModelRequestContext, ToolResponseContext

logger = logging.getLogger(__name__)

READ_SKILL = "read_skill"
SKILL_FILE = "SKILL.md"
MAX_FILE_BYTES = 100_000  # A file is stored with every run and returned to the model in one piece.


@dataclass(frozen=True, slots=True)
class Skill:
    """``description`` tells the model when to use the skill. ``instructions`` stay hidden until read.

    ``files`` maps relative paths, such as ``reference/codes.md``, to the text of supporting files.
    """

    name: str
    description: str
    instructions: str = field(repr=False)
    files: Mapping[str, str] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        for key in ("name", "description", "instructions"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Skill {self.name!r}: {key} must be a non-empty string")
        for path, text in self.files.items():
            if not isinstance(path, str) or not isinstance(text, str):
                raise ValueError(f"Skill {self.name!r}: files must map paths to text")
            if path != posixpath.normpath(path) or path.startswith("/") or path.split("/")[0] in (".", "..", SKILL_FILE):
                raise ValueError(f"Skill {self.name!r}: {path!r} must be a plain path inside the skill")
        object.__setattr__(self, "files", dict(self.files))


class Skills:
    """An immutable set of skills. The catalog and the tool built from it always agree."""

    def __init__(self, skills: Iterable[Skill]) -> None:
        self._skills: dict[str, Skill] = {}
        for skill in skills:
            if skill.name in self._skills:
                raise ValueError(f"Skill {skill.name!r} is defined twice")
            self._skills[skill.name] = skill

    @classmethod
    def from_directory(cls, path: str | Path, *, only: Iterable[str] | None = None) -> "Skills":
        """Load every ``<path>/<name>/SKILL.md``, the layout that Deep Agents uses. Needs PyYAML.

        ``only`` keeps just the named skills, like ``select()``.

        Other text files in a skill's directory become its supporting files. Hidden files are ignored. Files that
        are not UTF-8 text or are over ``MAX_FILE_BYTES`` are left out with a warning.

        Links inside ``path`` are never followed, because one skill could then carry the text of another past the
        allow list. A linked supporting file is left out with a warning. A linked skill is an error, unless ``only``
        leaves it out.
        """
        root = Path(path)
        files = sorted(root.glob("*/SKILL.md"))
        if not files:
            raise ValueError(f"No */SKILL.md found in {root}")
        if only is None:
            return cls(_parse(file) for file in files)
        names = list(only)
        return cls(_parse(file) for file in files if file.parent.name in names or not _is_linked(file)).select(*names)

    def __iter__(self) -> Iterator[Skill]:
        return iter(self._skills.values())

    def select(self, *names: str) -> "Skills":
        """Return only the named skills: the allow list for one profile."""
        unknown = [name for name in names if name not in self._skills]
        if unknown:
            raise ValueError(f"Unknown skills: {', '.join(unknown)}. Defined: {', '.join(self._skills) or 'none'}")
        return Skills(self._skills[name] for name in names)

    def catalog_hook(self, *, tool_name: str = READ_SKILL) -> "SkillCatalogHook":
        return SkillCatalogHook({skill.name: skill.description for skill in self}, tool_name=tool_name)

    def read_tool(self) -> "ReadSkill":
        return ReadSkill(
            {skill.name: skill.instructions for skill in self},
            {skill.name: dict(skill.files) for skill in self if skill.files},
        )


def skills(source: Skills | str | Path, *, only: Sequence[str] | None = None) -> Capability:
    """Give an agent on-demand skills. ``only`` is the allow list; leave it out to allow the whole source."""
    if isinstance(only, str):
        raise TypeError("only must be a list of skill names")
    if not isinstance(source, Skills):
        chosen = Skills.from_directory(source, only=only)
    else:
        chosen = source if only is None else source.select(*only)
    return {"hooks": [chosen.catalog_hook()], "tools": [chosen.read_tool()]}


@agent.tool(READ_SKILL, idempotent=True)
@dataclass(frozen=True)
class ReadSkill:
    """Map names to full instructions, and to supporting files by relative path.

    The tool looks names and paths up here and never opens a file, so nothing else is reachable, with or
    without the hook.
    """

    instructions: dict[str, str] = field(repr=False)
    files: dict[str, dict[str, str]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "instructions", dict(self.instructions))
        object.__setattr__(self, "files", {name: dict(files) for name, files in self.files.items()})

    async def __call__(self, name: str, file: str = SKILL_FILE) -> str:
        """Read the full instructions of a skill by its exact name. Do this before a task the skill covers.

        When the instructions refer to a supporting file, call again with its relative path as `file`.
        """
        return self.read(name, file)

    def read(self, name: str, file: str = SKILL_FILE) -> str:
        """Return the text, or raise ``ToolError`` with a reason that the model may see."""
        if name not in self.instructions:
            # Unknown and forbidden names look the same, so the reply does not reveal other skills.
            allowed = ", ".join(self.instructions) or "none"
            raise agent.ToolError(f"Skill {name!r} is not available. Available skills: {allowed}.")
        files, path = self.files.get(name, {}), posixpath.normpath(file)
        if path == SKILL_FILE:
            listing = f"\n\nSupporting files: {', '.join(files)}" if files else ""
            return self.instructions[name] + listing
        if path not in files:
            available = ", ".join([SKILL_FILE, *files])
            raise agent.ToolError(f"Skill {name!r} has no file {file!r}. Available files: {available}.")
        return files[path]


@agent.hook("skills.catalog")
@dataclass(frozen=True)
class SkillCatalogHook:
    """Add the names and descriptions of skills to the system message of each model request.

    ``skills`` maps names to descriptions. Prefer ``Skills.catalog_hook()``, which keeps it in step with the tool.
    """

    skills: dict[str, str]
    tool_name: str = READ_SKILL

    def __post_init__(self) -> None:
        object.__setattr__(self, "skills", dict(self.skills))

    async def before_model(self, context: ModelRequestContext) -> ModelRequestContext | None:
        text = self.text(_tool_name(schema) for schema in context.tools)
        return replace(context, system_message=_append_text(context.system_message, text)) if text else None

    def text(self, tools: Iterable[str | None]) -> str:
        """Return the catalog for a request that offers these tools. It is empty when there are no skills."""
        if not self.skills:
            return ""
        lines = ["Available skills:"]
        lines += [f"- {name}: {' '.join(description.split())}" for name, description in self.skills.items()]
        # Without the tool, asking for it would only provoke calls that cannot succeed.
        if self.tool_name in tools:
            lines.append(f"When a task matches a skill, call `{self.tool_name}` with its name before you start.")
        return "\n".join(lines)


@agent.hook("results.filter")
@dataclass(frozen=True)
class FilterResultHook:
    """Replace text that matches any regular expression before a tool result is returned to the agent.

    ``tools`` limits the hook to those tools; None covers all. Dictionary keys and result metadata are not filtered.
    """

    patterns: list[str]
    replacement: str = "[removed]"
    tools: list[str] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.patterns, str) or isinstance(self.tools, str):
            raise TypeError("patterns and tools must be lists of strings")
        for pattern in self.patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"Invalid pattern {pattern!r}: {exc}") from exc

    async def after_tool(self, context: ToolResponseContext) -> ToolResponseContext | None:
        if self.tools is not None and context.tool_name not in self.tools:
            return None
        return replace(context, result=self._filter(context.result))

    def _filter(self, value: Any) -> Any:
        if isinstance(value, str):
            for pattern in self.patterns:
                value = re.sub(pattern, lambda _: self.replacement, value)
            return value
        if isinstance(value, dict):
            return {key: self._filter(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            items = [self._filter(item) for item in value]
            return tuple(items) if isinstance(value, tuple) else items
        return value


def _append_text(message: dict[str, Any] | None, text: str) -> dict[str, Any]:
    if message is None:
        return {"type": "system", "data": {"content": text}}
    content = message["data"]["content"]
    if isinstance(content, str):
        content = f"{content}\n\n{text}" if content else text
    else:
        content = [*content, {"type": "text", "text": f"\n\n{text}"}]
    return {**message, "data": {**message["data"], "content": content}}


def _tool_name(schema: dict[str, Any]) -> str | None:
    function = schema.get("function")
    return function.get("name") if isinstance(function, dict) else schema.get("name")


def _is_linked(file: Path) -> bool:
    return file.parent.is_symlink() or file.is_symlink()


def _parse(file: Path) -> Skill:
    import yaml

    if _is_linked(file):
        raise ValueError(f"{file}: a skill must not be a link; copy it into the directory")
    match = re.match(r"---\s*\n(.*?)\n---\s*(?:\n|$)(.*)", file.read_text(encoding="utf-8"), re.DOTALL)
    if match is None:
        raise ValueError(f"{file} must start with a --- block holding name and description")
    try:
        header = yaml.safe_load(match[1])
    except yaml.YAMLError as exc:
        raise ValueError(f"{file} has an invalid header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{file} needs name and description in its header")
    if header.get("name") != file.parent.name:
        raise ValueError(f"{file}: name must match its directory, {file.parent.name!r}")
    try:
        return Skill(header["name"], header.get("description"), match[2].strip(), _supporting_files(file.parent))
    except ValueError as exc:
        raise ValueError(f"{file}: {exc}") from exc


def _supporting_files(root: Path) -> dict[str, str]:
    files = {}
    for item in sorted(root.rglob("*")):
        path = item.relative_to(root)
        hidden = any(part.startswith(".") or part == "__pycache__" for part in path.parts)
        if hidden or path.as_posix() == SKILL_FILE:
            continue
        if item.is_symlink():
            logger.warning("Left out %s: links are not followed", item)
            continue
        if not item.is_file():
            continue
        if item.stat().st_size > MAX_FILE_BYTES:
            logger.warning("Left out %s: larger than %d bytes", item, MAX_FILE_BYTES)
            continue
        try:
            text = item.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = "\0"
        if "\0" in text:  # PostgreSQL cannot store it, and text files do not contain it.
            logger.warning("Left out %s: not UTF-8 text", item)
            continue
        files[path.as_posix()] = text
    return files
