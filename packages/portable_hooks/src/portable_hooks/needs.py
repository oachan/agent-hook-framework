"""What a capability needs from a platform. A missing need stops it from being enabled, instead of failing silently.

A need is ``<hook point>.<what>:<read|modify|refuse>``, or ``agent.tools:register`` for bringing a tool of our own.
Permissions are listed one by one, because a platform may show something without letting a hook change it.
"""

from collections.abc import Iterable

READ_MODEL = "before_model.model:read"
READ_TOOLS = "before_model.tools:read"
READ_HISTORY = "before_model.history:read"  # The whole conversation, not only the newest message.
MODIFY_MESSAGES = "before_model.messages:modify"
MODIFY_PROMPT = "before_model.system_prompt:modify"
READ_CALL = "before_tool.call:read"  # The tool name and its arguments.
MODIFY_CALL = "before_tool.arguments:modify"
REFUSE_CALL = "before_tool.call:refuse"  # The tool does not run, and the model is told why.
READ_RESULT = "after_tool.result:read"
MODIFY_RESULT = "after_tool.result:modify"
REGISTER_TOOL = "agent.tools:register"

ALL = frozenset({
    READ_MODEL, READ_TOOLS, READ_HISTORY, MODIFY_MESSAGES, MODIFY_PROMPT,
    READ_CALL, MODIFY_CALL, REFUSE_CALL, READ_RESULT, MODIFY_RESULT, REGISTER_TOOL,
})

REDACTION = frozenset({READ_HISTORY, MODIFY_MESSAGES, READ_RESULT, MODIFY_RESULT})
CLEARING = frozenset({READ_HISTORY, MODIFY_MESSAGES})
TOOL_RULES = frozenset({READ_CALL, REFUSE_CALL})
# A catalog without the tool, or the reverse, is only half of it. The catalog mentions the tool only when it is offered.
SKILLS = frozenset({MODIFY_PROMPT, READ_TOOLS, REGISTER_TOOL})
SKILLS_TOOL = frozenset({REGISTER_TOOL})
# Their state is in the recorded calls of their own tool, so it is lost without the whole conversation.
TODOS = frozenset({READ_HISTORY, MODIFY_MESSAGES, REGISTER_TOOL})
COMPACTION = TODOS | {READ_TOOLS}


class NotSupported(Exception):
    """The platform does not offer something that the capability cannot work without."""


def require(capability: str, needs: Iterable[str], offered: Iterable[str]) -> None:
    needs, offered = set(needs), set(offered)
    unknown = (needs | offered) - ALL
    if unknown:
        raise ValueError(f"Unknown permissions: {', '.join(sorted(unknown))}")
    if missing := sorted(needs - offered):
        raise NotSupported(f"{capability} cannot be enabled; the platform does not offer {', '.join(missing)}")
