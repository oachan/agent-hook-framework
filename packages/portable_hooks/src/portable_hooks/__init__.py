"""Hook logic as plain functions over plain data. Only the modules in ``adapters`` know a platform.

Every function gives the same result when a platform repeats it, reads no environment, and keeps no state.
"""

from .context import results_to_clear
from .needs import NotSupported, require
from .prompt import compose_prompt, prompt_needs
from .redaction import redact, redact_content, redact_message
from .tool_rules import check_tool_call

__all__ = [
    "NotSupported",
    "check_tool_call",
    "compose_prompt",
    "prompt_needs",
    "redact",
    "redact_content",
    "redact_message",
    "require",
    "results_to_clear",
]
