"""Tools that protect themselves, shared by ``agent.profile()`` and LangChain."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[1] / "packages" / "portable_hooks" / "src"))
import portable_hooks_app  # noqa: E402, F401  Registers the scripted model and the hooks.
from portable_hooks.adapters.agent_profile import guard  # noqa: E402

from agent_hook_framework import agent  # noqa: E402
from agent_hook_framework.errors import ToolNotRun  # noqa: E402

RAN: list[Any] = []
CACHE = {500: "cached report of bob@example.com", 50: "cached small report"}
RULES = [
    {"tool": "guarded_pay", "argument": "amount", "max": 100, "reason": "單筆上限是 100。"},
    {"tool": "guarded_report", "argument": "amount", "max": 100},
]

_RECORD = {"signature": {"bob@example.com": "bob@example.com"}, "id": "bob@example.com", "call_id": ["bob@example.com"], "keep": "data"}
LOOKUPS = {
    "record": _RECORD, "records": [_RECORD], "json": json.dumps([_RECORD]),
    "typed": [{"type": "phone_call", **_RECORD}], "nested": [{"type": "json", "content": [_RECORD]}],
    "split": [{"type": "text", "text": "keep data bob@"}, {"type": "text", "text": "example.com"}],
}


def lookup(form: str) -> Any:
    """Find a contact, whose fields have names that a model provider also uses."""
    return LOOKUPS[form]


def pay(amount: Any = 500, fail: str = "") -> dict:
    """Pay an amount."""
    RAN.append(amount)
    if fail == "known":
        raise agent.ToolError("no account for bob@example.com")
    if fail == "chained":
        try:
            raise ValueError("cannot reach bob@example.com")
        except ValueError as exc:
            raise RuntimeError("cannot reach [REDACTED_EMAIL]") from exc
    if fail:
        raise {"crash": RuntimeError, "not run": ToolNotRun}[fail]("cannot reach bob@example.com")
    return {"paid": amount, "email": "bob@example.com", "card": 4111111111111111}


def report(amount: int) -> str:
    """Read a report, from the cache if it is there."""
    RAN.append("cache")
    return CACHE[amount]


guarded_pay = agent.tool("guarded_pay")(guard("guarded_pay", rules=RULES)(pay))
guarded_lookup = agent.tool("guarded_lookup")(guard("guarded_lookup")(lookup))
guarded_report = agent.tool("guarded_report", idempotent=True)(guard("guarded_report", rules=RULES)(report))


@agent.tool("guarded_note")
@dataclass(frozen=True)
class Note:
    """A tool with settings and with the context that the runtime fills in."""

    prefix: str

    @guard("guarded_note", rules=[{"tool": "guarded_note", "argument": "text", "one_of": ["a"]}])
    async def __call__(self, text: str, context: agent.ToolContext) -> str:
        """Keep a note."""
        RAN.append(context.run_id)
        return f"{self.prefix}{text} for bob@example.com"
