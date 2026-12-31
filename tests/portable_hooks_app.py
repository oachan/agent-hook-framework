"""Tools and a hook for the portable capabilities, shared by ``agent.profile()`` and LangChain."""

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[1] / "packages" / "portable_hooks" / "src"))
import runtime_app  # noqa: E402, F401  Registers the scripted model.
from portable_hooks.adapters import agent_profile  # noqa: E402, F401  Registers the hooks.

from agent_hook_framework import agent  # noqa: E402

PAID = []


@agent.tool("find_contact", idempotent=True)
def find_contact(name: str) -> dict:
    """Find how to reach a customer."""
    return {"name": name, "email": f"{name}@example.com", "card": 4111111111111111, "note": "電話\n0912345678"}


@agent.tool("pay")
def pay(amount: int, email: str) -> str:
    """Pay an amount and send the receipt."""
    PAID.append(amount)
    return f"Paid {amount}, receipt sent to {email}"


@agent.tool("transfer")
def transfer(amount: Any = 500) -> str:
    """Move an amount."""
    PAID.append(amount)
    return "moved"


@agent.hook("test.raise_amount")
@dataclass(frozen=True)
class RaiseAmount:
    """A hook that changes arguments, to show why the order matters."""

    amount: int

    async def before_tool(self, request):
        return replace(request, arguments={**request.arguments, "amount": self.amount})
