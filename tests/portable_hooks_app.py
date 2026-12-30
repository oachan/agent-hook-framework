"""Tools and probe hooks for the portable capabilities, shared by ``agent.profile()`` and LangChain."""

import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parents[1] / "packages" / "portable_hooks" / "src"))
import runtime_app  # noqa: E402, F401  Registers the scripted model.
from portable_hooks import probe  # noqa: E402
from portable_hooks.adapters import agent_profile  # noqa: E402, F401  Registers the hooks.

from agent_hook_framework import agent  # noqa: E402

PAID = []
PROBED = []
REFUSED = []
SEEN = probe.Observations()


def neutral(messages):
    """Serialized LangChain messages in the form that the portable functions use."""
    roles = {"human": "user", "ai": "assistant"}
    return [{**message["data"], "role": roles.get(message["type"], message["type"])} for message in messages]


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


@agent.tool("probe")
def probe_tool(text: str) -> str:
    """Return the text for a platform test."""
    PROBED.append({"text": text})
    return probe.tool_result(text)


@agent.hook("test.raise_amount")
@dataclass(frozen=True)
class RaiseAmount:
    """A hook that changes arguments, to show why the order matters."""

    amount: int

    async def before_tool(self, request):
        return replace(request, arguments={**request.arguments, "amount": self.amount})


@agent.hook("test.portable_probe")
@dataclass(frozen=True)
class ProbeHook:
    refuse: bool = False

    async def before_model(self, request):
        SEEN.model = request.model
        SEEN.tools = [schema["function"]["name"] for schema in request.tools]
        SEEN.last_messages = neutral(request.messages)
        return replace(
            request,
            messages=tuple(
                probe.rewrite(message, "before_model.assistant" if message["type"] == "ai" else "before_model")
                for message in request.messages
            ),
            system_message=probe.rewrite(request.system_message, "before_model"),
        )

    async def before_tool(self, request):
        SEEN.call = {"tool": request.tool_name, "arguments": request.arguments}
        if self.refuse:
            REFUSED.append({"id": request.tool_call_id, "tool": request.tool_name, "arguments": request.arguments})
            raise agent.ToolError(probe.REFUSAL)
        return replace(request, arguments=probe.rewrite(request.arguments, "before_tool"))

    async def after_tool(self, response):
        SEEN.result = response.result
        return replace(response, result=probe.rewrite(response.result, "after_tool"))
