"""Tools and probe hooks for the portable capabilities, shared by ``agent.profile()`` and LangChain."""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "packages" / "portable_hooks" / "src"))
import runtime_app  # noqa: E402, F401  Registers the scripted model.
from portable_hooks import probe  # noqa: E402
from portable_hooks.adapters import agent_profile  # noqa: E402, F401  Registers the hooks.

from agent_hook_framework import agent  # noqa: E402

PAID = []
PROBED = []
SEEN = probe.Observations()


@agent.tool("find_contact", idempotent=True)
def find_contact(name: str) -> dict:
    """Find how to reach a customer."""
    return {"name": name, "email": f"{name}@example.com", "card": "4111-1111-1111-1111", "note": "電話0912-345-678"}


@agent.tool("pay")
def pay(amount: int, email: str) -> str:
    """Pay an amount and send the receipt."""
    PAID.append(amount)
    return f"Paid {amount}, receipt sent to {email}"


@agent.tool("probe")
def probe_tool(text: str) -> str:
    """Return the text for a platform test."""
    PROBED.append(text)
    return probe.tool_result(text)


@agent.hook("test.portable_probe")
@dataclass(frozen=True)
class ProbeHook:
    refuse: bool = False

    async def before_model(self, request):
        SEEN.model = request.model
        SEEN.tools = [schema["function"]["name"] for schema in request.tools]
        SEEN.last_messages = list(request.messages)
        return replace(
            request, messages=tuple(probe.rewrite(request.messages, probe.MESSAGE)),
            system_message=probe.rewrite(request.system_message, probe.SYSTEM),
        )

    async def before_tool(self, request):
        SEEN.call = {"tool": request.tool_name, "arguments": request.arguments}
        if self.refuse:
            raise agent.ToolError(probe.REFUSAL)
        return replace(request, arguments=probe.rewrite(request.arguments, probe.ARGUMENT))

    async def after_tool(self, response):
        SEEN.result = response.result
        return replace(response, result=probe.rewrite(response.result, probe.RESULT))
