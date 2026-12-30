"""The on-demand skills example plus a hook that records what the model receives."""

from dataclasses import dataclass

from agent_hook_framework import agent
from agent_hook_framework.examples.on_demand_skills import capabilities  # noqa: F401  (registers the model)

RECEIVED = {}


@agent.hook("test.record_requests")
@dataclass(frozen=True)
class RecordRequests:
    key: str

    async def before_model(self, context):
        RECEIVED.setdefault(self.key, []).append(context)
