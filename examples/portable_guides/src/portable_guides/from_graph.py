"""Mount the unchanged LangGraph graph as a tool. The agent cannot pause, so a graph that does is reported as an error.

By default the graph stops before the node that asks a person, and nothing is requested. When the application can
answer requests, let the Worker set ``checkpointer`` to a durable one and mount ``guides(policy, resumable=True)``.
The model then gets a ticket, and the application finishes that graph with ``resume()``, outside the agent's run.
"""

import threading
from dataclasses import dataclass, field
from typing import Annotated, Any
from uuid import uuid4

from langgraph.types import Command
from pydantic import Field

from agent_hook_framework import agent
from agent_hook_framework.capabilities import Capability

from .data import POLICIES
from .native_graph import builder

PAUSING_NODES = ["ask"]
checkpointer: Any = None  # Set by the Worker's application. In-memory ones lose every ticket on a restart.
_resuming: set[str] = set()
_resuming_lock = threading.Lock()  # Threads may resume too. Never held while a graph runs.


@agent.tool("read_guide_with_graph")
@dataclass(frozen=True)
class ReadGuideWithGraph:
    policy_ref: str
    resumable: bool = False
    stop_before: list[str] = field(default_factory=lambda: list(PAUSING_NODES))

    async def __call__(
        self,
        context: agent.ToolContext,
        name: Annotated[str, Field(description="Name of the guide", min_length=3)],
        section: Annotated[int, Field(ge=1, le=9)] = 1,
    ) -> str:
        """Read one section of a guide."""
        state = {"policy": self.policy_ref, "name": name, "section": section}
        if self.resumable:
            if checkpointer is None:
                raise agent.ToolError("Approval is not set up on this Worker. The guide was not read.")
            # One run may start several graphs, so the run ID alone would mix up their state.
            ticket = f"{context.run_id}-{uuid4().hex}"
            result = await builder.compile(checkpointer).ainvoke(state, {"configurable": {"thread_id": ticket}})
            if "__interrupt__" in result:
                raise agent.ToolError(f"{name} is waiting for approval by a person, ticket {ticket}. It was not read.")
        else:
            result = await builder.compile().ainvoke(state, interrupt_before=self.stop_before)
        return _answer(result, name)


def _answer(result: dict[str, Any], name: str) -> str:
    if error := result.get("error"):
        raise agent.ToolError(error)
    # A paused graph returns normally, with or without "__interrupt__", so only a text counts as success.
    if "__interrupt__" in result or "text" not in result:
        raise agent.ToolError(f"{name} needs approval by a person. It was not read.")
    return result["text"]


async def resume(ticket: str, policy_ref: str, approved: bool) -> str:
    """Finish a waiting graph. Call it from the application after authenticating the person, never from a tool.

    A ticket is finished once within this process. Across processes the application has to make sure of that.
    """
    if type(approved) is not bool:  # The graph only asks whether the value is true, and the text "false" is.
        raise TypeError("approved must be True or False")
    with _resuming_lock:
        if ticket in _resuming:
            raise ValueError("The ticket is being finished")
        _resuming.add(ticket)
    try:
        graph, config = builder.compile(checkpointer), {"configurable": {"thread_id": ticket}}
        state = await graph.aget_state(config)
        # The check node does not run again on resume, so what it allowed may be out of date.
        if state.values.get("policy") != policy_ref or state.values["name"] not in POLICIES.get(policy_ref, ()):
            raise PermissionError("No such ticket for this policy")
        if not state.next:
            raise ValueError("The ticket is already finished")
        return _answer(await graph.ainvoke(Command(resume=approved), config), state.values["name"])
    finally:
        with _resuming_lock:
            _resuming.discard(ticket)


def guides(policy_ref: str, *, resumable: bool = False) -> Capability:
    return {"tools": [ReadGuideWithGraph(policy_ref, resumable)]}
