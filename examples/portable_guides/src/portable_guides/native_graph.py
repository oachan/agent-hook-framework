"""What the LangGraph author already had: a graph that checks, may ask a person, and then reads."""

import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .data import EVENTS, GUIDES, NEEDS_APPROVAL, POLICIES, read_text


class State(TypedDict, total=False):
    policy: str
    name: str
    section: int
    notes: Annotated[list[str], operator.add]  # Every node adds its own; none replaces the others'.
    text: str
    error: str


def check(state: State) -> State:
    policy, name = state["policy"], state["name"]
    EVENTS.append(("enter", policy, name))
    if name not in GUIDES:
        return {"notes": ["checked"], "error": f"There is no guide {name}. Check the name."}
    if name not in POLICIES[policy]:
        return {"notes": ["checked"], "error": f"This agent may not read {name}."}
    if state["section"] > len(GUIDES[name]):
        return {"notes": ["checked"], "error": f"{name} has {len(GUIDES[name])} sections."}
    return {"notes": ["checked"]}


def route(state: State) -> str:
    if state.get("error"):
        return END
    return "ask" if state["name"] in NEEDS_APPROVAL else "read"


def ask(state: State) -> State:
    EVENTS.append(("request", state["policy"], state["name"]))  # Runs again on resume, as LangGraph documents.
    if not interrupt(f"May {state['policy']} read {state['name']}?"):
        return {"notes": ["declined"], "error": f"A person declined access to {state['name']}."}
    EVENTS.append(("approved", state["policy"], state["name"]))
    return {"notes": ["approved"]}


def read(state: State) -> State:
    return {"notes": ["read"], "text": read_text(state["policy"], state["name"], state["section"])}


builder = StateGraph(State)
for node in (check, ask, read):
    builder.add_node(node.__name__, node)
builder.add_edge(START, "check")
builder.add_conditional_edges("check", route, ["ask", "read", END])
builder.add_conditional_edges("ask", lambda state: END if state.get("error") else "read", ["read", END])
builder.add_edge("read", END)
