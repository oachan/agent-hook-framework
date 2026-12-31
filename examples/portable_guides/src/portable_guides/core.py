"""The author's rules without a framework: plain data in, text out, and one error for whatever the model should read."""

from .data import EVENTS, GUIDES, NEEDS_APPROVAL, POLICIES, read_text


class GuideError(Exception):
    """The guide was not read. The message is meant for the model."""


def read_guide(policy: str, name: str, section: int = 1) -> str:
    EVENTS.append(("enter", policy, name))
    if name not in GUIDES:
        raise GuideError(f"There is no guide {name}. Check the name.")
    if name not in POLICIES[policy]:
        raise GuideError(f"This agent may not read {name}.")
    if section > len(GUIDES[name]):
        raise GuideError(f"{name} has {len(GUIDES[name])} sections.")
    if name in NEEDS_APPROVAL:
        raise GuideError(f"{name} needs approval by a person. It was not read.")
    return read_text(policy, name, section)


def allowed_guides(policy: str) -> str:
    return f"Guides you may read: {', '.join(POLICIES[policy])}."
