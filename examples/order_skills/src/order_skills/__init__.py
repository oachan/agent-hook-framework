"""Order skills as one capability. Workers load it with ``--app order_skills``.

    support = agent.profile(name="support", **order_skills(only=["order_summary"]))
"""

from collections.abc import Sequence
from pathlib import Path

from agent_hook_framework.capabilities import Capability
from agent_hook_framework.skills import Skills, skills

SKILLS = Skills.from_directory(Path(__file__).parent / "skills")


def order_skills(*, only: Sequence[str] | None = None) -> Capability:
    """``only`` lists the skills this agent may read; leave it out to allow all of them."""
    return skills(SKILLS, only=only)
