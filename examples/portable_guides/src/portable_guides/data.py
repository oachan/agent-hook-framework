"""Synthetic guides and the trusted settings that say who may read them."""

GUIDES = {
    "refund": ["REFUND-1: refunds take five days.", "REFUND-2: keep the receipt."],
    "salary": ["SALARY-1: salaries are paid monthly.", "SALARY-2: ask payroll for changes."],
    "audit": ["AUDIT-1: auditors see every ledger."],
}
# An agent names a policy in its settings. The model never supplies it.
POLICIES = {"team_a": ["refund"], "team_b": ["salary"], "auditors": ["refund", "audit"]}
NEEDS_APPROVAL = {"audit"}  # A person has to agree. Only the LangGraph version can ask.

# What happened, so that runs can be compared: tool entries, guide texts read, resources opened, approval requests sent.
EVENTS: list[tuple[str, ...]] = []


def read_text(policy: str, name: str, section: int) -> str:
    EVENTS.append(("read", policy, name))
    return GUIDES[name][section - 1]
