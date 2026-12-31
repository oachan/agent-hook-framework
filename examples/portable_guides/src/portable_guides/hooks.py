"""Add instructions that depend on the policy. This needs a platform whose hooks may rewrite the prompt."""

from dataclasses import replace


def with_instructions(request, text: str):
    system = request.system_message or {"type": "system", "data": {"content": ""}}
    content = "\n\n".join(filter(None, (system["data"]["content"], text)))
    return replace(request, system_message={**system, "data": {**system["data"], "content": content}})
