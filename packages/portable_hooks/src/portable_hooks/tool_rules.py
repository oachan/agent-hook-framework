"""Decide whether a tool call may run. A rule that cannot be checked refuses the call."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

_LIMITS = ("max", "min", "one_of")


def check_settings(rules: Sequence[Mapping[str, Any]]) -> None:
    """Reject rules that would never apply, such as one with a misspelled key."""
    if not rules:
        raise ValueError("Give at least one rule")
    for index, rule in enumerate(rules):
        label = f"rules[{index}]"
        if not isinstance(rule, Mapping):
            raise ValueError(f"{label} must be a dictionary")
        if unknown := sorted(set(rule) - {"tool", "argument", "reason", *_LIMITS}):
            raise ValueError(f"{label} has unknown keys: {', '.join(unknown)}")
        if not isinstance(rule.get("tool"), str) or not rule["tool"]:
            raise ValueError(f"{label} needs a tool name")
        if not isinstance(rule.get("reason", ""), str):
            raise ValueError(f"{label} reason must be text")
        limits = [key for key in _LIMITS if key in rule]
        if bool(limits) != ("argument" in rule):
            raise ValueError(f"{label} needs both an argument and a limit, or neither to block the tool")
        if "argument" in rule and (not isinstance(rule["argument"], str) or not rule["argument"]):
            raise ValueError(f"{label} argument must be a name")
        if any(not _is_number(rule[key]) for key in limits if key != "one_of"):
            raise ValueError(f"{label} max and min must be numbers")
        if "one_of" in rule and (not isinstance(rule["one_of"], list) or not rule["one_of"]):
            raise ValueError(f"{label} one_of must be a list with at least one value")
        # Python counts [True] and [1] as equal, so only values whose type can be compared directly are supported.
        if not all(item is None or type(item) in (str, bool, int) or _is_number(item) for item in rule.get("one_of", ())):
            raise ValueError(f"{label} one_of may hold only text, finite numbers, booleans, and None")


def check_tool_call(tool: str, arguments: Mapping[str, Any], rules: Sequence[Mapping[str, Any]]) -> str | None:
    """Return why the call must not run, in words for the model, or None to let it run.

    ``{"tool": "pay", "argument": "amount", "max": 100}`` limits an argument, with ``max``, ``min``, or ``one_of``.
    ``{"tool": "delete_order"}`` blocks the tool. ``reason`` replaces the default text.
    """
    for rule in rules:
        if rule["tool"] == tool and (problem := _problem(tool, arguments, rule)):
            return rule.get("reason") or problem
    return None


def _problem(tool: str, arguments: Mapping[str, Any], rule: Mapping[str, Any]) -> str | None:
    if "argument" not in rule:
        return f"{tool} is not allowed."
    name = rule["argument"]
    if name not in arguments:
        return f"{name} must be given, because it is limited."
    value = arguments[name]
    if "one_of" in rule and not any(type(value) is type(item) and value == item for item in rule["one_of"]):
        return f"{name} must be one of {', '.join(map(str, rule['one_of']))}."
    if "max" in rule or "min" in rule:
        # Text such as "500" is refused too: the tool could still convert it to a number.
        if not _is_number(value):
            return f"{name} must be a number."
        if "max" in rule and value > rule["max"]:
            return f"{name} must be at most {rule['max']}."
        if "min" in rule and value < rule["min"]:
            return f"{name} must be at least {rule['min']}."
    return None


def _is_number(value: Any) -> bool:
    return type(value) is int or type(value) is float and math.isfinite(value)
