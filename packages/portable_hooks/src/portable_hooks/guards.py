"""Check and redact inside a tool, for platforms whose hooks cannot refuse a call or change a result.

This protects only the tools that are wrapped, not those that the platform brings itself.
"""

import copy
import functools
import inspect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from . import failures, redaction, tool_rules


class ToolCrashed(Exception):
    """A tool failed with an error that could not be checked for personal data. Names it, but does not carry it."""


def wrap(
    function: Callable[..., Any],
    name: str,
    *,
    rules: Sequence[Mapping[str, Any]],
    kinds: Sequence[str],
    patterns: Mapping[str, str] | None,
    refusal: type[Exception],
    keep: tuple[type[Exception], ...] = (),
    control: Callable[[Exception], bool] = lambda error: False,
    clean: Callable[[Any], Any] | None = None,
) -> Callable[..., Any]:
    """Return the function with the rules checked before it runs, and personal data hidden in what leaves it.

    ``refusal`` is raised for a call that breaks a rule. An error with personal data is replaced by a redacted one of the
    same class, see ``redact_error``. If that is impossible, it becomes its type in ``keep``, or ``ToolCrashed``.
    ``control`` returns True for an error that is not a failure but steers the platform. It may redact that error itself,
    which is then raised as it is. ``clean`` redacts a result, and an argument of an error, that is not plain data.
    """
    if isinstance(function, type) or not inspect.isroutine(function):
        raise TypeError("Guard the tool's function, or the __call__ method of its class")
    if hasattr(function, "__agent_tool__"):
        raise TypeError("Put the guard below the decorator that registers the tool, which would skip it otherwise")
    if inspect.isgeneratorfunction(function) or inspect.isasyncgenfunction(function):
        raise TypeError("A tool that yields cannot be guarded, because its results leave one by one")
    # Copied, so that a later change to the caller's settings has no effect.
    rules, kinds = copy.deepcopy(list(rules)), kinds if isinstance(kinds, str) else tuple(kinds)
    patterns = dict(patterns or {})
    signature = inspect.signature(function)
    if rules:
        _check_rules(rules, name, signature)
    hides = bool(kinds or patterns)
    if hides:
        redaction.check_settings(kinds, patterns)
    elif not rules:
        raise ValueError("Give rules, kinds, or patterns; otherwise nothing is protected")

    def hide(value: Any) -> Any:
        return redaction.redact(value, kinds, patterns) if hides else value

    def check(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        if not rules:
            return
        call = signature.bind(*args, **kwargs)
        # With the defaults, because those are what the tool would use.
        call.apply_defaults()
        values, extra = dict(call.arguments), {}
        for parameter in signature.parameters.values():
            if parameter.kind is parameter.VAR_KEYWORD:
                extra = values.pop(parameter.name)
        # An extra argument may have the name of a positional-only one. Then both values must pass.
        for given in (values | extra, extra | values):
            if reason := tool_rules.check_tool_call(name, given, rules):
                raise refusal(hide(reason))

    def failure(error: Exception) -> Exception | None:
        """Return the error to raise instead, or None to keep it with its traceback."""
        if not hides or control(error):
            return None
        try:
            changed = failures.redact_error(error, hide, clean)
        except Exception:
            kind = next((kind for kind in keep if isinstance(error, kind)), ToolCrashed)
            return kind(f"{type(error).__name__}: the message is left out, because it could not be checked for personal data")
        return None if changed is error else changed

    def result(value: Any) -> Any:
        return value if not hides else (clean or hide)(value)

    if inspect.iscoroutinefunction(function):
        @functools.wraps(function)
        async def guarded(*args, **kwargs):
            try:
                check(args, kwargs)
                return result(await function(*args, **kwargs))
            except Exception as exc:
                if (error := failure(exc)) is None:
                    raise
            # Raised outside the except block, so that the original is not attached to it.
            raise error
    else:
        @functools.wraps(function)
        def guarded(*args, **kwargs):
            try:
                check(args, kwargs)
                return result(function(*args, **kwargs))
            except Exception as exc:
                if (error := failure(exc)) is None:
                    raise
            raise error
    return guarded


def _check_rules(rules: Sequence[Mapping[str, Any]], name: str, signature: inspect.Signature) -> None:
    """Reject rules that would protect nothing, or that could never let a call pass."""
    tool_rules.check_settings(rules)
    ours = [rule for rule in rules if rule["tool"] == name]
    if not ours:
        raise ValueError(f"No rule is for the tool {name!r}")
    if any(item.kind is item.VAR_KEYWORD for item in signature.parameters.values()):
        return
    if unknown := sorted({rule["argument"] for rule in ours if "argument" in rule} - set(signature.parameters)):
        raise ValueError(f"The tool {name!r} has no argument {', '.join(unknown)}")
