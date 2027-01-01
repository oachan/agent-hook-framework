"""Hide personal data in an error, in every form that a log, a retry rule, or a platform reads from it."""

import inspect
from collections.abc import Callable, Iterator
from typing import Any

_CONTAINERS = (list, tuple, dict, set, frozenset)


class ToolCrashed(Exception):
    """Stands for an error with personal data that cannot be changed. Names it, but does not carry it."""


def redact_error(
    error: BaseException, hide: Callable[[Any], Any], content: Callable[[Any], Any] | None = None,
    *, outer: BaseException | None = None,
) -> BaseException:
    """Change only what holds personal data in the error, and return it. It is still the same object.

    Covers the message, the arguments, the notes, the attributes with plain data, and every error that it refers to.
    Then no traceback is left, because the variables in it hold the original. An error that cannot be changed becomes
    ``ToolCrashed``. Objects in an attribute stay as they are. ``content`` hides personal data in an argument, if the
    platform shows it as it is, not the message. ``outer`` was there before, and is left alone.
    """
    scrubber = _Scrubber(hide, content or (lambda value: hide(value if _is_plain(value) else str(value))), outer)
    try:
        result = scrubber.scrub(error)
    except RecursionError:  # Nested too deeply.
        return scrubber.crashed(error)
    for item in scrubber.results():
        for name in ("__cause__", "__context__"):
            old = getattr(item, name)
            if old is not None and (new := scrubber.scrub(old)) is not old:
                suppressed = item.__suppress_context__
                _set(item, name, new)
                _set(item, "__suppress_context__", suppressed)
    if scrubber.dirty:
        for item in scrubber.seen:
            if item is not outer:
                item.with_traceback(None)
    return result


def _is_plain(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, *_CONTAINERS))


class _Scrubber:
    def __init__(self, hide: Callable[[Any], Any], content: Callable[[Any], Any], outer: BaseException | None) -> None:
        self._hide, self._content = hide, content
        self._results: dict[int, BaseException] = {id(outer): outer} if outer else {}  # Errors may refer to each other.
        self.seen: list[BaseException] = []
        self.dirty = False

    def scrub(self, error: BaseException) -> BaseException:
        """Return the error, or what stands for it."""
        if id(error) not in self._results:
            self._results[id(error)] = error
            self.seen.append(error)
            try:
                if isinstance(error, BaseExceptionGroup):
                    self._results[id(error)] = self._regroup(error)
                self._change(self._results[id(error)])
            except RecursionError:  # Going on with the next part would take ever longer.
                raise
            except Exception:
                self.dirty = True
                self._results[id(error)] = self.crashed(error)
        return self._results[id(error)]

    def results(self) -> list[BaseException]:
        """Return every error that is left, except the one that was there before."""
        return [self._results[id(error)] for error in self.seen]

    def _regroup(self, error: BaseExceptionGroup) -> BaseExceptionGroup:
        """Return the group, or one of the same class if it needs another title or member, which are read-only."""
        title, members = self._clean(error.message), [self.scrub(item) for item in error.exceptions]
        if title is error.message and all(new is old for new, old in zip(members, error.exceptions)):
            return error
        group = BaseExceptionGroup.__new__(type(error), title, members)
        for name, value in _attributes(error).items():
            _set(group, name, value)
        for name in ("__cause__", "__context__", "__suppress_context__"):
            _set(group, name, getattr(error, name))
        return group

    def _change(self, error: BaseException) -> None:
        """Replace what is not clean. Raises if the class does not allow that."""
        # The arguments of a group are its title and members.
        arguments = error.args if isinstance(error, BaseExceptionGroup) else [self._clean(item, self._content) for item in error.args]
        if any(new is not old for new, old in zip(arguments, error.args)):
            _set(error, "args", tuple(arguments))
        for name, value in _attributes(error).items():
            if (new := self._clean(value)) is not value:
                _set(error, name, new)
            if (label := self._clean(name)) is not name:
                vars(error)[label] = vars(error).pop(name)
        for name in ("__cause__", "__context__"):
            if (linked := getattr(error, name)) is not None:
                self.scrub(linked)  # And set at the end, when all that need another object have one.

        if not self._is_safe(error) and type(error).__str__ is BaseException.__str__:
            _set(error, "args", (self._clean(str(error)),))  # An object among the arguments shows it.
        if not self._is_safe(error):
            # The class makes its message from an object. Whoever asks for exactly this class sees another one.
            self.dirty = True
            cls, text = type(error), self._hide(str(error))
            _set(error, "__class__", type(cls)(cls.__name__, (cls,), {
                "__module__": cls.__module__, "__qualname__": cls.__qualname__, "__slots__": (),
                "__str__": lambda self: text, "__repr__": lambda self: f"{cls.__name__}({text!r})",
            }))
            if not self._is_safe(error):
                raise TypeError("The error still shows what it keeps")

    def _clean(self, value: Any, hide: Callable[[Any], Any] | None = None) -> Any:
        """Return the value itself if it is clean."""
        if isinstance(value, BaseException):
            return self.scrub(value)
        stuck = any([self.scrub(error) is not error for error in _errors_in(value)])
        new = (hide or self._hide)(value)
        if _is_plain(value) and (stuck or self._hide(str(new)) != str(new)):
            new = self._hide(str(new))  # Something in it cannot be changed, such as a key that is a tuple.
        elif new in (_as_lists(value), str(value)):  # Clean. A platform may write an object as text.
            return value
        self.dirty = True
        return new

    def _is_safe(self, error: BaseException) -> bool:
        shown = [str(error), repr(error)]
        if type(error).__module__.startswith("pydantic") and hasattr(error, "errors"):  # The only common one that shortens what it keeps.
            shown.append(str(error.errors()))
        return [self._hide(text) for text in shown] == shown

    def crashed(self, error: BaseException) -> ToolCrashed:
        try:
            text = self._hide(str(error))
        except Exception:
            text = "the message is left out, because it could not be checked for personal data"
        text = f"{type(error).__name__}: {text}"
        base = next(item for item in type(error).__mro__ if item.__module__ == "builtins")
        try:  # Still a ValueError, for example, for whoever decides by that.
            return ToolCrashed(text) if base in (Exception, BaseException) else type("ToolCrashed", (ToolCrashed, base), {})(text)
        except TypeError:
            return ToolCrashed(text)


def _set(error: BaseException, name: str, value: Any) -> None:
    object.__setattr__(error, name, value)  # Also where the class is frozen.


def _errors_in(value: Any) -> Iterator[BaseException]:
    if isinstance(value, BaseException):
        yield value
    elif isinstance(value, _CONTAINERS):
        for item in [*value, *value.values()] if isinstance(value, dict) else value:
            yield from _errors_in(item)


def _as_lists(value: Any) -> Any:
    """Return the data as redaction returns it if nothing was found."""
    if isinstance(value, dict):
        return {key: _as_lists(item) for key, item in value.items()}
    return [_as_lists(item) for item in value] if isinstance(value, _CONTAINERS) else value


def _attributes(error: BaseException) -> dict[str, Any]:
    """Return what the error keeps besides its arguments, also in slots, such as ``OSError.filename``."""
    values = {}
    for cls in type(error).__mro__:
        for name, item in vars(cls).items():
            if (inspect.ismemberdescriptor(item) or inspect.isgetsetdescriptor(item)) and not name.startswith("__"):
                known = name == "args" or cls is BaseExceptionGroup
                if not known and hasattr(error, name):
                    values[name] = getattr(error, name)
    return values | vars(error)
