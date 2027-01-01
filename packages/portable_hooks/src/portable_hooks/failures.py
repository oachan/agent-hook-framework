"""Hide personal data in an error, in every form that a log, a retry rule, or a platform reads from it."""

import inspect
from collections.abc import Callable
from typing import Any

_PLAIN = (str, int, float, list, tuple, dict, set, frozenset)


def redact_error(
    error: BaseException, hide: Callable[[Any], Any], content: Callable[[Any], Any] | None = None,
) -> BaseException:
    """Return the same error if it is clean. Otherwise return a copy that is still an instance of its class.

    Covers the message, the arguments, the notes, the attributes with plain data, and the same of each error that is
    chained or grouped. The copy has no traceback, because the variables in it hold the original. ``content`` hides
    personal data in an argument, if the platform shows it as it is instead of the message.
    """
    copier = _Copier(hide, content or (lambda value: hide(value if _is_plain(value) else str(value))))
    copy = copier.copy(error)
    return copy if copier.dirty else error


def _is_plain(value: Any) -> bool:
    return value is None or isinstance(value, _PLAIN)


class _Copier:
    def __init__(self, hide: Callable[[Any], Any], content: Callable[[Any], Any]) -> None:
        self._hide, self._content = hide, content
        self._copies: dict[int, BaseException] = {}  # Errors may refer to each other.
        self.dirty = False

    def copy(self, error: BaseException) -> BaseException:
        if id(error) in self._copies:
            return self._copies[id(error)]
        cls = type(error)
        shown: dict[str, str] = {}
        # A subclass, so that whoever decides by the class, such as a retry rule, decides the same.
        form = type(cls)(cls.__name__, (cls,), {
            "__module__": cls.__module__, "__qualname__": cls.__qualname__,
            "__str__": lambda self: shown["text"], "__repr__": lambda self: f"{cls.__name__}({shown['text']!r})",
        })
        # Without the constructor of the class, which may need anything.
        base = next(item for item in cls.__mro__ if item.__module__ == "builtins")
        grouped = isinstance(error, BaseExceptionGroup)
        if grouped:
            arguments = (self._clean(error.message), [self.copy(item) for item in error.exceptions])
        else:
            arguments = tuple(self._clean(item, self._content) for item in error.args)
        copy = base.__new__(form, *arguments)
        copy.args = arguments
        self._copies[id(error)] = copy

        text = str(error)
        if cls.__str__ is BaseException.__str__:  # Made of the arguments, where more can be found than in their text.
            shown["text"] = self._clean(str(BaseException(*arguments)))
        else:
            shown["text"] = self._clean(text)
        for name, value in _attributes(error).items():
            value = self.copy(value) if isinstance(value, BaseException) else self._clean(value) if _is_plain(value) else value
            try:
                setattr(copy, name, value)
            except (AttributeError, TypeError):  # Read-only: it follows from the arguments.
                pass
        for note in getattr(error, "__notes__", ()):
            copy.add_note(self._clean(str(note)))
        copy.__cause__ = self.copy(error.__cause__) if error.__cause__ else None
        copy.__context__ = self.copy(error.__context__) if error.__context__ else None
        copy.__suppress_context__ = error.__suppress_context__
        return copy

    def _clean(self, value: Any, hide: Callable[[Any], Any] | None = None) -> Any:
        changed = (hide or self._hide)(value)
        # Only another form of the same content is no reason to replace the error.
        same = list(value) if isinstance(value, tuple) else value
        if changed != value and changed != same and changed != str(value):
            self.dirty = True
        return changed


def _attributes(error: BaseException) -> dict[str, Any]:
    """Return what the error keeps besides its arguments, also in slots, such as ``OSError.filename``."""
    values = {}
    for cls in type(error).__mro__:
        for name, item in vars(cls).items():
            if (inspect.ismemberdescriptor(item) or inspect.isgetsetdescriptor(item)) and not name.startswith("__"):
                if name != "args" and hasattr(error, name):
                    values[name] = getattr(error, name)
    return values | {name: value for name, value in vars(error).items() if name != "__notes__"}
