"""Hide personal data in an error, in every form that a log, a retry rule, or a platform reads from it."""

import copy as copy_module
import inspect
from collections.abc import Callable
from typing import Any

_CONTAINERS = (list, tuple, dict, set, frozenset)


class ToolCrashed(Exception):
    """Stands for an error with personal data that has no copy of its own class. Names it, but does not carry it."""


def redact_error(
    error: BaseException, hide: Callable[[Any], Any], content: Callable[[Any], Any] | None = None,
) -> BaseException:
    """Return the same error if it is clean. Otherwise return a redacted copy, of the same class if possible.

    Covers the message, the arguments, the notes, the attributes, and every error that is chained, grouped, or kept in
    one of these. The copy has no traceback, because the variables in it hold the original. Objects in an attribute stay
    as they are. ``content`` hides personal data in an argument, if the platform shows it as it is, not the message.
    """
    copier = _Copier(hide, content or (lambda value: hide(value if _is_plain(value) else str(value))))
    copy = copier.copy(error)
    return copy if copier.dirty else error


def _is_plain(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, *_CONTAINERS))


class _Copier:
    def __init__(self, hide: Callable[[Any], Any], content: Callable[[Any], Any]) -> None:
        self._hide, self._content = hide, content
        self._copies: dict[int, BaseException] = {}  # Errors may refer to each other.
        self.dirty = False

    def copy(self, error: BaseException) -> BaseException:
        if id(error) not in self._copies:
            try:
                self._copies[id(error)] = self._blank(error)
            except Exception:  # Some classes written in C or Rust, such as Pydantic's ValidationError.
                return self._replace(error)
            try:
                self._fill(self._copies[id(error)], error)
            except Exception:
                self._copies[id(error)], self.dirty = self._crashed(error), True
        return self._copies[id(error)]

    def _blank(self, error: BaseException) -> BaseException:
        # Without the constructor of the class, which may need anything.
        base = next(item for item in type(error).__mro__ if item.__module__ == "builtins")
        if isinstance(error, BaseExceptionGroup):
            return base.__new__(type(error), self._clean(error.message), [self.copy(item) for item in error.exceptions])
        return base.__new__(type(error))

    def _fill(self, copy: BaseException, error: BaseException) -> None:
        if isinstance(error, BaseExceptionGroup):
            copy.args = (copy.message, list(copy.exceptions))
        else:
            copy.args = tuple(self._clean(item, self._content) for item in error.args)
        for name, value in self._clean(_attributes(error)).items():
            try:
                setattr(copy, name, value)
            except (AttributeError, TypeError):  # Read-only: it follows from the arguments.
                pass
        for note in getattr(error, "__notes__", ()):
            copy.add_note(self._clean(str(note)))
        copy.__cause__ = self.copy(error.__cause__) if error.__cause__ else None
        copy.__context__ = self.copy(error.__context__) if error.__context__ else None
        copy.__suppress_context__ = error.__suppress_context__
        self._check_text(copy, self._clean(str(error)))

    def _replace(self, error: BaseException) -> BaseException:
        """Return the error itself if it is clean, and otherwise one of another class, since it has no copy."""
        self._copies[id(error)] = self._crashed(error)
        before, self.dirty = self.dirty, False
        try:
            self._fill(Exception(), error)
            dirty = self.dirty or not self._is_safe(error)
        except Exception:
            dirty = True
        self.dirty = before or dirty
        if not dirty:
            self._copies[id(error)] = error
        return self._copies[id(error)]

    def _crashed(self, error: BaseException) -> "ToolCrashed":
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

    def _check_text(self, copy: BaseException, text: str) -> None:
        """Make sure that the copy shows nothing either, since its class may take the message from an object."""
        cls = type(copy)
        if not self._is_safe(copy) and cls.__str__ is BaseException.__str__:
            copy.args, self.dirty = (text,), True
        if not self._is_safe(copy):
            # Whoever asks for exactly this class, and not for its instances, sees another one.
            self.dirty = True
            copy.__class__ = type(cls)(cls.__name__, (cls,), {
                "__module__": cls.__module__, "__qualname__": cls.__qualname__, "__slots__": (),
                "__str__": lambda self: text, "__repr__": lambda self: f"{cls.__name__}({text!r})",
            })

    def _is_safe(self, copy: BaseException) -> bool:
        try:
            shown = [str(copy), repr(copy)]
        except Exception:
            return False
        return [self._hide(item) for item in shown] == shown

    def _clean(self, value: Any, hide: Callable[[Any], Any] | None = None) -> Any:
        """Return the value itself if it is clean. Data that is not personal keeps its type."""
        value = self._with_copies(value)
        changed = _like(value, (hide or self._hide)(value))
        # A platform's text for an object is no reason to replace the error either.
        texts = [item if isinstance(item, (str, dict)) else str(item) for item in value] if isinstance(value, (list, tuple)) else None
        if changed == value or changed == str(value) or texts is not None and list(changed) == texts:
            return value
        self.dirty = True
        return changed

    def _with_copies(self, value: Any) -> Any:
        """Replace the errors inside plain data, and clean the keys that are not text."""
        if isinstance(value, BaseException):
            return self.copy(value)
        if isinstance(value, dict):
            pairs = [(self._clean(key) if isinstance(key, (tuple, frozenset)) else key, self._with_copies(item)) for key, item in value.items()]
            same = all(key is old and item is value[old] for (key, item), old in zip(pairs, value))
            return value if same else _restore(value, pairs)
        if isinstance(value, _CONTAINERS):
            items = [self._with_copies(item) for item in value]
            return value if all(item is old for item, old in zip(items, value)) else _restore(value, items)
        return value


def _restore(old: Any, items: list[Any]) -> Any:
    """Return the items, or for a dict the pairs, in a container like the old one."""
    if isinstance(old, dict):
        new = copy_module.copy(old)  # It may be a defaultdict, for example.
        new.clear()
        for key, item in items:
            new[key] = item
        return new
    return type(old)(*items) if hasattr(old, "_fields") else type(old)(items)


def _like(old: Any, new: Any) -> Any:
    """Give redacted data the types of the original, since redaction returns JSON types."""
    if isinstance(old, dict) and isinstance(new, dict) and len(old) == len(new):
        return _restore(old, [(key, _like(before, after)) for before, (key, after) in zip(old.values(), new.items())])
    if isinstance(old, _CONTAINERS) and isinstance(new, list) and not isinstance(old, dict):
        if len(old) == len(new):
            return _restore(old, [_like(before, after) for before, after in zip(old, new)])
        return tuple(new) if isinstance(old, tuple) else new  # Text blocks were joined.
    return new


def _attributes(error: BaseException) -> dict[str, Any]:
    """Return what the error keeps besides its arguments, also in slots, such as ``OSError.filename``."""
    values = {}
    for cls in type(error).__mro__:
        for name, item in vars(cls).items():
            if (inspect.ismemberdescriptor(item) or inspect.isgetsetdescriptor(item)) and not name.startswith("__"):
                if name != "args" and hasattr(error, name):
                    values[name] = getattr(error, name)
    return values | {name: value for name, value in vars(error).items() if name != "__notes__"}
