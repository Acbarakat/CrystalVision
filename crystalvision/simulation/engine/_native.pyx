# cython: language_level=3
"""Small helpers of the compiled engine."""

from _thread import get_ident

cdef extern from "Python.h":
    int PyObject_GenericSetAttr(object instance, object name, object value) except -1


def set_attribute(object instance, str name, object value):
    """``object.__setattr__``, which refuses typed classes that define their
    own ``__setattr__``."""
    PyObject_GenericSetAttr(instance, name, value)


_shown = set()


def show_fields(object instance, tuple names):
    """The ``repr`` of a dataclass. The one Cython writes itself works only
    in the thread that imported the module."""
    key = (id(instance), get_ident())
    if key in _shown:  # inside its own fields
        return "..."
    _shown.add(key)
    try:
        shown = ", ".join([f"{name}={getattr(instance, name)!r}" for name in names])
        return f"{type(instance).__qualname__}({shown})"
    finally:
        _shown.discard(key)
