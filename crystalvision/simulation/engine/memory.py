"""Memory of long runs (issue #128): the garbage collector, and what forked
processes share.

A finished simulation is a few thousand objects that refer to each other
(the game, its selectors and the closures on its stack), so only the cyclic
garbage collector frees it. Python runs that collector after every 700 new
containers, which a search creates in under a millisecond, and every so
often it walks every object in the process, card database and scripts
included.

A forked worker shares the memory of its parent, page by page, until one of
them writes to a page. Python writes a lot to what it only reads: it counts the
references to every object in the object. :func:`share_loaded_data` ends that
for what is loaded, and a worker keeps 3 MB to itself instead of 16.

Nothing here changes what a game does.
"""

from __future__ import annotations

import gc
import os
import sys
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from types import BuiltinFunctionType, FunctionType

try:
    from . import _native
except ImportError:  # the Python engine
    _native = None

SEARCH_GC_THRESHOLD = 5_000
"""New containers between collections while a search runs: a few simulated
games' worth, so that less than 1 MB waits to be freed."""

_lock = threading.Lock()
_depth = 0
_saved: tuple[int, int, int] | None = None


@contextmanager
def fewer_gc_passes(threshold: int = SEARCH_GC_THRESHOLD):
    """Collect garbage less often inside the block, then as before.

    The setting is process-wide, so blocks that overlap in different threads
    share it: the first one in changes it and the last one out restores it.
    A process that collects even less often, or has the collector off, is
    left alone.
    """
    global _depth, _saved
    with _lock:
        _depth += 1
        if _depth == 1:
            _saved = gc.get_threshold()
            if 0 < _saved[0] < threshold:
                gc.set_threshold(threshold, *_saved[1:])
    try:
        yield
    finally:
        with _lock:
            _depth -= 1
            if _depth == 0 and _saved is not None:
                gc.set_threshold(*_saved)
                _saved = None


def freeze_loaded_data() -> None:
    """Stop the collector from walking everything that is loaded right now.

    Call it once, after the card database, the scripts and any model are
    loaded and before games start (or before a pool forks its workers: the
    collector then does not write to those pages, so they stay shared).
    """
    gc.collect()
    gc.freeze()


def free_finished_games() -> None:
    """Free the games played so far, before the next one needs as much memory again.

    Only where the loaded data is frozen: the collector then looks at nothing but what
    the last games left, in half a millisecond, and has less to do during the next.
    """
    if gc.get_freeze_count():
        gc.collect()


def share_loaded_data(more: Iterable = ()) -> None:
    """Before a process forks its workers: let them share what is loaded.

    Everything that the loaded modules hold (code, classes, the card database, the
    scripts, caches) lives until the process ends from here on, as it nearly always
    would. What only running functions hold, like results, and the variables of
    ``__main__`` are not part of that. Needs the compiled engine; else this is
    :func:`freeze_loaded_data`. ``gc.unfreeze`` ends it for the garbage collector.

    ``more``: what the modules hold where Python cannot see it, which is every typed
    ``str`` or ``int`` of a compiled class.
    """
    gc.collect()
    if _native is not None:
        # It holds the last name of each method that a script called. Every call
        # brings its own copy of the name, and would free one between shared objects.
        sys._clear_type_cache()
        main = sys.modules.get("__main__")
        names = {} if main is None else vars(main)
        kinds = (type, FunctionType, BuiltinFunctionType)
        roots = [vars(m) for m in sys.modules.values() if m and m is not main]
        roots += [value for value in names.values() if isinstance(value, kinds)]
        types = [object]  # those of C code do not say what they hold
        for kind in types:
            types += type.__subclasses__(kind)
        roots += [vars(kind) for kind in set(types)]
        _native.keep_forever([*roots, *more], names)
        if not (sys.flags.dev_mode or os.environ.get("PYTHONMALLOC")):
            _native.fill_gaps()
    gc.freeze()
