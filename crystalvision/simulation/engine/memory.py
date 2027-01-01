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

SEARCH_GC_THRESHOLDS = (1_500, 3, 3)
"""``gc.set_threshold`` while a search runs. New containers between collections: about one
simulated game's worth. Of the older ones: soon, because each simulated game leaves
some that were in use during a collection, and that adds up to more than the search."""

#: Whether the collector leaves the loaded data alone. (``gc.get_freeze_count`` does not
#: say: Python freezes some objects of its own.)
_frozen = False

_lock = threading.Lock()
_depth = 0
_saved: tuple[int, int, int] | None = None


@contextmanager
def fewer_gc_passes(thresholds: tuple[int, int, int] = SEARCH_GC_THRESHOLDS):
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
            if 0 < _saved[0] < thresholds[0]:
                gc.set_threshold(*thresholds)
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
    global _frozen
    gc.collect()
    gc.freeze()
    _frozen = True


def unfreeze_loaded_data() -> None:
    """Have the collector look at everything again."""
    global _frozen
    gc.unfreeze()
    _frozen = False


def forget_start() -> None:
    """Return memory that only importing and loading needed: free pieces, and machine
    code. Of that, half runs only at the start; what is needed again comes back.
    (Linux and the compiled engine; else nothing happens.)"""
    if _native is None or not os.path.exists("/proc/self/smaps"):
        return
    ranges, place = [], None
    with open("/proc/self/smaps", encoding="utf-8", errors="replace") as maps:
        for line in maps:
            parts = line.split()
            if not parts[0].endswith(":"):  # of the next mapping
                # Files, mapped to run or to read
                file = len(parts) > 5 and parts[5][0] == "/"
                place = parts[0] if file and parts[1] in ("r-xp", "r--p") else None
            elif place and parts[0] == "Anonymous:":
                if parts[1] == "0":  # else the loader has changed something there
                    start, end = (int(part, 16) for part in place.split("-"))
                    ranges.append((start, end - start))
    _native.give_back(ranges)


def free_finished_games() -> None:
    """Free the games played so far, before the next one needs as much memory again.

    Only where the loaded data is frozen: the collector then looks at nothing but what
    the last games left, in half a millisecond, and has less to do during the next.
    """
    if _frozen:
        from .scripting import get_registry

        get_registry().full_gc(0)  # its garbage keeps objects of the games alive
        gc.collect()


def share_loaded_data(more: Iterable = ()) -> None:
    """Before a process forks its workers: let them share what is loaded.

    Everything that the loaded modules hold (code, classes, the card database, the
    scripts, caches) lives until the process ends from here on, as it nearly always
    would. What only running functions hold, like results, and the variables of
    ``__main__`` are not part of that. Needs the compiled engine; else this is
    :func:`freeze_loaded_data`. :func:`unfreeze_loaded_data` ends it for the garbage
    collector.

    ``more``: what the modules hold where Python cannot see it, which is every typed
    ``str`` or ``int`` of a compiled class.
    """
    global _frozen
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
        forget_start()
    gc.freeze()
    _frozen = True
    if _native is not None:
        # Python keeps freed tuples, lists and so on for the next ones. This gives them
        # back: each worker's first collection would do it, all over the shared pages.
        gc.collect()
        if not (sys.flags.dev_mode or os.environ.get("PYTHONMALLOC")):
            _native.fill_gaps()
