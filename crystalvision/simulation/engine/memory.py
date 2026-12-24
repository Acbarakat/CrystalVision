"""Python garbage collector settings for long runs (issue #128).

A finished simulation is a few thousand objects that refer to each other
(the game, its selectors and the closures on its stack), so only the cyclic
garbage collector frees it. Python runs that collector after every 700 new
containers, which a search creates in under a millisecond, and every so
often it walks every object in the process, card database and scripts
included. Neither setting here changes what a game does.
"""

from __future__ import annotations

import gc
import threading
from contextlib import contextmanager

SEARCH_GC_THRESHOLD = 50_000
"""New containers between collections while a search runs: a few simulated
games' worth, so at most a few MB wait to be freed."""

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
