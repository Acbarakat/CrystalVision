"""One process pool for every run that plays many games (issue #128).

A worker needs the card database, the Lua scripts, the starter decks and,
for network players, the weights (and torch where the compiled network does
not run). Loaded by each worker, that is about a second and 50 MB (700 MB
with torch) per process. :func:`game_pool`
loads it once in the parent and forks, so the workers share those pages and
each one adds only what its own games change.
"""

from __future__ import annotations

import gc
import multiprocessing
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import contextmanager

from ..engine.memory import freeze_loaded_data


class InlineExecutor:
    """``workers <= 0``: run each task in this process when submitted."""

    def submit(self, fn, *args, **kwargs) -> Future:
        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as error:  # noqa: BLE001 - surfaced by result()
            future.set_exception(error)
        return future

    def map(self, fn, *iterables, chunksize: int = 1):
        return map(fn, *iterables)


def load_game_data() -> None:
    """Load what every game needs: cards, scripts and starter decks."""
    from . import extended as ext

    ext._setup()
    try:
        from ..engine.scripting import get_registry
    except ImportError:  # lupa (simulation group) is not installed
        return
    get_registry()


@contextmanager
def game_pool(
    workers: int,
    initializer: Callable | None = None,
    initargs: tuple = (),
    preload: Iterable[Callable[[], object]] = (),
):
    """An executor for games (``submit`` and ``map``).

    ``preload`` lists further loaders to call before forking, for example a
    cached checkpoint loader; the cache each one fills is what the workers
    share. They must not start threads or use CUDA, neither of which survives
    a fork. Where processes cannot fork (Windows, macOS by default) every
    worker loads its own copy, as before.
    """
    if workers <= 0:
        if initializer is not None:
            initializer(*initargs)
        yield InlineExecutor()
        return
    context = multiprocessing.get_context()
    forks = context.get_start_method() == "fork"
    if forks:
        load_game_data()
        for load in preload:
            load()
        freeze_loaded_data()
    try:
        with ProcessPoolExecutor(
            workers, mp_context=context, initializer=initializer, initargs=initargs
        ) as pool:
            yield pool
    finally:
        if forks:
            gc.unfreeze()
