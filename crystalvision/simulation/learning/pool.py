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
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from ..engine.memory import share_loaded_data, unfreeze_loaded_data

if TYPE_CHECKING:
    from concurrent.futures import Future


class InlineExecutor:
    """``workers <= 0``: run each task in this process when submitted."""

    def submit(self, fn, *args, **kwargs) -> Future:
        from concurrent.futures import Future

        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as error:  # noqa: BLE001 - surfaced by result()
            future.set_exception(error)
        return future

    def map(self, fn, *iterables, chunksize: int = 1):
        return map(fn, *iterables)


#: How many games :func:`rehearse` plays for each kind of decks
REHEARSALS = 4


@lru_cache(maxsize=1)
def rehearse() -> None:
    """Play a few short games. What the engine works out once per card or per text is
    then there, and so are Python's notes about the code it runs: in the parent, for
    all workers, and not in each of them. No game depends on that."""
    from . import extended as ext
    from . import phase2g
    from ..engine.flat.printings import NotFlat, current_printings
    from .decks import opus1_pool
    from .harness import play_game
    from .ismcts import ISMCTSPolicy
    from .policies import RandomPolicy

    for card in opus1_pool():
        try:
            current_printings().number(card)
        except NotFlat:  # its games are played on objects
            pass

    weights, _provenance = phase2g.load_weights(
        Path(__file__).parent / "weights" / "phase1_cards_random_opus1_select.json"
    )
    for number in range(REHEARSALS):
        for condition in ("starter_mix", "random_opus1"):
            decks, pair, _label = ext.game_decks(condition, number, number)
            others = (
                RandomPolicy(number),
                ISMCTSPolicy(iterations=2, seed=number, early_stop=True),
            )
            for other in others:
                play_game(
                    decks,
                    pair,
                    (other, phase2g.FrozenSnapshotPolicy(weights, number)),
                    seed=number,
                    sub_decisions="heuristic" if number % 2 else None,
                )


def _texts() -> list:
    """The numbers and texts of all cards and scripts, for ``share_loaded_data``."""
    from ..engine.cards import _card_values, load_card_database
    from ..engine.scripting import get_registry

    cards = load_card_database().cards
    found: list = [
        _card_values(card) for card in getattr(cards, "_made", cards).values()
    ]
    for script in get_registry()._scripts.values():
        found += [script.code, script.packed]
    return found


def load_game_data() -> None:
    """Load what every game needs: cards, scripts and starter decks."""
    from . import extended as ext

    ext._setup()
    try:
        from ..engine.scripting import get_registry
    except ImportError:  # lupa (simulation group) is not installed
        return
    get_registry()


def share_game_data(preload: Iterable[Callable[[], object]] = ()) -> None:
    """Load what games need, and have the processes forked from here on share it."""
    load_game_data()
    for load in preload:
        load()
    try:
        from ..engine.scripting import get_registry
    except ImportError:  # no games without lupa (simulation group)
        share_loaded_data()
        return
    rehearse()
    gc.collect()  # the rehearsed games, then what Lua held for them
    get_registry().settle()
    share_loaded_data(_texts())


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
    # All that a pool needs, for the workers to share it
    import multiprocessing.popen_fork
    import multiprocessing.queues
    import multiprocessing.synchronize
    from concurrent.futures import ProcessPoolExecutor

    context = multiprocessing.get_context()
    forks = context.get_start_method() == "fork"
    if forks:
        share_game_data(preload)
    try:
        with ProcessPoolExecutor(
            workers, mp_context=context, initializer=initializer, initargs=initargs
        ) as pool:
            yield pool
    finally:
        if forks:
            unfreeze_loaded_data()
