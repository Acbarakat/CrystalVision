"""Games in several server processes.

    with GameServer(processes=4, thinkers=2) as server:
        game = server.create([deck, other_deck], seats=(None, "ismcts50"))
        game = server.play(game.id)

Every game lives in one process, a *shard*, with a :class:`~.registry.GameRegistry` of
its own, which has the same methods. A game with a policy that thinks for long goes to
one of the ``thinkers``, so the others answer at once whatever these do.

``server.submit(game_id, "act", 0, index, revision)`` returns a future instead of waiting
(``asyncio.wrap_future`` makes it awaitable), so one thread can serve many players.

The shards are forked after the cards and scripts were loaded, and share them: a shard
takes about 15 MB of its own, and a few KB for each game.
"""

from __future__ import annotations

import gc
import itertools
import multiprocessing
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from ..engine.actions import Payment
from ..engine.memory import freeze_loaded_data
from ..learning.pool import load_game_data
from .registry import GameRegistry, GameServerError, GameStatus, UnknownGame

#: What a shard does for others: methods of ``GameRegistry`` whose first argument is a
#: game
ABOUT_GAMES = frozenset(
    ("status", "actions", "payments", "log", "act", "play", "close", "export")
)
#: Policies that answer within about a millisecond
QUICK = frozenset((None, "random", "bd_init", "snapshot_det", "snapshot_heur"))


class ShardDied(GameServerError):
    """The process of the game has ended, and the game with it."""


def _look(registry: GameRegistry, game_id: str, view: Callable, *args) -> Any:
    with registry.look(game_id) as game:
        return view(game, *args)


def _serve(connection, options: dict) -> None:
    """What a shard does: answer one request after the other."""
    registry = GameRegistry(**options)
    while True:
        try:
            request = connection.recv()
        except EOFError:
            return
        if request is None:
            return
        number, method, args, kwargs = request
        try:
            if method == "look":
                answer = _look(registry, *args)
            else:
                answer = getattr(registry, method)(*args, **kwargs)
            failed = False
        except Exception as error:  # noqa: BLE001 - raised where it was asked for
            answer, failed = error, True
        try:
            connection.send((number, failed, answer))
        except (TypeError, AttributeError, ValueError) as error:  # cannot be pickled
            connection.send((number, True, TypeError(f"{method}: {error}")))


class _Shard:
    """One process, seen from outside."""

    def __init__(self, context, options: dict, name: str) -> None:
        self.connection, theirs = context.Pipe()
        self.process = context.Process(
            target=_serve, args=(theirs, options), name=name, daemon=True
        )
        self.process.start()
        theirs.close()
        self.games = 0
        self.lock = threading.Lock()
        self.numbers = itertools.count()
        self.waiting: dict[int, Future] = {}
        self.dead = False
        self.reader = threading.Thread(target=self._read, name=name, daemon=True)

    def _read(self) -> None:
        """Hand the answers out."""
        while True:
            try:
                number, failed, answer = self.connection.recv()
            except (EOFError, OSError):
                break
            future = self.waiting.pop(number)
            if failed:
                future.set_exception(answer)
            else:
                future.set_result(answer)
        with self.lock:
            self.dead = True
            waiting, self.waiting = self.waiting, {}
        for future in waiting.values():
            future.set_exception(ShardDied("The process of the game has ended"))

    def ask(self, method: str, *args, **kwargs) -> Future:
        future: Future = Future()
        with self.lock:
            if self.dead:
                raise ShardDied("The process of the game has ended")
            number = next(self.numbers)
            self.waiting[number] = future
            try:
                self.connection.send((number, method, args, kwargs))
            except (BrokenPipeError, OSError):
                self.waiting.pop(number, None)
                raise ShardDied("The process of the game has ended") from None
            except BaseException:  # the request cannot be pickled
                self.waiting.pop(number, None)
                raise
        return future

    def end(self) -> None:
        with self.lock:
            if not self.dead:
                try:
                    self.connection.send(None)
                except OSError:
                    pass
        self.process.join(timeout=5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.connection.close()


class GameServer:
    """Games in ``processes`` shards and ``thinkers`` more for slow policies.

    ``options`` are those of :class:`~.registry.GameRegistry`, for each shard. Use it in
    a ``with`` block, or call :meth:`end`."""

    def __init__(self, processes: int = 1, thinkers: int = 0, **options) -> None:
        if processes < 1 or thinkers < 0:
            raise ValueError("A server needs at least one process")
        context = multiprocessing.get_context()
        self._frozen = context.get_start_method() == "fork"
        if self._frozen:
            load_game_data()
            freeze_loaded_data()
        self._shards = [
            _Shard(context, options, f"games-{number}")
            for number in range(processes + thinkers)
        ]
        for shard in self._shards:  # threads only after the last fork
            shard.reader.start()
        self._quick = range(processes)
        self._slow = range(processes, processes + thinkers) or self._quick
        self._lock = threading.Lock()

    def __enter__(self) -> GameServer:
        return self

    def __exit__(self, *_error) -> None:
        self.end()

    def end(self) -> None:
        """End all games and processes."""
        for shard in self._shards:
            shard.end()
        if self._frozen:
            gc.unfreeze()
            self._frozen = False

    # ------------------------------------------------------------------
    def create(self, decks, seed=None, seats=(None, None), **options) -> GameStatus:
        """``GameRegistry.create``, in the shard that has the fewest games."""
        return self.submit_create(decks, seed, seats, **options).result()

    def submit_create(self, decks, seed=None, seats=(None, None), **options) -> Future:
        quick = all(isinstance(seat, str | None) and seat in QUICK for seat in seats)
        with self._lock:
            number = min(
                self._quick if quick else self._slow,
                key=lambda number: (self._shards[number].dead, self._shards[number].games),
            )
            shard = self._shards[number]
            shard.games += 1
        try:
            answer = shard.ask("create", decks, seed, seats, **options)
        except BaseException:
            self._ended(shard)
            raise
        future: Future = Future()

        def created(done: Future) -> None:
            error = done.exception()
            if error is not None:
                self._ended(shard)
                future.set_exception(error)
            else:
                future.set_result(_renamed(done.result(), number))

        answer.add_done_callback(created)
        return future

    def _ended(self, shard: _Shard) -> None:
        with self._lock:
            shard.games -= 1

    def _shard(self, game_id: str) -> tuple[int, str]:
        """Where a game is, and what it is called there."""
        number, mark, name = game_id.partition(":")
        if not mark or not number.isdigit() or int(number) >= len(self._shards):
            raise UnknownGame(f"There is no game {game_id!r}")
        return int(number), name

    def submit(self, game_id: str, method: str, *args) -> Future:
        """Ask for ``GameRegistry.method(game_id, *args)``."""
        if method not in ABOUT_GAMES and method != "look":
            raise ValueError(f"{method!r} is not one of {sorted(ABOUT_GAMES)}")
        number, name = self._shard(game_id)
        shard = self._shards[number]
        answer = shard.ask(method, name, *args)
        if method == "close":
            answer.add_done_callback(
                lambda done: done.exception() or self._ended(shard)
            )
        if method not in ("status", "act", "play"):
            return answer
        future: Future = Future()

        def answered(done: Future) -> None:
            error = done.exception()
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(_renamed(done.result(), number))

        answer.add_done_callback(answered)
        return future

    # Those of ``GameRegistry``, for a game wherever it is
    def status(self, game_id: str) -> GameStatus:
        return self.submit(game_id, "status").result()

    def actions(self, game_id: str, seat: int) -> list:
        return self.submit(game_id, "actions", seat).result()

    def payments(self, game_id: str, seat: int, index: int) -> list[Payment]:
        return self.submit(game_id, "payments", seat, index).result()

    def act(
        self,
        game_id: str,
        seat: int,
        index: int,
        revision: int,
        payment: Payment | None = None,
    ) -> GameStatus:
        return self.submit(game_id, "act", seat, index, revision, payment).result()

    def play(self, game_id: str, limit: int | None = None) -> GameStatus:
        return self.submit(game_id, "play", limit).result()

    def log(self, game_id: str, since: int = 0) -> list[str]:
        return self.submit(game_id, "log", since).result()

    def export(self, game_id: str) -> dict:
        return self.submit(game_id, "export").result()

    def close(self, game_id: str) -> None:
        self.submit(game_id, "close").result()

    def look(self, game_id: str, view: Callable, *args) -> Any:
        """``view(game, *args)`` for the engine's ``Game``. ``view`` runs where the game
        is, so it must be a function of a module, and its result can be pickled."""
        return self.submit(game_id, "look", view, *args).result()

    def games(self) -> list[GameStatus]:
        """All games of the shards that are alive."""
        asked = [
            (number, shard.ask("games"))
            for number, shard in enumerate(self._shards)
            if not shard.dead
        ]
        return [
            _renamed(status, number)
            for number, future in asked
            for status in future.result()
        ]

    def expire(self, idle: float | None = None) -> list[str]:
        """``GameRegistry.expire`` in every shard."""
        old = []
        for number, shard in enumerate(self._shards):
            if not shard.dead:
                names = shard.ask("expire", idle).result()
                old += [f"{number}:{name}" for name in names]
                with self._lock:
                    shard.games -= len(names)
        return old


def _renamed(status: GameStatus, number: int) -> GameStatus:
    """``status`` with the name of the game that says in which shard it is."""
    return GameStatus(
        f"{number}:{status.id}",
        status.revision,
        status.seat,
        status.over,
        status.winner,
    )
