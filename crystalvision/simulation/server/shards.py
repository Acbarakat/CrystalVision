"""Games in several server processes.

    with GameServer(processes=4, thinkers=2) as server:
        game = server.create([deck, other_deck], seats=(None, "ismcts50"))
        game = server.play(game.id)

Every game lives in one process, a *shard*, with a :class:`~.registry.GameRegistry` of
its own, which has the same methods. A game with a policy that thinks for long goes to
one of the ``thinkers``, so the others answer at once whatever these do.

``server.submit(game_id, "act", 0, index, revision)`` returns a future instead of waiting
(``asyncio.wrap_future`` makes it awaitable), so one thread can serve many players.
``server.submit_all`` takes many requests at once, which costs much less than one after
the other: most of the time of a request is spent on the way.

Its methods are for programs of ours, not for requests from a network as they come: the
seat is whatever the caller says, and ``look`` runs any function.

The shards are forked after the cards and scripts were loaded, and share them: a shard
takes about 15 MB of its own, and a few KB for each game.
"""

from __future__ import annotations

import gc
import multiprocessing
import pickle
import threading
from collections.abc import Callable, Sequence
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


def _answer(registry: GameRegistry, method: str, args: tuple, kwargs: dict) -> tuple:
    """Whether a request has failed, and the answer or the error."""
    try:
        if method == "look":
            # An error on the way back would be one of all requests
            answer = pickle.loads(pickle.dumps(_look(registry, *args)))
        else:
            answer = getattr(registry, method)(*args, **kwargs)
        return False, answer
    except Exception as error:  # noqa: BLE001 - raised where it was asked for
        try:
            pickle.loads(pickle.dumps(error))
        except Exception:  # noqa: BLE001 - some errors cannot travel
            error = GameServerError(f"{type(error).__name__}: {error}")
        return True, error


def _serve(connection, options: dict) -> None:
    """What a shard does: answer requests, a list of them at a time."""
    registry = GameRegistry(**options)
    while True:
        try:
            requests = connection.recv()
        except EOFError:
            return
        if requests is None:
            return
        first, count, packed = requests
        try:
            requests = pickle.loads(packed)
        except Exception as error:  # noqa: BLE001 - a view nobody knows here
            error = GameServerError(f"{type(error).__name__}: {error}")
            answers = [(True, error)] * count
        else:
            answers = [_answer(registry, *request) for request in requests]
        connection.send((first, answers))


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
        self.count = 0  # of requests so far
        self.waiting: dict[int, list[Future]] = {}  # by the number of the first one
        self.dead = False
        self.reader = threading.Thread(target=self._read, name=name, daemon=True)

    def _read(self) -> None:
        """Hand the answers out."""
        while True:
            try:
                first, answers = self.connection.recv()
            except (EOFError, OSError):
                break
            for future, (failed, answer) in zip(self.waiting.pop(first), answers):
                if failed:
                    future.set_exception(answer)
                else:
                    future.set_result(answer)
        with self.lock:
            self.dead = True
            waiting, self.waiting = self.waiting, {}
        for futures in waiting.values():
            for future in futures:
                future.set_exception(ShardDied("The process of the game has ended"))

    def ask(self, method: str, *args, **kwargs) -> Future:
        return self.ask_all([(method, args, kwargs)])[0]

    def ask_all(self, requests: list[tuple]) -> list[Future]:
        """Send requests, each a method, its arguments and those with a name."""
        futures: list[Future] = [Future() for _ in requests]
        packed = pickle.dumps(requests)
        with self.lock:
            if self.dead:
                raise ShardDied("The process of the game has ended")
            first = self.count
            self.count += len(requests)
            self.waiting[first] = futures
            try:
                self.connection.send((first, len(requests), packed))
            except OSError:
                self.waiting.pop(first, None)
                raise ShardDied("The process of the game has ended") from None
        return futures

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
                key=lambda number: (
                    self._shards[number].dead,
                    self._shards[number].games,
                ),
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
        return self.submit_all([(game_id, method, *args)])[0]

    def submit_all(self, requests: Sequence[tuple]) -> list[Future]:
        """The same for many: each is what :meth:`submit` takes. Those about one shard
        travel together, and are answered in this order."""
        shares: dict[int, list[int]] = {}  # shard -> the places of its requests
        sent: list[tuple] = []
        for place, (game_id, method, *args) in enumerate(requests):
            if method not in ABOUT_GAMES and method != "look":
                raise ValueError(f"{method!r} is not one of {sorted(ABOUT_GAMES)}")
            number, name = self._shard(game_id)
            shares.setdefault(number, []).append(place)
            sent.append((method, (name, *args), {}))
        futures: list[Any] = [None] * len(sent)
        for number, places in shares.items():
            try:
                asked = self._shards[number].ask_all([sent[place] for place in places])
            except Exception as error:  # noqa: BLE001 - for those who asked
                asked = [Future() for _ in places]
                for future in asked:
                    future.set_exception(error)
            for place, future in zip(places, asked):
                futures[place] = self._answered(number, sent[place][0], future)
        return futures

    def _answered(self, number: int, method: str, answer: Future) -> Future:
        """The future for the caller, who knows a game by a longer name."""
        shard = self._shards[number]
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
