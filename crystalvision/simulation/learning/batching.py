"""Batched network inference for many games at once. Opt-in (issue #128).

A GPU evaluates a hundred positions in about the time of one. So many games run
side by side, each stops where it needs the network, and one pass answers them all:

* :class:`LockStep`: games of one process take turns. A pass runs when every
  live game waits for one, so the batches, and with them the results, are the
  same in every run with the same tasks, number of games and device. If a pass
  runs elsewhere (on a GPU, or in another process), the games form two halves:
  while one half waits for its pass, the other one plays;
* :class:`InferenceServer`: one process that owns the model, for games in
  several processes. Those send positions instead of loading torch, which is
  nearly all the memory of a network player. Which positions share a pass then
  depends on timing;
* :func:`play_batched`: plays a list of tasks with both.

**Results are not those of the one-at-a-time evaluator.** Padding and other
matrix kernels change the last bits of the logits and so, rarely, a move.
Exact play is the default everywhere, and almost as fast since the network is
compiled (``inference.py``). Ladders, training and registered experiments never
use this module; only a program that calls it does.

Games that take turns are greenlets if that package is installed (it is in the
``simulation`` group), and threads otherwise. The games are the same. But a
thread that waits takes 50 to 100 microseconds to wake up, which is about as
much as a position costs besides.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import partial
from multiprocessing.connection import Client, Connection, Listener, wait
from queue import Empty, SimpleQueue

import numpy as np

from . import encoder as enc
from .evaluation import PackedBatch, answers_of, packed_shape, provide

try:
    import greenlet
except ImportError:
    greenlet = None

GAMES = 32
"""Games side by side in one process."""
AHEAD = 2
"""Passes that the server may have begun but not answered."""

_NO_TASK = object()


class BatchingStopped(BaseException):
    """Another game of the same run failed, so this one was stopped.

    Not an ``Exception``: a runner that records a crashed game and plays on
    must not take this for one.
    """


class _Ended:
    """What a game's thread hands over when a task is finished."""

    def __init__(self, result=None, error: BaseException | None = None) -> None:
        self.result = result
        self.error = error


class _Game:
    """Plays tasks one after the other, but only while :meth:`resume` waits for it.

    In effect a coroutine whose body is ordinary code: the engine has state
    for the whole process (the Lua runtime for one), so two games must never
    run at the same time, only take turns.
    """

    def __init__(self, play: Callable, evaluators: dict) -> None:
        self._play = play
        self._players = {
            checkpoint: _TurnEvaluator(self, checkpoint, evaluator)
            for checkpoint, evaluator in evaluators.items()
        }
        self._stopped = False

    def resume(self, given):
        """Hand over ``given`` and run until the next request, returned."""
        raise NotImplementedError

    def stop(self) -> None:
        """End the game where it is."""
        raise NotImplementedError

    def runs(self) -> bool:
        """Whether whoever asks is part of this game."""
        raise NotImplementedError

    def _hand_over(self, request):
        raise NotImplementedError

    def ask(self, request):
        """In this game: hand over ``request`` and wait for the answer."""
        if not self._stopped:
            answer = self._hand_over(request)
        if self._stopped:
            raise BatchingStopped
        return answer

    def _run(self, task) -> None:
        try:
            with provide(self._players):
                while not self._stopped:
                    try:
                        ended = _Ended(self._play(task))
                    except BatchingStopped:
                        raise
                    except BaseException as error:  # noqa: BLE001 - raised by LockStep
                        ended = _Ended(error=error)
                    task = self.ask(ended)
        except BatchingStopped:
            pass


class _GameThread(_Game):
    """A game in a thread of its own"""

    def __init__(self, play: Callable, evaluators: dict) -> None:
        super().__init__(play, evaluators)
        self._given: SimpleQueue = SimpleQueue()
        self._asked: SimpleQueue = SimpleQueue()
        self._thread = threading.Thread(
            target=lambda: self._run(self._given.get()), daemon=True
        )

    def resume(self, given):
        if self._thread.ident is None:
            self._thread.start()
        self._given.put(given)
        return self._asked.get()

    def stop(self) -> None:
        if self._thread.ident is not None:
            self._stopped = True
            self._given.put(None)
            self._thread.join()

    def runs(self) -> bool:
        return threading.current_thread() is self._thread

    def _hand_over(self, request):
        self._asked.put(request)
        return self._given.get()


class _GameGreenlet(_Game):
    """A game with a stack of its own: to change to it is little more than a call."""

    def __init__(self, play: Callable, evaluators: dict) -> None:
        super().__init__(play, evaluators)
        self._greenlet = greenlet.greenlet(self._run)

    def resume(self, given):
        self._greenlet.parent = greenlet.getcurrent()  # who goes on after that
        return self._greenlet.switch(given)

    def stop(self) -> None:
        if self._greenlet:  # began, and is not over
            self._stopped = True
            self.resume(None)

    def runs(self) -> bool:
        return greenlet.getcurrent() is self._greenlet

    def _hand_over(self, request):
        return self._greenlet.parent.switch(request)


class _TurnEvaluator:
    """The evaluator a network policy gets in a :class:`_Game`."""

    def __init__(self, game: _Game, checkpoint, evaluator) -> None:
        self.game = game
        self.checkpoint = checkpoint
        self.evaluator = evaluator

    def evaluate(self, encoding: dict):
        return self.evaluate_many([encoding])[0]

    def evaluate_many(self, encodings: list) -> list:
        if not self.game.runs():  # used after its game
            return self.evaluator.evaluate_many(encodings)
        return self.game.ask((self.checkpoint, encodings))


class LockStep:
    """Plays games in turns and answers their network requests together.

    ``evaluators`` maps a checkpoint to an evaluator with ``evaluate_many``.
    One game runs at a time, in a fixed order, so the batches do not depend
    on timing. If all evaluators have ``overlaps``, and so ``start_many``, one
    half of the games plays while the network has the positions of the other.
    """

    def __init__(self, evaluators: dict, games: int = GAMES) -> None:
        if games < 1:
            raise ValueError("games must be >= 1")
        self.evaluators = dict(evaluators)
        self.games = int(games)

    def play(self, play: Callable, tasks: Iterable) -> Iterator[tuple]:
        """Yield ``(task, play(task))`` as the games end.

        The first failure stops the other games and is raised here.
        """
        tasks = iter(tasks)
        kind = _GameThread if greenlet is None else _GameGreenlet
        games = [kind(play, self.evaluators) for _ in range(self.games)]
        apart = all(getattr(e, "overlaps", False) for e in self.evaluators.values())
        parts = 2 if apart and len(games) > 1 else 1
        current: dict[_Game, object] = {}
        # What waits for the answers to each half, first for none
        under_way = [
            partial(dict.fromkeys, games[part::parts]) for part in range(parts)
        ]
        try:
            while under_way:
                answers = under_way.pop(0)()
                requests: dict[_Game, tuple] = {}
                for game, answer in answers.items():
                    # Where a game ends, the next one starts at once, so
                    # that its first request is part of this pass.
                    while game not in requests:
                        if game not in current:
                            answer = next(tasks, _NO_TASK)
                            if answer is _NO_TASK:
                                break
                            current[game] = answer
                        asked = game.resume(answer)
                        if isinstance(asked, _Ended):
                            if asked.error is not None:
                                raise asked.error
                            yield current.pop(game), asked.result
                        else:
                            requests[game] = asked
                if requests:
                    under_way.append(self._start(requests))
        finally:
            for game in games:
                game.stop()

    def _start(self, requests: dict) -> Callable[[], dict]:
        """Begin one pass per checkpoint. The function returned waits for them:
        game -> its answers, in the order of the games."""
        batches: dict = {}
        for checkpoint, encodings in requests.values():
            batches.setdefault(checkpoint, []).extend(encodings)
        passes = {}
        for checkpoint, encodings in batches.items():
            evaluator = self.evaluators[checkpoint]
            if getattr(evaluator, "overlaps", False):
                passes[checkpoint] = evaluator.start_many(encodings)
            else:
                passes[checkpoint] = partial(list, evaluator.evaluate_many(encodings))

        def finish() -> dict:
            results = {checkpoint: iter(end()) for checkpoint, end in passes.items()}
            return {
                game: [next(results[checkpoint]) for _ in encodings]
                for game, (checkpoint, encodings) in requests.items()
            }

        return finish


# ----------------------------------------------------------------------
# One process that owns the models
# ----------------------------------------------------------------------
class RemoteEvaluator:
    """Asks an :class:`InferenceServer`. Needs neither torch nor the model."""

    overlaps = True

    def __init__(self, address, checkpoint: str) -> None:
        self.address = address
        self.checkpoint = str(checkpoint)
        self.table = enc.CardTable()
        self._connection: Connection | None = None
        self._lock = threading.Lock()
        self._forget()

    def _forget(self) -> None:
        self._sent = 0  # rows of the table that the server has
        self._asked = self._answered = 0  # messages
        self._answers: dict[int, object] = {}  # which nobody has waited for yet

    def evaluate(self, encoding: dict):
        return self.evaluate_many([encoding])[0]

    def evaluate_many(self, encodings) -> list:
        return self.start_many(encodings)()

    def start_many(self, encodings) -> Callable[[], list]:
        """Send them. The function returned waits for the result."""
        with self._lock:
            table = self.table
            positions = [enc.as_position(x) for x in encodings]
            batch = PackedBatch(packed_shape(positions))
            batch.put(positions, [table.rows_of(x) for x in positions])
            if self._connection is None:
                self._connection = Client(
                    self.address, authkey=multiprocessing.current_process().authkey
                )
            new = table.codes[self._sent :], table.rows[self._sent :]
            self._connection.send((self.checkpoint, new, batch.shape))
            self._connection.send_bytes(batch.memory)
            self._sent = len(table.codes)
            number = self._asked
            self._asked += 1

        def finish() -> list:
            answer = self._answer(number)
            if isinstance(answer, Exception):
                raise answer
            return answers_of(answer, positions)

        return finish

    def _answer(self, number: int):
        """The answer to a message. They come in the order of the messages."""
        with self._lock:
            while number not in self._answers:
                self._answers[self._answered] = self._connection.recv()
                self._answered += 1
            return self._answers.pop(number)

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None
            self._forget()


def _load(checkpoints, device: str | None, max_batch: int) -> dict:
    from . import network as net

    # CUDA repeats its results only with this set before it starts.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    net.cpu_inference_mode(1)
    return {
        checkpoint: net.BatchedEvaluator(
            net.load_checkpoint(checkpoint)[0], device, max_batch
        )
        for checkpoint in checkpoints
    }


def _counters(evaluators: dict) -> dict:
    return {
        checkpoint: {
            "passes": evaluator.calls,
            "positions": evaluator.evaluated,
            "seconds": evaluator.seconds,
        }
        for checkpoint, evaluator in evaluators.items()
    }


class _Client:
    """A :class:`RemoteEvaluator`, as the server sees it"""

    def __init__(self, connection: Connection) -> None:
        self.connection = connection
        #: For each of its rows of the card table, the row here; and one more
        self.rows = np.zeros(1, dtype=np.int32)

    def fileno(self) -> int:
        return self.connection.fileno()

    def read(self, evaluators: dict) -> tuple[str, PackedBatch]:
        checkpoint, (codes, features), shape = self.connection.recv()
        batch = PackedBatch(shape, self.connection.recv_bytes())
        table = evaluators[checkpoint].table
        new = [table.add_features(code, f) for code, f in zip(codes, features)]
        self.rows = np.concatenate([self.rows[:-1], new, [0]]).astype(np.int32)
        return checkpoint, batch


def _serve(control: Connection, checkpoints: list[str], options: dict) -> None:
    """The server process: answer whatever is waiting, all in one pass."""
    try:
        evaluators = _load(checkpoints, **options)
        listener = Listener(authkey=multiprocessing.current_process().authkey)
    except Exception as error:  # noqa: BLE001 - raised by the parent
        control.send(error)
        return
    control.send(listener.address)
    clients: list[_Client] = []
    arrived, notice = multiprocessing.Pipe(duplex=False)

    def accept() -> None:
        while True:
            try:
                clients.append(_Client(listener.accept()))
                notice.send(None)
            except multiprocessing.AuthenticationError:
                continue
            except OSError:  # the listener was closed
                return

    threading.Thread(target=accept, daemon=True).start()
    under_way: list[Callable[[], None]] = []  # passes, and who gets the results
    while True:
        # While a pass runs, the positions for the next one are made ready.
        ready = wait([control, arrived, *clients], 0 if under_way else None)
        if control in ready:  # the parent asks for the counters, or is gone
            try:
                control.recv()
            except EOFError:
                pass
            else:
                control.send(_counters(evaluators))
            listener.close()
            return
        if arrived in ready:
            arrived.recv()
        asked: dict[str, list[tuple[_Client, PackedBatch]]] = {}
        for client in ready:
            if client is arrived:
                continue
            try:
                checkpoint, batch = client.read(evaluators)
            except (EOFError, OSError):
                clients.remove(client)
                continue
            asked.setdefault(checkpoint, []).append((client, batch))
        for checkpoint, batches in asked.items():
            while batches:
                together, batches = _shared(batches, options["max_batch"])
                under_way.append(_start_together(evaluators[checkpoint], together))
        if len(under_way) > (AHEAD if asked else 0):
            under_way.pop(0)()


def _shared(batches: list, most: int) -> tuple[list, list]:
    """Those that share a pass with the first one, and the others"""
    count = positions = 0
    for _client, batch in batches:
        positions += batch.shape[0]
        if count and positions > most:
            break
        count += 1
    return batches[:count], batches[count:]


def _start_together(evaluator, asked: list) -> Callable[[], None]:
    """Begin a pass for what several clients ask. The function returned waits for it and
    sends the answers."""
    b, e, a = zip(*[batch.shape for _client, batch in asked])

    def fill(whole: PackedBatch) -> None:
        first = 0
        for client, batch in asked:
            whole.join(first, batch, client.rows)
            first += len(batch.arrays["rows"])

    try:
        end = evaluator.start((sum(b), max(e), max(a)), fill)
    except Exception as error:  # noqa: BLE001 - raised by the clients
        end = partial(_fail, error)

    def finish() -> None:
        try:
            block, first = end(), 0
        except Exception as error:  # noqa: BLE001 - raised by the clients
            block = RuntimeError(f"inference failed: {error!r}")
        for client, batch in asked:
            answer = block
            if not isinstance(block, Exception):
                count, _entities, actions = batch.shape
                rows = block[first : first + count]
                answer = np.concatenate([rows[:, :actions], rows[:, -1:]], axis=1)
                first += count
            try:
                client.connection.send(answer)
            except OSError:  # it is gone; the next look at it says so too
                pass

    return finish


def _fail(error: Exception):
    raise error


class InferenceServer:
    """A process that evaluates positions for games in other processes.

    ``device`` is ``"cuda"``, ``"cpu"`` or None (the GPU if there is one).
    Use it as a context manager; ``address`` goes to :class:`RemoteEvaluator`
    in this process or in one it starts.
    """

    def __init__(
        self, checkpoints: Sequence, device: str | None = None, max_batch: int = 512
    ) -> None:
        self.checkpoints = [str(path) for path in checkpoints]
        self.options = {"device": device, "max_batch": int(max_batch)}
        self.address = None
        self.counters: dict = {}

    def __enter__(self) -> InferenceServer:
        # A fresh process: CUDA does not survive a fork, and the server needs
        # nothing this one has loaded.
        context = multiprocessing.get_context("spawn")
        self._control, theirs = context.Pipe()
        self._process = context.Process(
            target=_serve, args=(theirs, self.checkpoints, self.options), daemon=True
        )
        self._process.start()
        theirs.close()
        try:
            answer = self._control.recv()
        except EOFError:
            answer = RuntimeError("the inference server did not start")
        if isinstance(answer, Exception):
            self._process.join()
            raise answer
        self.address = answer
        return self

    def __exit__(self, *_exc) -> None:
        try:
            self._control.send("stop")
            self.counters = self._control.recv()
        except (EOFError, OSError):
            pass
        self._control.close()
        self._process.join(timeout=10)
        if self._process.is_alive():
            self._process.terminate()


# ----------------------------------------------------------------------
# Playing a list of tasks
# ----------------------------------------------------------------------
_worker: dict = {}


def _start_worker(play, tasks, counter, results, address, checkpoints, games) -> None:
    _worker.update(
        play=play,
        tasks=tasks,
        counter=counter,
        results=results,
        address=address,
        checkpoints=checkpoints,
        games=games,
    )


def _work(_number: int) -> None:
    """One worker: takes the next task whenever one of its games ends."""
    w = _worker

    def indices():
        while True:
            with w["counter"].get_lock():
                index = w["counter"].value
                w["counter"].value += 1
            if index >= len(w["tasks"]):
                return
            yield index

    evaluators = {c: RemoteEvaluator(w["address"], c) for c in w["checkpoints"]}
    try:
        for ended in LockStep(evaluators, w["games"]).play(
            lambda index: w["play"](w["tasks"][index]), indices()
        ):
            w["results"].put(ended)
    except BaseException:
        w["counter"].value = len(w["tasks"])  # the other workers start no more
        raise
    finally:
        for evaluator in evaluators.values():
            evaluator.close()


def play_batched(
    play: Callable,
    tasks: Sequence,
    checkpoints: Sequence,
    *,
    workers: int = 0,
    games: int = GAMES,
    device: str | None = None,
    max_batch: int = 512,
    counters: dict | None = None,
) -> Iterator[tuple[int, object]]:
    """Yield ``(index of the task, play(task))`` as games end.

    ``checkpoints`` names the networks the tasks play with; their players get
    them through ``evaluation.provided``. ``workers=0`` plays everything in
    this process with its own copy of the model, and repeats exactly. More
    workers share one :class:`InferenceServer`; ``games`` is per process.
    ``counters`` receives the passes, positions and seconds of each network.
    """
    checkpoints = [str(path) for path in checkpoints]
    tasks = list(tasks)
    games = max(1, min(games, len(tasks)))
    if workers <= 0:
        evaluators = _load(checkpoints, device, max_batch)
        yield from LockStep(evaluators, games).play(
            lambda index: play(tasks[index]), range(len(tasks))
        )
        if counters is not None:
            counters.update(_counters(evaluators))
        return
    from .pool import game_pool

    context = multiprocessing.get_context()
    counter, results = context.Value("q", 0), context.Queue()
    with InferenceServer(checkpoints, device, max_batch) as server:
        shared = (play, tasks, counter, results, server.address, checkpoints, games)
        with game_pool(workers, _start_worker, shared) as pool:
            running = [pool.submit(_work, number) for number in range(workers)]
            yield from _results(results, running, len(tasks))
    if counters is not None:
        counters.update(server.counters)


def _results(results, running, total: int) -> Iterator[tuple[int, object]]:
    received = 0
    while received < total:
        try:
            yield results.get(timeout=0.5)
            received += 1
        except Empty:
            for future in running:
                if future.done():
                    future.result()  # raises what stopped the worker
    for future in running:
        future.result()
