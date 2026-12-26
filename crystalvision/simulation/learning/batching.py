"""Batched network inference for many games at once. Opt-in (issue #128).

A network player spends most of a decision inside the network, and a GPU
evaluates a hundred positions in about the time of one. So many games run side
by side, each stops where it needs the network, and one pass answers them all:

* :class:`LockStep`: games of one process take turns. A pass runs when every
  live game waits for one, so the batches, and with them the results, are the
  same in every run with the same tasks, number of games and device;
* :class:`InferenceServer`: one process that owns the model, for games in
  several processes. Those send positions instead of loading torch, which is
  nearly all the memory of a network player. Which positions share a pass then
  depends on timing;
* :func:`play_batched`: plays a list of tasks with both.

**Results are not those of the one-at-a-time evaluator.** Padding and other
matrix kernels change the last bits of the logits and so, rarely, a move.
Nothing uses this module unless it is asked to, and registered experiments and
ladder ratings must not.
"""

from __future__ import annotations

import multiprocessing
import os
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from multiprocessing.connection import Client, Connection, Listener, wait
from queue import Empty, SimpleQueue

from . import encoder as enc
from .evaluation import provide

GAMES = 32
"""Games side by side in one process."""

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


class _GameThread(threading.Thread):
    """Plays tasks, but only while :meth:`resume` waits for it.

    In effect a coroutine whose body is ordinary code: the engine has state
    for the whole process (the Lua runtime for one), so two games must never
    run at the same time, only take turns.
    """

    def __init__(self, play: Callable, players: dict) -> None:
        super().__init__(daemon=True)
        self._play = play
        self._players = {
            checkpoint: _TurnEvaluator(self, checkpoint, evaluator)
            for checkpoint, evaluator in players.items()
        }
        self._given: SimpleQueue = SimpleQueue()
        self._asked: SimpleQueue = SimpleQueue()
        self._stopped = False

    def resume(self, given):
        """Hand over ``given`` and run until the next request, returned."""
        if self.ident is None:
            self.start()
        self._given.put(given)
        return self._asked.get()

    def stop(self) -> None:
        if self.ident is not None:
            self._stopped = True
            self._given.put(None)
            self.join()

    def ask(self, request):
        """In this thread: hand over ``request`` and wait for the answer."""
        if not self._stopped:
            self._asked.put(request)
            answer = self._given.get()
        if self._stopped:
            raise BatchingStopped
        return answer

    def run(self) -> None:
        try:
            with provide(self._players):
                task = self._given.get()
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


class _TurnEvaluator:
    """The evaluator a network policy gets in a :class:`_GameThread`."""

    def __init__(self, thread: _GameThread, checkpoint, evaluator) -> None:
        self.thread = thread
        self.checkpoint = checkpoint
        self.evaluator = evaluator

    def evaluate(self, encoding: dict):
        if threading.current_thread() is not self.thread:  # used after its game
            return self.evaluator.evaluate(encoding)
        return self.thread.ask((self.checkpoint, encoding))


class LockStep:
    """Plays games in turns and answers their network requests together.

    ``evaluators`` maps a checkpoint to an evaluator with ``evaluate_many``.
    One game runs at a time, in a fixed order, so the batches do not depend
    on timing.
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
        threads = [_GameThread(play, self.evaluators) for _ in range(self.games)]
        current: dict[_GameThread, object] = {}
        answers: dict[_GameThread, object] = dict.fromkeys(threads)
        try:
            while answers:
                requests: dict[_GameThread, tuple] = {}
                for thread, answer in answers.items():
                    # A thread whose game ends starts the next one at once, so
                    # that its first request is part of this pass.
                    while thread not in requests:
                        if thread not in current:
                            answer = next(tasks, _NO_TASK)
                            if answer is _NO_TASK:
                                break
                            current[thread] = answer
                        asked = thread.resume(answer)
                        if isinstance(asked, _Ended):
                            if asked.error is not None:
                                raise asked.error
                            yield current.pop(thread), asked.result
                        else:
                            requests[thread] = asked
                answers = self._answer(requests)
        finally:
            for thread in threads:
                thread.stop()

    def _answer(self, requests: dict) -> dict:
        """One pass per checkpoint; thread -> its result, in thread order."""
        batches: dict = {}
        for checkpoint, encoding in requests.values():
            batches.setdefault(checkpoint, []).append(encoding)
        results = {
            checkpoint: iter(self.evaluators[checkpoint].evaluate_many(encodings))
            for checkpoint, encodings in batches.items()
        }
        return {
            thread: next(results[checkpoint])
            for thread, (checkpoint, _encoding) in requests.items()
        }


# ----------------------------------------------------------------------
# One process that owns the models
# ----------------------------------------------------------------------
_CARD_FIELDS = ("codes", *enc.ARRAY_KEYS)


class RemoteEvaluator:
    """Asks an :class:`InferenceServer`. Needs neither torch nor the model."""

    def __init__(self, address, checkpoint: str) -> None:
        self.address = address
        self.checkpoint = str(checkpoint)
        self._connection: Connection | None = None
        self._sent: set[str] = set()
        self._lock = threading.Lock()

    def evaluate_many(self, encodings) -> list:
        cards = {}
        for x in encodings:
            for code, card in x["cards"].items():
                if code not in self._sent:
                    cards[code] = enc.card_features(card)
        message = (
            self.checkpoint,
            cards,
            [{key: x[key] for key in _CARD_FIELDS} for x in encodings],
        )
        with self._lock:
            if self._connection is None:
                self._connection = Client(
                    self.address, authkey=multiprocessing.current_process().authkey
                )
            self._connection.send(message)
            answer = self._connection.recv()
        if isinstance(answer, Exception):
            raise answer
        self._sent.update(cards)
        return answer

    def evaluate(self, encoding: dict):
        return self.evaluate_many([encoding])[0]

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None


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


def _serve(control: Connection, checkpoints: list[str], options: dict) -> None:
    """The server process: answer whatever is waiting, all in one pass."""
    try:
        evaluators = _load(checkpoints, **options)
        listener = Listener(authkey=multiprocessing.current_process().authkey)
    except Exception as error:  # noqa: BLE001 - raised by the parent
        control.send(error)
        return
    control.send(listener.address)
    clients: list[Connection] = []
    arrived, notice = multiprocessing.Pipe(duplex=False)

    def accept() -> None:
        while True:
            try:
                clients.append(listener.accept())
                notice.send(None)
            except multiprocessing.AuthenticationError:
                continue
            except OSError:  # the listener was closed
                return

    threading.Thread(target=accept, daemon=True).start()
    while True:
        ready = wait([control, arrived, *clients])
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
        asked = []
        for client in ready:
            if client is arrived:
                continue
            try:
                asked.append((client, client.recv()))
            except (EOFError, OSError):
                clients.remove(client)
        for checkpoint, evaluator in evaluators.items():
            mine = [(c, m) for c, m in asked if m[0] == checkpoint]
            if not mine:
                continue
            try:
                positions = []
                for _client, (_name, cards, encodings) in mine:
                    for code, features in cards.items():
                        evaluator.table.add_features(code, features)
                    positions += encodings
                results = iter(evaluator.evaluate_many(positions))
                answers = [[next(results) for _ in m[2]] for _c, m in mine]
            except Exception as error:  # noqa: BLE001 - raised by the clients
                answers = [RuntimeError(f"inference failed: {error!r}")] * len(mine)
            for (client, _message), answer in zip(mine, answers):
                try:
                    client.send(answer)
                except OSError:
                    clients.remove(client)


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
