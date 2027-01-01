"""Reproducible speed / memory benchmark and exactness traces for experiments.

    export PYTHONHASHSEED=0 SDL_VIDEODRIVER=dummy PYTHONPATH=.
    python -m crystalvision.simulation.learning.bench time --out runs/bench.json
    python -m crystalvision.simulation.learning.bench loops
    python -m crystalvision.simulation.learning.bench many --counts 1 10 100
    python -m crystalvision.simulation.learning.bench many --counts 100 --processes 4
    python -m crystalvision.simulation.learning.bench pool --workers 12
    python -m crystalvision.simulation.learning.bench batched --workers 2
    python -m crystalvision.simulation.learning.bench trace --out new.jsonl
    python -m crystalvision.simulation.learning.bench compare base.jsonl new.jsonl

* ``time`` plays fixed games of each workload in one process and reports
  seconds per game and the process's peak RSS.
* ``loops`` times the loops around the engine that are not experiments: the CLI
  loop (``Game`` + ``RandomAgent``), the same game recorded, a verified replay
  and pygame frames.
* ``many`` keeps N games alive in one process and steps them in turn (the
  hosted-server shape, issue #23): throughput and memory per live game.
  ``--processes P`` spreads them over P server processes.
* ``pool`` plays a fixed ladder block with a process pool and reports wall time
  and the peak memory of the whole process tree. The total is the sum of PSS
  (proportional set size), so pages shared between workers count once.
* ``batched`` plays the games of the network players side by side with shared
  network passes (``batching.py``, opt-in: moves can differ from ``time``).
* ``exercise`` plays a few games of every kind and reports nothing: what
  ``engine.build --tune`` learns from.
* ``trace`` plays the same games and writes one line per game with every live
  decision (the legal actions, the chosen action, a digest of the full state
  and the search's root statistics) and the final state, log and search
  counters. ``compare`` checks two traces field by field, timings aside: two
  checkouts that agree play every game, and every search in it, identically.

The file uses absolute imports and only long-standing interfaces, so it can
measure another checkout: ``PYTHONPATH=<checkout> python -P <this file> ...``.
See ``docs/speed.md``.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import random
import resource
import statistics
import sys
import threading
import time
from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.engine.rules import Game
from crystalvision.simulation.envs import pettingzoo
from crystalvision.simulation.learning import extended as ext
from crystalvision.simulation.learning import ladder
from crystalvision.simulation.learning.policies import RandomPolicy

# A ladder block of its own: no recorded, dev or held-out game uses its seeds.
BENCH_BLOCK = 10

#: name -> (player a, player b, sub-decision-compatible note)
WORKLOADS: dict[str, tuple[str, str]] = {
    "random": ("random", "random"),
    "random_heur": ("random_heur", "random_heur"),
    "snapshot": ("snapshot_det", "snapshot_det"),
    "snapshot_heur": ("snapshot_heur", "snapshot_heur"),
    "network": ("network_heur", "snapshot_heur"),
    "ismcts10": ("ismcts10", "snapshot_det"),
    "ismcts50": ("ismcts50", "snapshot_det"),
    "ismcts50_heur": ("ismcts50_heur", "snapshot_heur"),
    "guided50": ("guided50_heur", "snapshot_heur"),
    "ismcts50_a1": ("ismcts50_v2_a1", "snapshot_heur"),
    "ismcts50_a2": ("ismcts50_v2_a2", "snapshot_heur"),
    "ismcts50_a3": ("ismcts50_v2_a3", "snapshot_heur"),
}
#: games per condition for ``time`` (a multiple of the 5 conditions overall)
TIME_GAMES = {
    "random": 60,
    "random_heur": 60,
    "snapshot": 40,
    "snapshot_heur": 40,
    "network": 8,
    "ismcts10": 2,
    "ismcts50": 2,
    "ismcts50_heur": 2,
    "guided50": 2,
    "ismcts50_a1": 2,
    "ismcts50_a2": 2,
    "ismcts50_a3": 2,
}
#: timings and provenance: everything else must match between checkouts
VOLATILE = {"seconds", "search_seconds", "commit", "pythonhashseed"}


def _sha(value) -> str:
    try:
        from _sha2 import sha256  # hashlib loads OpenSSL, which takes 4 MB
    except ImportError:  # before Python 3.12
        from hashlib import sha256
    return sha256(repr(value).encode()).hexdigest()[:16]


def tasks_for(workload: str, games: int, first: int = 0) -> list[tuple]:
    """``(workload, condition, index)`` of the first ``games`` per condition."""
    return [
        (workload, condition, index)
        for index in range(first, first + games)
        for condition in ladder.CONDITIONS
    ]


def play(task) -> dict:
    """Play one benchmark game through the ladder's own runner."""
    workload, condition, index = task
    a, b = (ladder.REGISTRY[name] for name in WORKLOADS[workload])
    return ladder.play_one(a, b, condition, BENCH_BLOCK, index)


# ----------------------------------------------------------------------
# Exactness traces
# ----------------------------------------------------------------------
class _TracePolicy:
    """Delegates to ``inner`` and records every live decision."""

    def __init__(self, inner, rows: list, holder: dict) -> None:
        self.inner = inner
        self.rows = rows
        self.holder = holder

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def choose_index(self, env, seat: int) -> int:
        game = self.holder["game"] = env.game
        from crystalvision.simulation.engine.replay import StateHasher

        hasher = self.holder.setdefault("hasher", StateHasher())
        actions = env.legal_actions
        state = hasher.digest(game)[:16]
        index = self.inner.choose_index(env, seat)
        root = getattr(self.inner, "last_root", None)
        self.rows.append(
            [
                seat,
                repr(actions[index]),
                len(actions),
                _sha([repr(a) for a in actions]),
                state,
                _sha(root) if root is not None else None,
            ]
        )
        return index


def trace(task) -> dict:
    """The benchmark game ``task`` with its full decision trace."""
    rows: list = []
    holder: dict = {}
    inner_policies = []
    make = ladder.make_policy

    def traced(player, seed):
        policy = make(player, seed)
        inner_policies.append(policy)
        return _TracePolicy(policy, rows, holder)

    ladder.make_policy = traced
    try:
        record = play(task)
    finally:
        ladder.make_policy = make
    game = holder["game"]
    policies = []
    for policy in inner_policies:
        rng = getattr(policy, "rng", None)
        policies.append(
            {
                "stats": {
                    k: v
                    for k, v in (getattr(policy, "stats", None) or {}).items()
                    if k not in VOLATILE
                },
                "card_log": getattr(policy, "card_log", None),
                "rng": _sha(rng.getstate()) if rng is not None else None,
            }
        )
    return {
        "task": list(task),
        "record": record,
        "decisions": rows,
        "final_state": holder["hasher"].digest(game),
        "log": _sha(game.state.log),
        "log_lines": len(game.state.log),
        "policies": policies,
    }


def _strip(value):
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k not in VOLATILE}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def compare(base_path, new_path) -> dict:
    """Field-by-field comparison of two trace files (timings aside)."""

    def load(path):
        rows = {}
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            rows[tuple(row["task"])] = row
        return rows

    base, new = load(base_path), load(new_path)
    out = {
        "games": 0,
        "identical": 0,
        "decisions": 0,
        "searches": 0,
        "missing": sorted(map(list, set(base) ^ set(new))),
        "mismatches": [],
    }
    for task in base:
        if task not in new:
            continue
        a, b = _strip(base[task]), _strip(new[task])
        out["games"] += 1
        out["decisions"] += len(a["decisions"])
        out["searches"] += sum(1 for d in a["decisions"] if d[5] is not None)
        if a == b:
            out["identical"] += 1
            continue
        where = [key for key in a if a[key] != b.get(key)]
        first = next(
            (
                i
                for i, (x, y) in enumerate(zip(a["decisions"], b["decisions"]))
                if x != y
            ),
            None,
        )
        out["mismatches"].append(
            {
                "task": list(task),
                "fields": where,
                "first_decision": first,
                "base": None if first is None else a["decisions"][first],
                "new": None if first is None else b["decisions"][first],
            }
        )
    out["ok"] = (
        out["games"] > 0 and out["identical"] == out["games"] and not out["missing"]
    )
    return out


# ----------------------------------------------------------------------
# Timing and memory
# ----------------------------------------------------------------------
def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def warm_up() -> None:
    """Load the card database, the scripts and lazy imports, untimed."""
    ext._setup()
    ladder.play_one(
        ladder.REGISTRY["random"],
        ladder.REGISTRY["snapshot_heur"],
        ladder.CONDITIONS[0],
        BENCH_BLOCK,
        ladder.PAIRING_GAMES,
    )


def _timed(task) -> dict:
    """One game and the peak RSS of the process that played it."""
    return {**play(task), "peak_rss_mb": peak_rss_mb()}


def time_workload(workload: str, games: int, first: int = 0, workers: int = 1) -> dict:
    """Seconds per game over the workload's fixed games.

    With ``workers`` > 1 the games run in that many processes at once; the
    reported seconds are still each game's own.
    """
    tasks = tasks_for(workload, games, first)
    warm_up()
    start = time.perf_counter()
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers, initializer=warm_up) as pool:
            rows = list(pool.map(_timed, tasks))
    else:
        rows = [_timed(task) for task in tasks]
    wall = time.perf_counter() - start
    seconds = sum(row["seconds"] for row in rows)
    searches = [r[f"{s}_search"] for r in rows for s in "ab" if f"{s}_search" in r]
    out = {
        "workload": workload,
        "games": len(rows),
        "workers": workers,
        "wall_seconds": wall,
        "seconds_per_game": seconds / len(rows),
        "game_seconds": [r["seconds"] for r in rows],
        "steps": sum(r.get("steps", 0) for r in rows),
        "sim_steps": sum(s["sim_steps"] for s in searches),
        "iterations": sum(s["iterations"] for s in searches),
        "searches": sum(s["searches"] for s in searches),
        "aborted": sum(r["aborted"] for r in rows),
        "peak_rss_mb": max(r["peak_rss_mb"] for r in rows),
    }
    return out


# ----------------------------------------------------------------------
# Loops around the engine: CLI, recording, replay, rendering, many games
# ----------------------------------------------------------------------
def _cli_game(seed: int, record: bool = False, frame=None):
    """The headless ``simulate.py`` loop: two ``RandomAgent`` seats."""
    decks, pair, _label = ext.game_decks("starter_mix", seed, seed)
    agents = [RandomAgent(seed), RandomAgent(seed + 1)]
    game = Game([decks[pair[0]], decks[pair[1]]], names=pair, seed=seed)
    recorder = None
    if record:
        from crystalvision.simulation.engine.replay import GameRecorder

        recorder = GameRecorder.attach(game)
    try:
        from crystalvision.simulation.engine.loop import play as play_loop
    except ImportError:  # an older checkout
        play_loop = _play_loop
    after = None if frame is None else (lambda _action: frame(game))
    return game, play_loop(game, agents, 5000, after), recorder


def _play_loop(game, agents, limit: int, after) -> int:
    """``engine/loop.py`` before there was such a file."""
    steps = 0
    while not game.over and steps < limit:
        seat = game.decision_player
        game.apply(agents[seat].choose(game, game.legal_actions()), player_index=seat)
        steps += 1
        if after is not None:
            after(None)
    return steps


def loops_workload(games: int = 40, frames_games: int = 1) -> dict:
    """Seconds per game (or per frame) of the non-experiment loops."""
    warm_up()
    seeds = [
        ladder.LADDER_SPACE + BENCH_BLOCK * 1_000_000 + 900_000 + i
        for i in range(games)
    ]
    out: dict = {"games": games}

    def clock(fn):
        start = time.perf_counter()
        value = fn()
        return time.perf_counter() - start, value

    seconds, played = clock(lambda: [_cli_game(seed) for seed in seeds])
    out["cli_seconds_per_game"] = seconds / games
    out["cli_steps"] = sum(steps for _game, steps, _recorder in played)
    out["cli_logs"] = _sha([_sha(game.state.log) for game, _s, _r in played])
    seconds, played = clock(lambda: [_cli_game(seed, record=True) for seed in seeds])
    out["recorded_seconds_per_game"] = seconds / games
    records = [recorder.record() for _game, _steps, recorder in played]
    out["records_digest"] = _sha([record.dumps() for record in records])
    from crystalvision.simulation.engine.replay import Replay

    seconds, _ = clock(lambda: [Replay(record).run() for record in records])
    out["replay_seconds_per_game"] = seconds / games
    try:
        from crystalvision.simulation.engine.render import PygameRenderer
    except ImportError:
        return out
    frames = [0, 0.0]
    renderer: list = []

    def frame(game):
        if not renderer or renderer[0].game is not game:
            renderer[:] = [PygameRenderer(game, render_mode="rgb_array", viewer=0)]
        start = time.perf_counter()
        renderer[0].render()
        frames[0] += 1
        frames[1] += time.perf_counter() - start

    for seed in seeds[:frames_games]:
        _cli_game(seed, frame=frame)
    out["frames"] = frames[0]
    out["frame_ms"] = 1000 * frames[1] / max(1, frames[0])
    return out


def _uss_mb() -> float:
    return _smaps(os.getpid()).get("uss", 0.0)


def many_workload(
    count: int,
    steps_per_game: int = 60,
    first: int = 0,
    traced: bool = False,
    hosted: bool = False,
) -> dict:
    """``count`` live games in this process, stepped in turn (random moves).

    ``hosted``: a ``GameRegistry`` keeps them, else a list of environments does; the
    games are the same. ``traced`` measures the Python memory of the live games with
    tracemalloc instead of the speed, which tracing would distort.
    """
    warm_up()
    base = ladder.LADDER_SPACE + BENCH_BLOCK * 1_000_000 + 950_000 + first
    envs, policies = [], []
    # GameEnv is new: this also measures older versions of the package.
    make_env = getattr(pettingzoo, "GameEnv", None) or pettingzoo.FFTCGAECEnv
    if hosted:
        from crystalvision.simulation.server import GameRegistry

        registry, hosts = GameRegistry(), []

    def create() -> None:
        for i in range(count):
            decks, pair, _label = ext.game_decks("starter_mix", base + i, i)
            decks = [decks[pair[0]], decks[pair[1]]]
            players = [RandomPolicy(2 * i), RandomPolicy(2 * i + 1)]
            if hosted:
                hosts.append(registry.create(decks, base + i, players).id)
                continue
            env = make_env(
                decks,
                seed=base + i,
                action_mode="base",
                selectors=pettingzoo.SeededSelectors(base + i),
            )
            env.reset(seed=base + i)
            envs.append(env)
            policies.append(players)

    def play() -> int:
        steps = 0
        for _ in range(steps_per_game):
            if hosted:
                for game_id in hosts:
                    before = registry.status(game_id).revision
                    steps += registry.play(game_id, 1).revision - before
                continue
            for env, pair_ in zip(envs, policies):
                if env.game.over:
                    continue
                seat = env.possible_agents.index(env.agent_selection)
                env.step(pair_[seat].choose_index(env, seat))
                steps += 1
        return steps

    def clear() -> None:
        if hosted:
            registry.expire(0)
            hosts.clear()
        envs.clear()
        policies.clear()

    def logs() -> list[str]:
        if hosted:
            return [_sha(registry.log(game_id)) for game_id in hosts]
        return [_sha(env.game.state.log) for env in envs]

    if traced:
        import tracemalloc

        # A few games first, so caches shared by all games are not counted.
        create()
        play()
        clear()
        gc.collect()
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        create()
        gc.collect()
        created = tracemalloc.get_traced_memory()[0] - before
        play()
        gc.collect()
        played = tracemalloc.get_traced_memory()[0] - before
        tracemalloc.stop()
        return {
            "new_game_kb": created / 1024 / count,
            "live_game_kb": played / 1024 / count,
        }
    gc.collect()
    before = _uss_mb()
    start = time.perf_counter()
    create()
    created = time.perf_counter() - start
    start = time.perf_counter()
    steps = play()
    seconds = time.perf_counter() - start
    after = _uss_mb()
    return {
        "live_games": count,
        "create_ms_per_game": 1000 * created / count,
        "steps": steps,
        "seconds": seconds,
        "steps_per_second": steps / seconds,
        "process_uss_mb": after,
        "mb_per_game": (after - before) / count,
        "logs": _sha(logs()),
    }


def _server_pool(workers: int):
    """The package's own game pool; a plain one in checkouts without it."""
    try:
        from crystalvision.simulation.learning.pool import game_pool
    except ImportError:
        from concurrent.futures import ProcessPoolExecutor

        return ProcessPoolExecutor(workers, initializer=warm_up)
    return game_pool(workers)


def many_processes(
    count: int, processes: int, steps_per_game: int = 60, hosted: bool = False
) -> dict:
    """``count`` live games spread over ``processes`` server processes."""
    share = count // processes
    if share < 1:
        raise ValueError("need at least one game per process")
    sampler = MemorySampler(interval=0.1)
    with _server_pool(processes) as pool:
        sampler.start()
        jobs = [
            pool.submit(many_workload, share, steps_per_game, share * i, False, hosted)
            for i in range(processes)
        ]
        rows = [job.result() for job in jobs]
        memory = sampler.stop()
    return {
        "live_games": share * processes,
        "processes": processes,
        "steps": sum(row["steps"] for row in rows),
        "steps_per_second": sum(row["steps_per_second"] for row in rows),
        "logs": _sha([row["logs"] for row in rows]),
        **memory,
    }


def served_workload(count: int, processes: int, rounds: int = 60) -> dict:
    """``count`` games of a ``GameServer``, each against a random policy, whose other
    players are here: one thread that asks for the actions of a game and then chooses
    one, for all games at once."""
    from crystalvision.simulation.server import GameServer

    warm_up()
    base = ladder.LADDER_SPACE + BENCH_BLOCK * 1_000_000 + 950_000
    rng, asked = random.Random(0), 0
    sampler = MemorySampler(interval=0.1)

    def ask(requests: list[tuple]) -> list:
        """The answers to all of them."""
        nonlocal asked
        asked += len(requests)
        return [future.result() for future in server.submit_all(requests)]

    with GameServer(processes) as server:
        games = []
        for i in range(count):
            decks, pair, _label = ext.game_decks("starter_mix", base + i, i)
            both = [decks[pair[0]], decks[pair[1]]]
            games.append(server.create(both, base + i, (None, "random")))
        sampler.start()
        start = time.perf_counter()
        for _ in range(rounds):
            mine = [game for game in games if game.seat == 0]
            offers = ask([(game.id, "actions", 0) for game in mine])
            ask(
                [
                    (game.id, "act", 0, rng.randrange(len(offer)), game.revision)
                    for game, offer in zip(mine, offers)
                ]
            )
            games = ask([(game.id, "play") for game in games])
        seconds = time.perf_counter() - start
        memory = sampler.stop()
        logs = [server.log(game.id) for game in games]
        waits = []  # of a player who is alone: one request at a time
        for game in games[:200]:
            begun = time.perf_counter()
            server.status(game.id)
            waits.append(time.perf_counter() - begun)
    return {
        "live_games": count,
        "processes": processes,
        "requests": asked,
        "requests_per_second": asked / seconds,
        "steps_per_second": sum(game.revision for game in games) / seconds,
        "one_request_ms": 1000 * statistics.median(waits),
        "logs": _sha(logs),
        **memory,
    }


def _tree(pid: int) -> list[int]:
    """``pid`` and its live descendants."""
    pids, stack = [], [pid]
    while stack:
        current = stack.pop()
        pids.append(current)
        try:
            for task in os.listdir(f"/proc/{current}/task"):
                with open(f"/proc/{current}/task/{task}/children") as handle:
                    stack.extend(int(child) for child in handle.read().split())
        except OSError:
            continue
    return pids


def _smaps(pid: int) -> dict[str, float]:
    """RSS / PSS / private MB of one process (``smaps_rollup``)."""
    fields = {}
    try:
        with open(f"/proc/{pid}/smaps_rollup") as handle:
            for line in handle:
                parts = line.split()
                if len(parts) == 3 and parts[2] == "kB":
                    fields[parts[0][:-1]] = int(parts[1]) / 1024.0
    except OSError:
        return {}
    return {
        "rss": fields.get("Rss", 0.0),
        "pss": fields.get("Pss", 0.0),
        "uss": fields.get("Private_Clean", 0.0) + fields.get("Private_Dirty", 0.0),
    }


class MemorySampler(threading.Thread):
    """Samples the memory of this process and its children while it runs."""

    def __init__(self, interval: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.peak_total_pss = 0.0
        self.peak_total_rss = 0.0
        self.peak_worker_rss = 0.0
        self.peak_worker_uss = 0.0
        self.peak_worker_pss = 0.0
        self.samples = 0
        self._done = threading.Event()

    def sample(self) -> None:
        me = os.getpid()
        rows = {pid: _smaps(pid) for pid in _tree(me)}
        rows = {pid: row for pid, row in rows.items() if row}
        self.peak_total_pss = max(
            self.peak_total_pss, sum(r["pss"] for r in rows.values())
        )
        self.peak_total_rss = max(
            self.peak_total_rss, sum(r["rss"] for r in rows.values())
        )
        for pid, row in rows.items():
            if pid != me:
                self.peak_worker_rss = max(self.peak_worker_rss, row["rss"])
                self.peak_worker_uss = max(self.peak_worker_uss, row["uss"])
                self.peak_worker_pss = max(self.peak_worker_pss, row["pss"])
        self.samples += 1

    def run(self) -> None:
        while not self._done.wait(self.interval):
            self.sample()

    def stop(self) -> dict:
        self.sample()
        self._done.set()
        self.join()
        return {
            "peak_total_pss_mb": self.peak_total_pss,
            "peak_total_rss_mb": self.peak_total_rss,
            "peak_worker_rss_mb": self.peak_worker_rss,
            "peak_worker_uss_mb": self.peak_worker_uss,
            "peak_worker_pss_mb": self.peak_worker_pss,
            "samples": self.samples,
        }


def pool_workload(
    out_dir, players, workers: int, games: int, search_games: int
) -> dict:
    """A small ladder run (fresh cache) through the ladder's own pool."""
    cache = ladder.Cache(Path(out_dir))
    cells = ladder.plan(
        [ladder.REGISTRY[name] for name in players],
        cache,
        block=BENCH_BLOCK,
        games=games,
        search_games=search_games,
    )
    sampler = MemorySampler()
    sampler.start()
    start = time.perf_counter()
    played = ladder.run(cells, cache, workers=workers, progress=None)
    seconds = time.perf_counter() - start
    memory = sampler.stop()
    rows = []
    for cell in cells:
        rows += [
            [cell.a.id, cell.b.id, cell.condition, r["index"], _sha(_strip(r))]
            for r in cache.load(cell.a, cell.b, cell.condition, BENCH_BLOCK).values()
        ]
    return {
        "players": list(players),
        "workers": workers,
        "games": played,
        "seconds": seconds,
        "games_digest": _sha(sorted(rows)),
        **memory,
    }


def batched_workload(
    workload: str,
    games: int,
    first: int = 0,
    workers: int = 0,
    side_by_side: int = 32,
    device: str | None = None,
) -> dict:
    """The workload's games through ``batching.play_batched``."""
    from crystalvision.simulation.learning import batching

    players = [ladder.REGISTRY[name] for name in WORKLOADS[workload]]
    checkpoints = {
        ladder.WEIGHTS / player.weights
        for player in players
        if player.kind in ("network", "guided")
    }
    if not checkpoints:
        raise ValueError(f"no network player in {workload!r}")
    tasks = tasks_for(workload, games, first)
    warm_up()
    counters: dict = {}
    sampler = MemorySampler(interval=0.25)
    sampler.start()
    start = time.perf_counter()
    rows = dict(
        batching.play_batched(
            play,
            tasks,
            sorted(checkpoints),
            workers=workers,
            games=side_by_side,
            device=device,
            counters=counters,
        )
    )
    wall = time.perf_counter() - start
    memory = sampler.stop()
    return {
        "workload": workload,
        "games": len(rows),
        "workers": workers,
        "side_by_side": side_by_side,
        "wall_seconds": wall,
        "wall_seconds_per_game": wall / len(rows),
        "aborted": sum(row["aborted"] for row in rows.values()),
        "steps": sum(row.get("steps", 0) for row in rows.values()),
        "games_digest": _sha([_sha(_strip(rows[i])) for i in sorted(rows)]),
        "network": {Path(name).name: found for name, found in counters.items()},
        **memory,
    }


def exercise(first: int = 1000) -> None:
    """A few games of every kind, none of them a benchmark game.

    ``engine.build --tune`` plays them to see what the engine spends its time
    on.
    """
    from crystalvision.simulation.learning import inference

    loops_workload(4, 0)
    games = {"random": 4, "random_heur": 4, "snapshot": 4, "snapshot_heur": 2}
    if inference.available() or importlib.util.find_spec("torch") is not None:
        games["network"] = 1
    for name, count in games.items():
        for task in tasks_for(name, count, first):
            play(task)
    for name in ("ismcts10", "guided50") if "network" in games else ("ismcts10",):
        play(tasks_for(name, 1, first)[0])


def _provenance() -> dict:
    return {
        **ext._git_commit(),
        "package": str(Path(ladder.__file__).resolve().parents[3]),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "python": sys.version.split()[0],
        "load": os.getloadavg(),
    }


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(prog="bench", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("time", "trace"):
        p = sub.add_parser(name)
        p.add_argument("--workloads", nargs="+", default=None, choices=WORKLOADS)
        p.add_argument("--games", type=int, default=None, help="games per condition")
        p.add_argument("--first", type=int, default=0, help="first game index")
        p.add_argument("--out", type=Path, default=None)
        p.add_argument("--workers", type=int, default=1)
    p = sub.add_parser("loops")
    p.add_argument("--games", type=int, default=40)
    p.add_argument("--out", type=Path, default=None)
    p = sub.add_parser("many")
    p.add_argument("--counts", type=int, nargs="+", default=[1, 10, 100])
    p.add_argument("--steps", type=int, default=60, help="steps per game")
    p.add_argument("--processes", type=int, default=1, help="server processes")
    p.add_argument("--hosted", action="store_true", help="kept by a GameRegistry")
    p.add_argument("--out", type=Path, default=None)
    p = sub.add_parser("served")
    p.add_argument("--counts", type=int, nargs="+", default=[1, 10, 100, 1000])
    p.add_argument("--steps", type=int, default=30, help="rounds of requests")
    p.add_argument("--processes", type=int, default=1, help="server processes")
    p.add_argument("--out", type=Path, default=None)
    p = sub.add_parser("pool")
    p.add_argument("--players", nargs="+", default=["random", "snapshot_det"])
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--games", type=int, default=40)
    p.add_argument("--search-games", type=int, default=4)
    p.add_argument("--cache", type=Path, required=True, help="empty directory")
    p.add_argument("--out", type=Path, default=None)
    p = sub.add_parser("batched")
    p.add_argument("--workloads", nargs="+", default=["network", "guided50"])
    p.add_argument("--games", type=int, default=8, help="games per condition")
    p.add_argument("--first", type=int, default=0, help="first game index")
    p.add_argument("--workers", type=int, default=0, help="game processes")
    p.add_argument("--side-by-side", type=int, default=32, help="games per process")
    p.add_argument("--device", default=None, help="cuda or cpu")
    p.add_argument("--out", type=Path, default=None)
    sub.add_parser("exercise")
    p = sub.add_parser("compare")
    p.add_argument("base", type=Path)
    p.add_argument("new", type=Path)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "compare":
        report = compare(args.base, args.new)
        print(json.dumps(report, indent=1))
        return 0 if report["ok"] else 1
    if args.command == "exercise":
        exercise()
        return 0
    if args.command == "pool":
        result = pool_workload(
            args.cache, args.players, args.workers, args.games, args.search_games
        )
        body = json.dumps({"pool": result, "provenance": _provenance()}, indent=1)
        print(body)
        if args.out:
            args.out.write_text(body + "\n")
        return 0
    if args.command in ("loops", "many", "served", "batched"):
        if args.command == "loops":
            result = loops_workload(args.games)
        elif args.command == "served":
            result = [
                served_workload(count, args.processes, args.steps)
                for count in args.counts
            ]
        elif args.command == "batched":
            result = [
                batched_workload(
                    name,
                    args.games,
                    args.first,
                    args.workers,
                    args.side_by_side,
                    args.device,
                )
                for name in args.workloads
            ]
        else:
            result = []
            for count in args.counts:
                if args.processes > 1:
                    result.append(
                        many_processes(count, args.processes, args.steps, args.hosted)
                    )
                    continue
                # A fresh process per count, so the memory of one does not
                # count for the next.
                row = {}
                from concurrent.futures import ProcessPoolExecutor

                for traced in (False, True):
                    with ProcessPoolExecutor(1) as pool:
                        job = pool.submit(
                            many_workload, count, args.steps, 0, traced, args.hosted
                        )
                        row.update(job.result())
                result.append(row)
        body = json.dumps({args.command: result, "provenance": _provenance()}, indent=1)
        print(body)
        if args.out:
            args.out.write_text(body + "\n")
        return 0
    # An older checkout does not have every player.
    names = args.workloads or [
        name for name, pair in WORKLOADS.items() if set(pair) <= set(ladder.REGISTRY)
    ]
    if args.command == "time":
        results = []
        for name in names:
            games = args.games if args.games is not None else TIME_GAMES[name]
            result = time_workload(name, games, args.first, args.workers)
            results.append(result)
            print(
                f"{name}: {result['games']} games, "
                f"{result['seconds_per_game']:.4f} s/game, "
                f"peak RSS {result['peak_rss_mb']:.0f} MB",
                flush=True,
            )
        if args.out:
            body = {"time": results, "provenance": _provenance()}
            args.out.write_text(json.dumps(body, indent=1) + "\n")
        return 0
    tasks = [
        task
        for name in names
        for task in tasks_for(
            name, args.games if args.games is not None else TIME_GAMES[name], args.first
        )
    ]
    with args.out.open("w") as handle:
        if args.workers <= 1:
            for task in tasks:
                handle.write(json.dumps(trace(task)) + "\n")
        else:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(args.workers) as pool:
                for row in pool.map(trace, tasks):
                    handle.write(json.dumps(row) + "\n")
                    handle.flush()
    print(f"{len(tasks)} games traced to {args.out}")
    return 0


# ``replace`` is re-exported for ad-hoc variants (``replace(player, ...)``).
__all__ = ["WORKLOADS", "compare", "play", "replace", "time_workload", "trace"]


if __name__ == "__main__":
    raise SystemExit(main())
