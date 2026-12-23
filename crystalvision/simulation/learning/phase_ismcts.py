"""Separate new learner: SO-ISMCTS planning vs the verified linear-Q learners.

    PYTHONPATH=. SDL_VIDEODRIVER=dummy PYTHONHASHSEED=0 \
        python -m crystalvision.simulation.learning.phase_ismcts \
        --out /tmp/opencode/ismcts-runs/protocol500

The protocol is pre-registered in ``docs/phase-ismcts-protocol.md``
(committed with this code before any protocol run). It evaluates
:class:`ismcts.ISMCTSPolicy` (50 iterations per decision, exploration 0.7,
random rollouts, ``reveal=forget``, open-decklist determinization) on the
verified held-out games (``FINAL_SPACE``, opponent seeds 0-4) against the
committed frozen snapshot (primary yardstick) and against ``RandomPolicy``
(secondary), for fresh seeds 22-24 and the five verified conditions. Every
comparison is paired by (condition, seed) on identical games.

Stages (``--stages``, default all, in this order; each one resumes):

``baselines``
    The verified linear-Q learner cells, freshly paired on the same seeds:
    :func:`phase_td.main` unchanged (BD settings, ``checkpoint_select``,
    arms ``cards``/``base21``, algorithms ``mc``/``td_lambda`` x training
    opponents ``random``/``snapshot``/``mixed``), written to
    ``<out>/baselines``.
``frozen``
    Frozen controls on the same held-out games: the committed BD init
    (``phase0_linear_q_select.json`` ``weights_avg``, ``base21``), the
    committed snapshot itself (mirror calibration) and ``RandomPolicy``.
``ismcts``
    One task per held-out game; each finished game is appended to
    ``<out>/ismcts/<condition>-seed<seed>.games.jsonl`` and a restart skips
    recorded games. Every search checks that the live game is unchanged.
``replay``
    Re-plays the first recorded vs-snapshot ISMCTS game of every job and
    every baseline job's checkpoint selection, and writes
    ``replay-pythonhashseed<value>.json``. The protocol runs it under two
    ``PYTHONHASHSEED`` values.
``analyze``
    Re-scores the trained baselines' selected policies on the vs-random
    subset ISMCTS plays, writes one summary JSON per ISMCTS job and
    ``analysis.json`` with the pre-registered primary and secondary
    comparisons, safety counts, replay evidence and throughput.
"""

from __future__ import annotations

import json
import math
import os
import platform
import resource
import sys
import time
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import extended as ext
from . import ismcts
from . import phase1 as p1
from . import phase2g as g
from . import phase_td as td
from .harness import sub_decisions_record, wilson
from .policies import RandomPolicy

TRACK = "separate_ismcts"
ALGORITHM = "so_ismcts"
CONDITIONS = g.CONDITIONS
MIRRORS = tuple(c for c in CONDITIONS if c.startswith("same_"))
SEEDS = (22, 23, 24)
FINAL_SPACE = g.FINAL_SPACE
DEFAULT_INIT = g.DEFAULT_INIT
DEFAULT_SNAPSHOT = g.DEFAULT_SNAPSHOT
OPPONENTS = ("snapshot", "random")
MATCHUP = "fixed_committed_snapshot"
STAGES = ("baselines", "frozen", "ismcts", "replay", "analyze")
INFORMATION_MODEL = (
    "reveal=forget, open decklist: the searcher sees its own Hand and every "
    "public zone; the opponent's Hand and Main Deck are redealt from their "
    "combined multiset (the opponent's decklist minus its public cards) and "
    "its own Main Deck is reshuffled, so no hidden card's location is used"
)

# Fixed by docs/phase-ismcts-protocol.md before any protocol run.
PROTOCOL = {
    "iterations": ismcts.ITERATIONS,
    "exploration": ismcts.EXPLORATION,
    "rollout": "random",
    "max_sim_steps": ismcts.MAX_SIM_STEPS,
    "reveal": "forget",
    "verify": True,
    "seeds": list(SEEDS),
    "opponent_seeds": 5,
    "snapshot_games_per_order": 50,
    "random_games_per_order": 5,
    "baseline_games": 500,
    "baseline_check_games": 50,
}
ARMS = g.ARMS
PRIMARY_BASELINE = ("td_lambda", "random", "cards")
BASELINE_CELLS = tuple(
    (algorithm, train_opponent, arm)
    for arm in ARMS
    for algorithm in td.ALGORITHMS
    for train_opponent in ("random", "snapshot", "mixed")
)
FROZEN_POLICIES = ("init", "snapshot_mirror", "random_policy")


def search_seed(seed: int, game_seed: int, opp: int) -> int:
    """The ISMCTS search RNG seed of one held-out game (fresh per game)."""
    return seed * 1_000_000_007 + game_seed * 31 + opp


def game_schedule(condition, seed, opponent, opponent_seeds, games_per_order):
    """Every held-out game of one (condition, seed, opponent) cell, in the
    order ``phase2g.greedy_eval_g`` plays them (identical games)."""
    tasks = []
    for opp in range(opponent_seeds):
        for order in ("first", "second"):
            for game in range(games_per_order):
                tasks.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "opponent": opponent,
                        "opp": opp,
                        "order": order,
                        "g": game,
                        "game_seed": FINAL_SPACE + opp * 1_000_003 + game,
                    }
                )
    return tasks


def task_key(task) -> tuple:
    return (task["opponent"], task["opp"], task["order"], task["g"])


def check_settings(settings) -> None:
    """Reject settings the protocol did not register."""
    if settings.get("reveal") != "forget":
        raise ValueError("the ISMCTS track is registered for reveal=forget only")
    if settings.get("rollout", "random") != "random":
        raise ValueError("the ISMCTS track is registered for random rollouts only")
    for name in ("checkpoint_ema", "alpha_decay"):
        if settings.get(name) is not None:
            raise ValueError(f"{name} is not part of the ISMCTS track")


_WORKER: dict = {}


def _init_worker(snapshot_w, settings) -> None:
    _WORKER["snapshot_w"] = np.asarray(snapshot_w, dtype=np.float64)
    _WORKER["settings"] = dict(settings)


class _InlineExecutor:
    """``--workers 0``: run each task in this process when submitted."""

    def submit(self, fn, *args, **kwargs) -> Future:
        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as error:  # noqa: BLE001 - surfaced by result()
            future.set_exception(error)
        return future


@contextmanager
def _executor(workers: int, initializer=None, initargs=()):
    if workers <= 0:
        if initializer is not None:
            initializer(*initargs)
        yield _InlineExecutor()
        return
    with ProcessPoolExecutor(
        workers, initializer=initializer, initargs=initargs
    ) as pool:
        yield pool


def play_ismcts_game(task, snapshot_w=None, settings=None) -> dict:
    """Play one held-out game: the ISMCTS seat vs the task's opponent."""
    snapshot_w = _WORKER.get("snapshot_w") if snapshot_w is None else snapshot_w
    settings = _WORKER.get("settings") if settings is None else settings
    check_settings(settings)
    ext._setup()
    crashes_before = len(ext.CRASHES)
    overflows_before = len(ext.OVERFLOWS)
    game_seed = task["game_seed"]
    opp = task["opp"]
    seat = 0 if task["order"] == "first" else 1
    policy = ismcts.ISMCTSPolicy(
        iterations=settings["iterations"],
        exploration=settings["exploration"],
        seed=search_seed(task["seed"], game_seed, opp),
        reveal_mode="forget",
        max_sim_steps=settings["max_sim_steps"],
        verify=settings["verify"],
        early_stop=settings.get("early_stop", False),
    )
    policies = [None, None]
    policies[seat] = policy
    policies[1 - seat] = g.make_opponent(
        task["opponent"], game_seed * 31 + opp, snapshot_w
    )
    decks, pair, label = ext.game_decks(task["condition"], game_seed, task["g"])
    start = time.perf_counter()
    result = ext.play_game(
        decks, pair, policies, seed=game_seed, reveal_mode="forget", label=label
    )
    seconds = time.perf_counter() - start
    crashes = ext.CRASHES[crashes_before:]
    overflows = ext.OVERFLOWS[overflows_before:]
    record = dict(task)
    record.update(
        {
            "seat": seat,
            "label": label,
            "match": g.match_label(task["condition"], label, seat),
            "aborted": result is None,
            "crash": crashes[0]["error"] if crashes else None,
            "overflow": overflows[0] if overflows else None,
            "won": bool(result is not None and result.winner == seat),
            "draw": bool(result is not None and result.draw),
            "truncated": bool(result is not None and result.truncated),
            "steps": None if result is None else result.steps,
            "turns": None if result is None else result.turns,
            "seconds": seconds,
            "search": dict(policy.stats),
            "card_log": {k: dict(v) for k, v in policy.card_log.items()},
            "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            "pid": os.getpid(),
        }
    )
    return record


def _stat(wins, games):
    rate, lo, hi = wilson(wins, games)
    return {"games": games, "wins": wins, "win_rate": rate, "ci95": [lo, hi]}


def summarize_games(records, condition) -> dict:
    """``greedy_eval_g``-shaped summary of one cell's game records, plus the
    search statistics. Aborted games are left out of the rates (as
    ``greedy_eval_g`` does) and counted in ``aborted``."""
    done = [r for r in records if not r["aborted"]]
    wins = sum(r["won"] for r in done)
    out = _stat(wins, len(done))
    out["opponent"] = records[0]["opponent"] if records else None
    out["condition"] = condition
    out["pass_gate"] = out["ci95"][0] > 0.5
    out["aborted"] = len(records) - len(done)
    out["crashes"] = sum(1 for r in records if r["crash"])
    out["overflows"] = sum(1 for r in records if r["overflow"])
    out["draws"] = sum(r["draw"] for r in done)
    out["truncated"] = sum(r["truncated"] for r in done)
    out["draw_rate"] = out["draws"] / max(1, len(done))
    steps = [r["steps"] for r in done]
    turns = [r["turns"] for r in done]
    out["mean_steps"] = float(np.mean(steps)) if steps else 0.0
    out["max_steps"] = max(steps, default=0)
    out["mean_turns"] = float(np.mean(turns)) if turns else 0.0
    out["max_turns"] = max(turns, default=0)
    out["avg_game_length_steps"] = out["mean_steps"]
    out["avg_game_length_turns"] = out["mean_turns"]
    seats, by_opp, by_match = {}, {}, {}
    for r in done:
        for table, key in (
            (seats, r["order"]),
            (by_opp, str(r["opp"])),
            (by_match, r["match"]),
        ):
            cell = table.setdefault(key, [0, 0])
            cell[0] += r["won"]
            cell[1] += 1
    out["seat_split"] = {k: _stat(*v) for k, v in sorted(seats.items())}
    out["by_opponent_seed"] = {k: _stat(*v) for k, v in sorted(by_opp.items())}
    out["by_match"] = {k: _stat(*v) for k, v in sorted(by_match.items())}
    search = Counter()
    for r in records:
        search.update(r["search"])
    out["search"] = dict(search)
    out["search"]["seconds_per_search"] = search["search_seconds"] / max(
        1, search["searches"]
    )
    out["search"]["iterations_per_second"] = search["iterations"] / max(
        1e-9, search["search_seconds"]
    )
    out["search"]["sim_steps_per_iteration"] = search["sim_steps"] / max(
        1, search["iterations"]
    )
    out["seconds"] = sum(r["seconds"] for r in records)
    out["seconds_per_game"] = out["seconds"] / max(1, len(records))
    out["maxrss_mb"] = max((r["maxrss_mb"] for r in records), default=0)
    cards = {"PlayCard": Counter(), "DiscardOne": Counter()}
    for r in records:
        for kind, counts in r["card_log"].items():
            cards[kind].update(counts)
    out["card_log"] = {k: dict(sorted(v.items())) for k, v in cards.items()}
    return out


# ----------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------
def baseline_argv(args) -> list[str]:
    """``phase_td`` arguments for the paired baseline cells (its defaults
    are the registered BD learner settings)."""
    return [
        "--out",
        str(args.out / "baselines"),
        "--seeds",
        *map(str, args.seeds),
        "--conditions",
        *args.conditions,
        "--arms",
        *ARMS,
        "--algorithms",
        *td.ALGORITHMS,
        "--train-opponents",
        "random",
        "snapshot",
        "mixed",
        "--workers",
        str(args.workers),
        "--games",
        str(args.baseline_games),
        "--block",
        "50",
        "--check-games",
        str(args.baseline_check_games),
        "--eval-games",
        str(args.snapshot_games_per_order * 2 * args.opponent_seeds),
        "--opponent-seeds",
        str(args.opponent_seeds),
        "--resume",
    ]


def frozen_job(name, condition, seed, init_w, snapshot_w, sizes) -> dict:
    """A frozen control on the held-out games (no training)."""
    ext._setup()
    ext.OVERFLOWS.clear()
    ext.CRASHES.clear()
    snapshot_w = np.asarray(snapshot_w, dtype=np.float64)
    if name == "init":
        arm = "base21"
        policy = p1.frozen(arm, np.asarray(init_w, dtype=np.float64), seed)
    elif name == "snapshot_mirror":
        arm = g.SNAPSHOT_ARM
        policy = p1.frozen(arm, snapshot_w, seed)
    elif name == "random_policy":
        arm = None
        policy = RandomPolicy(seed)
        policy.training = False
    else:
        raise ValueError(f"frozen policy must be one of {FROZEN_POLICIES}")
    opp = tuple(range(sizes["opponent_seeds"]))
    out = {
        "track": TRACK,
        "policy": name,
        "arm": arm,
        "condition": condition,
        "seed": seed,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    for key, opponent, per_order in (
        ("final_eval_vs_snapshot", "snapshot", sizes["snapshot_games_per_order"]),
        ("final_eval_vs_random_subset", "random", sizes["random_games_per_order"]),
    ):
        start = time.perf_counter()
        out[key] = g.greedy_eval_g(
            policy,
            condition,
            per_order,
            opp,
            FINAL_SPACE,
            "forget",
            opponent,
            snapshot_w,
        )
        out[key]["seconds"] = time.perf_counter() - start
    out["aborted_overflow_games"] = len(ext.OVERFLOWS)
    out["aborted_crash_games"] = len(ext.CRASHES)
    out["crashes"] = ext.CRASHES[:10]
    return out


def run_frozen(args, init_w, snapshot_w) -> None:
    out = args.out / "frozen"
    out.mkdir(parents=True, exist_ok=True)
    sizes = _sizes(args)
    with _executor(args.workers) as pool:
        futures = {}
        for name in FROZEN_POLICIES:
            for cond in args.conditions:
                for seed in args.seeds:
                    path = out / f"{cond}-{name}-seed{seed}.json"
                    if path.exists():
                        continue
                    futures[
                        pool.submit(
                            frozen_job,
                            name,
                            cond,
                            seed,
                            init_w.tolist(),
                            snapshot_w.tolist(),
                            sizes,
                        )
                    ] = path
        for fut in as_completed(futures):
            path = futures[fut]
            path.write_text(json.dumps(fut.result(), indent=1))
            print(f"frozen {path.name} done", flush=True)


def _sizes(args) -> dict:
    return {
        "opponent_seeds": args.opponent_seeds,
        "snapshot_games_per_order": args.snapshot_games_per_order,
        "random_games_per_order": args.random_games_per_order,
    }


def _settings(args) -> dict:
    settings = {
        "iterations": args.iterations,
        "exploration": args.exploration,
        "rollout": "random",
        "max_sim_steps": args.max_sim_steps,
        "reveal": args.reveal,
        "verify": args.verify,
    }
    if args.early_stop:
        # Off in the registered protocol, so its settings stay as recorded.
        # The games are the same either way; only the recorded iteration
        # and simulated-step counts are smaller with it on.
        settings["early_stop"] = True
    return settings


def games_path(out: Path, condition, seed) -> Path:
    return out / "ismcts" / f"{condition}-seed{seed}.games.jsonl"


def load_records(path: Path) -> list[dict]:
    """Recorded games; an unreadable line (a write cut off by an
    interruption) is skipped, and that game is played again on resume."""
    if not path.exists():
        return []
    records = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def ismcts_tasks(args) -> list[dict]:
    """All held-out ISMCTS games, interleaved across jobs."""
    cells = []
    for cond in args.conditions:
        for seed in args.seeds:
            cell = []
            for opponent, per_order in (
                ("snapshot", args.snapshot_games_per_order),
                ("random", args.random_games_per_order),
            ):
                cell.extend(
                    game_schedule(cond, seed, opponent, args.opponent_seeds, per_order)
                )
            cells.append(cell)
    tasks = []
    for index in range(max((len(c) for c in cells), default=0)):
        for cell in cells:
            if index < len(cell):
                tasks.append(cell[index])
    return tasks


def _append(path: Path, record: dict) -> None:
    """Append one record as a line, after a newline if an interrupted write
    left the file without one."""
    text = json.dumps(record) + "\n"
    with path.open("a+") as handle:
        end = handle.seek(0, os.SEEK_END)
        if end:
            handle.seek(end - 1)
            if handle.read(1) != "\n":
                text = "\n" + text
        handle.write(text)


def run_ismcts(args, snapshot_w) -> None:
    (args.out / "ismcts").mkdir(parents=True, exist_ok=True)
    done = {}
    for cond in args.conditions:
        for seed in args.seeds:
            records = load_records(games_path(args.out, cond, seed))
            done[(cond, seed)] = {task_key(r) for r in records}
    todo = [
        t
        for t in ismcts_tasks(args)
        if task_key(t) not in done[(t["condition"], t["seed"])]
    ]
    total = len(todo)
    print(f"ismcts: {total} games to play", flush=True)
    start = time.perf_counter()
    with _executor(
        args.workers,
        initializer=_init_worker,
        initargs=(snapshot_w.tolist(), _settings(args)),
    ) as pool:
        futures = {pool.submit(play_ismcts_game, t): t for t in todo}
        for count, fut in enumerate(as_completed(futures), start=1):
            task = futures[fut]
            _append(games_path(args.out, task["condition"], task["seed"]), fut.result())
            if count % 25 == 0 or count == total:
                rate = count / max(1e-9, time.perf_counter() - start) * 3600
                print(f"ismcts {count}/{total} games ({rate:.0f}/h)", flush=True)


def _replay_one(record, snapshot_w, settings) -> dict:
    task = {
        k: record[k]
        for k in ("condition", "seed", "opponent", "opp", "order", "g", "game_seed")
    }
    again = play_ismcts_game(task, snapshot_w, settings)
    fields = ("won", "draw", "truncated", "steps", "turns")
    search_fields = (
        "decisions",
        "searches",
        "single_action",
        "iterations",
        "sim_steps",
    )
    match = (
        all(again[f] == record[f] for f in fields)
        and all(again["search"][f] == record["search"][f] for f in search_fields)
        and again["card_log"] == record["card_log"]
    )
    return {
        "job": f"{record['condition']}-seed{record['seed']}",
        "key": list(task_key(task)),
        "match": bool(match),
        "recorded": {f: record[f] for f in fields},
        "replayed": {f: again[f] for f in fields},
    }


def _replay_baseline(name, result, snapshot_w) -> dict:
    replay = td.replay_selection(result, np.asarray(snapshot_w, dtype=np.float64))
    return {"job": name, "match": bool(replay["match"])}


def run_replay(args, snapshot_w) -> dict:
    """Replay evidence under this process's ``PYTHONHASHSEED``."""
    settings = _settings(args)
    picks = []
    for cond in args.conditions:
        for seed in args.seeds:
            records = [
                r
                for r in load_records(games_path(args.out, cond, seed))
                if r["opponent"] == "snapshot"
            ]
            records.sort(key=lambda r: (r["opp"], r["order"] != "first", r["g"]))
            picks.extend(records[: args.replay_per_job])
    baselines = load_baselines(args.out)
    with _executor(args.workers) as pool:
        ismcts_futures = [
            pool.submit(_replay_one, r, snapshot_w.tolist(), settings) for r in picks
        ]
        baseline_futures = [
            pool.submit(
                _replay_baseline,
                f"{r['condition']}-{r['arm']}-{r['train_opponent']}-"
                f"{r['algorithm']}-seed{r['seed']}",
                r,
                snapshot_w.tolist(),
            )
            for r in baselines
        ]
        ismcts_checks = [f.result() for f in ismcts_futures]
        baseline_checks = [f.result() for f in baseline_futures]
    seed_value = os.environ.get("PYTHONHASHSEED")
    out = {
        "pythonhashseed": seed_value,
        "ismcts_games": ismcts_checks,
        "ismcts_all_match": bool(ismcts_checks)
        and all(c["match"] for c in ismcts_checks),
        "baseline_selections": baseline_checks,
        "baseline_all_match": bool(baseline_checks)
        and all(c["match"] for c in baseline_checks),
    }
    out["all_match"] = out["ismcts_all_match"] and out["baseline_all_match"]
    path = args.out / f"replay-pythonhashseed{seed_value}.json"
    path.write_text(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------
def baseline_name(cell) -> str:
    algorithm, train_opponent, arm = cell
    return f"{algorithm}_{train_opponent}_{arm}"


def load_baselines(out: Path) -> list[dict]:
    root = out / "baselines"
    return [
        json.loads(f.read_text())
        for f in sorted(root.glob("*-seed*[0-9].json"))
        if ".select." not in f.name and ".weights." not in f.name
    ]


def subset_random_eval(result, sizes, snapshot_w) -> dict:
    """The selected baseline policy re-scored on the vs-random subset ISMCTS
    plays (the first ``random_games_per_order`` games of each block of the
    held-out schedule)."""
    sel = result["checkpoint_select"]
    names = p1.AGENTS[result["arm"]].feature_names()
    weights = np.array([sel["weights"][n] for n in names], dtype=np.float64)
    return g.greedy_eval_g(
        p1.frozen(result["arm"], weights, result["seed"]),
        result["condition"],
        sizes["random_games_per_order"],
        tuple(range(sizes["opponent_seeds"])),
        FINAL_SPACE,
        "forget",
        "random",
        np.asarray(snapshot_w, dtype=np.float64),
    )


def _pairs(a_by_key, b_by_key, conditions=None):
    pairs = []
    for key in sorted(a_by_key):
        if key in b_by_key and (conditions is None or key[0] in conditions):
            pairs.append(
                {
                    "condition": key[0],
                    "seed": key[1],
                    "a": a_by_key[key],
                    "b": b_by_key[key],
                }
            )
    return pairs


def gate(analysis, safety_ok, evidence_ok, min_conditions: int = 3) -> dict:
    """Pre-registered gate over one paired comparison."""
    checks = {
        "paired_ci95_low_gt_0_and_pooled_diff_gt_0": analysis["paired_ci95"][0] > 0
        and analysis["pooled_diff"] > 0,
        "conditions_ahead_2_of_3": analysis["conditions_a_ahead_2_of_3"]
        >= min_conditions,
        "safety": bool(safety_ok),
        "evidence": bool(evidence_ok),
    }
    checks["min_conditions"] = min_conditions
    checks["pass"] = all(
        checks[k]
        for k in (
            "paired_ci95_low_gt_0_and_pooled_diff_gt_0",
            "conditions_ahead_2_of_3",
            "safety",
            "evidence",
        )
    )
    return checks


def _scan_nonfinite(value) -> int:
    if isinstance(value, float):
        return int(not math.isfinite(value))
    if isinstance(value, dict):
        return sum(_scan_nonfinite(v) for v in value.values())
    if isinstance(value, list):
        return sum(_scan_nonfinite(v) for v in value)
    return 0


def _pooled(table) -> dict:
    wins = sum(v["wins"] for v in table.values())
    games = sum(v["games"] for v in table.values())
    out = _stat(wins, games)
    out["pass_gate"] = out["ci95"][0] > 0.5
    per_condition = {}
    for (cond, _seed), v in table.items():
        cell = per_condition.setdefault(cond, [0, 0])
        cell[0] += v["wins"]
        cell[1] += v["games"]
    out["per_condition"] = {k: _stat(*v) for k, v in sorted(per_condition.items())}
    return out


def _pool_matches(evals) -> dict:
    pooled = {}
    for ev in evals:
        for match, stat in ev.get("by_match", {}).items():
            cell = pooled.setdefault(match, [0, 0])
            cell[0] += stat["wins"]
            cell[1] += stat["games"]
    return {k: _stat(*v) for k, v in sorted(pooled.items())}


def _sum_card_logs(evals) -> dict:
    cards = {"PlayCard": Counter(), "DiscardOne": Counter()}
    for ev in evals:
        for kind, counts in ev.get("card_log", {}).items():
            cards[kind].update(counts)
    return {k: dict(v.most_common()) for k, v in cards.items()}


def load_replays(out: Path) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted(out.glob("replay-*.json"))]


def replay_evidence(replays) -> dict:
    """Replay evidence passes with every file matching under at least two
    distinct ``PYTHONHASHSEED`` values."""
    seeds = sorted({str(r["pythonhashseed"]) for r in replays})
    all_match = bool(replays) and all(r["all_match"] for r in replays)
    return {
        "pythonhashseeds": seeds,
        "files": len(replays),
        "ismcts_games_checked": sum(len(r["ismcts_games"]) for r in replays),
        "baseline_selections_checked": sum(
            len(r["baseline_selections"]) for r in replays
        ),
        "all_match": all_match,
        "pass": all_match and len(seeds) >= 2,
    }


def analyze(args, snapshot_w) -> dict:
    sizes = _sizes(args)
    settings = _settings(args)
    cells, records = {}, []
    for cond in args.conditions:
        for seed in args.seeds:
            rs = load_records(games_path(args.out, cond, seed))
            records.extend(rs)
            evals = {}
            for opponent in OPPONENTS:
                mine = [r for r in rs if r["opponent"] == opponent]
                evals[opponent] = summarize_games(mine, cond) if mine else None
            cells[(cond, seed)] = evals
            job = {
                "track": TRACK,
                "algorithm": ALGORITHM,
                "condition": cond,
                "seed": seed,
                "matchup": MATCHUP,
                "information_model": INFORMATION_MODEL,
                "settings": settings,
                "eval_spec": args.eval_spec,
                "commit": args.commit,
                "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                "final_eval_vs_snapshot": evals["snapshot"],
                "final_eval_vs_random_subset": evals["random"],
            }
            path = args.out / "ismcts" / f"{cond}-seed{seed}.json"
            path.write_text(json.dumps(job, indent=1))
    ismcts_snap = {k: v["snapshot"] for k, v in cells.items() if v["snapshot"]}
    ismcts_rand = {k: v["random"] for k, v in cells.items() if v["random"]}

    baselines = load_baselines(args.out)
    subset_path = args.out / "baselines_random_subset.json"
    subsets = json.loads(subset_path.read_text()) if subset_path.exists() else {}

    def subset_name(res):
        cell = (res["algorithm"], res["train_opponent"], res["arm"])
        return f"{baseline_name(cell)}|{res['condition']}|{res['seed']}"

    missing = [res for res in baselines if subset_name(res) not in subsets]
    if missing:
        with _executor(args.workers) as pool:
            futures = {
                pool.submit(
                    subset_random_eval, res, sizes, snapshot_w.tolist()
                ): subset_name(res)
                for res in missing
            }
            for fut in as_completed(futures):
                subsets[futures[fut]] = fut.result()
        subset_path.write_text(json.dumps(subsets, indent=1, sort_keys=True))
    by_cell = {}
    for res in baselines:
        cell = (res["algorithm"], res["train_opponent"], res["arm"])
        key = (res["condition"], res["seed"])
        name = subset_name(res)
        sel = res["checkpoint_select"]
        by_cell.setdefault(cell, {})[key] = {
            "snapshot": sel["final_eval_vs_snapshot"],
            "random_subset": subsets[name],
            "random_full": sel["final_eval_vs_random"],
            "seconds": res.get("seconds", 0.0) + res.get("remedy_seconds", 0.0),
        }

    frozen = {}
    for f in sorted((args.out / "frozen").glob("*.json")):
        res = json.loads(f.read_text())
        frozen.setdefault(res["policy"], {})[(res["condition"], res["seed"])] = res

    expected = len(ismcts_tasks(args))
    search = Counter()
    for r in records:
        search.update(r["search"])
    keys = {(r["condition"], r["seed"], *task_key(r)) for r in records}
    selected = [v for t in by_cell.values() for v in t.values()]
    safety = {
        "ismcts_games": len(records),
        "ismcts_unique_games": len(keys),
        "ismcts_games_expected": expected,
        "aborted": sum(r["aborted"] for r in records),
        "crashes": sum(1 for r in records if r["crash"]),
        "overflows": sum(1 for r in records if r["overflow"]),
        "draws": sum(r["draw"] for r in records),
        "truncated": sum(r["truncated"] for r in records),
        "contamination": search["contamination"],
        "verified_searches": search["verified_searches"],
        "searches": search["searches"],
        "rollout_truncations": search["rollout_truncations"],
        "known_opponent_cards_kept": search["known_opponent_cards_kept"],
        "baseline_jobs": len(baselines),
        "baseline_jobs_expected": len(BASELINE_CELLS)
        * len(args.conditions)
        * len(args.seeds),
        "baseline_crashes": sum(r.get("aborted_crash_games", 0) for r in baselines),
        "baseline_overflows": sum(
            r.get("aborted_overflow_games", 0) for r in baselines
        ),
        "baseline_remedy_aborted": sum(
            r.get("remedy_aborted_games", 0) for r in baselines
        ),
        "baseline_nonfinite": sum(_scan_nonfinite(r) for r in baselines),
        "baseline_selected_draws": sum(
            v["snapshot"]["draws"] + v["random_full"]["draws"] for v in selected
        ),
        "baseline_selected_truncated": sum(
            v["snapshot"]["truncated"] + v["random_full"]["truncated"] for v in selected
        ),
        "baseline_train_draws": sum(r.get("train_draws", 0) for r in baselines),
        "frozen_aborted": sum(
            r.get("aborted_crash_games", 0) + r.get("aborted_overflow_games", 0)
            for d in frozen.values()
            for r in d.values()
        ),
    }
    zero = (
        "aborted",
        "crashes",
        "overflows",
        "draws",
        "truncated",
        "contamination",
        "known_opponent_cards_kept",
        "baseline_crashes",
        "baseline_overflows",
        "baseline_remedy_aborted",
        "baseline_nonfinite",
        "baseline_selected_draws",
        "baseline_selected_truncated",
        "baseline_train_draws",
        "frozen_aborted",
    )
    safety_ok = (
        safety["ismcts_unique_games"] == expected == safety["ismcts_games"]
        and all(safety[k] == 0 for k in zero)
        and safety["verified_searches"] == safety["searches"]
        and safety["baseline_jobs"] == safety["baseline_jobs_expected"]
    )
    evidence = replay_evidence(load_replays(args.out))
    evidence_ok = evidence["pass"]

    def compare(b_by_key, opponent="snapshot", conditions=None, min_conditions=3):
        a = ismcts_snap if opponent == "snapshot" else ismcts_rand
        result = g.paired_analysis(_pairs(a, b_by_key, conditions))
        result["gate"] = gate(result, safety_ok, evidence_ok, min_conditions)
        return result

    def cell_table(cell, field="snapshot"):
        return {k: v[field] for k, v in by_cell.get(cell, {}).items()}

    primary = compare(cell_table(PRIMARY_BASELINE))
    paired = {}
    for cell in BASELINE_CELLS:
        if cell != PRIMARY_BASELINE and cell in by_cell:
            paired[f"ismcts - {baseline_name(cell)}"] = compare(cell_table(cell))
    for name in ("init", "random_policy"):
        if name in frozen:
            paired[f"ismcts - {name}"] = compare(
                {k: v["final_eval_vs_snapshot"] for k, v in frozen[name].items()}
            )
    best = {}
    for table in by_cell.values():
        for key, ev in table.items():
            if key not in best or ev["snapshot"]["win_rate"] > best[key]["win_rate"]:
                best[key] = ev["snapshot"]
    if best:
        paired["ismcts - oracle_best_learner"] = compare(best)
    mirror = compare(cell_table(PRIMARY_BASELINE), conditions=MIRRORS, min_conditions=2)
    random_subset = {}
    for cell in BASELINE_CELLS:
        if cell in by_cell:
            random_subset[f"ismcts - {baseline_name(cell)}"] = compare(
                cell_table(cell, "random_subset"), "random"
            )

    linear = [
        (r[k]["seconds"], r[k]["games"])
        for d in frozen.values()
        for r in d.values()
        for k in ("final_eval_vs_snapshot", "final_eval_vs_random_subset")
        if r.get("policy") != "random_policy"
    ]
    throughput = {
        "workers": args.workers,
        "cpu_count": os.cpu_count(),
        "searches": search["searches"],
        "decisions": search["decisions"],
        "iterations": search["iterations"],
        "seconds_per_search": search["search_seconds"] / max(1, search["searches"]),
        "iterations_per_second_per_process": search["iterations"]
        / max(1e-9, search["search_seconds"]),
        "sim_steps_per_iteration": search["sim_steps"] / max(1, search["iterations"]),
        "seconds_per_ismcts_game": (
            float(np.mean([r["seconds"] for r in records])) if records else None
        ),
        "seconds_per_linear_q_frozen_game": (
            sum(s for s, _ in linear) / max(1, sum(n for _, n in linear))
        ),
        "maxrss_mb": max((r["maxrss_mb"] for r in records), default=0),
        "baseline_job_seconds_mean": (
            float(np.mean([v["seconds"] for v in selected])) if selected else None
        ),
    }
    analysis = {
        "track": TRACK,
        "algorithm": ALGORITHM,
        "information_model": INFORMATION_MODEL,
        "commit": args.commit,
        "settings": settings,
        "eval_spec": args.eval_spec,
        "primary": {
            "comparison": f"ismcts - {baseline_name(PRIMARY_BASELINE)}",
            "yardstick": "held-out vs committed snapshot",
            **primary,
        },
        "secondary": {
            "absolute_vs_snapshot": _pooled(ismcts_snap) if ismcts_snap else None,
            "absolute_vs_random_subset": _pooled(ismcts_rand) if ismcts_rand else None,
            "mirror_conditions_primary": mirror,
            "paired_vs_snapshot": paired,
            "paired_vs_random_subset": random_subset,
            "frozen_controls": {
                name: {
                    "vs_snapshot": _pooled(
                        {k: v["final_eval_vs_snapshot"] for k, v in table.items()}
                    ),
                    "vs_random_subset": _pooled(
                        {k: v["final_eval_vs_random_subset"] for k, v in table.items()}
                    ),
                }
                for name, table in sorted(frozen.items())
            },
            "baselines_vs_snapshot": {
                baseline_name(cell): _pooled(cell_table(cell))
                for cell in BASELINE_CELLS
                if cell in by_cell
            },
            "baselines_vs_random_subset": {
                baseline_name(cell): _pooled(cell_table(cell, "random_subset"))
                for cell in BASELINE_CELLS
                if cell in by_cell
            },
        },
        "per_match_vs_snapshot": {
            "ismcts": _pool_matches(ismcts_snap.values()),
            baseline_name(PRIMARY_BASELINE): _pool_matches(
                cell_table(PRIMARY_BASELINE).values()
            ),
        },
        "per_card": {"ismcts_vs_snapshot": _sum_card_logs(ismcts_snap.values())},
        "safety": safety,
        "safety_ok": safety_ok,
        "replay": evidence,
        "throughput": throughput,
    }
    (args.out / "analysis.json").write_text(json.dumps(analysis, indent=1))
    return analysis


def build_parser() -> ArgumentParser:
    p = ArgumentParser("Separate new learner: SO-ISMCTS vs the verified learners")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    p.add_argument("--init", type=Path, default=DEFAULT_INIT)
    p.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--iterations", type=int, default=PROTOCOL["iterations"])
    p.add_argument("--exploration", type=float, default=PROTOCOL["exploration"])
    p.add_argument("--max-sim-steps", type=int, default=PROTOCOL["max_sim_steps"])
    p.add_argument("--reveal", default="forget", choices=("forget",))
    p.add_argument(
        "--no-verify",
        dest="verify",
        action="store_false",
        default=PROTOCOL["verify"],
        help="skip the live-game fingerprint check around each search "
        "(the protocol keeps it on)",
    )
    p.add_argument(
        "--early-stop",
        action="store_true",
        help="end a search once its move cannot change in the iterations "
        "left: the same games, fewer recorded iterations (off in the "
        "protocol; its replay stage checks the recorded counts)",
    )
    p.add_argument("--opponent-seeds", type=int, default=PROTOCOL["opponent_seeds"])
    p.add_argument(
        "--snapshot-games-per-order",
        type=int,
        default=PROTOCOL["snapshot_games_per_order"],
    )
    p.add_argument(
        "--random-games-per-order",
        type=int,
        default=PROTOCOL["random_games_per_order"],
    )
    p.add_argument("--baseline-games", type=int, default=PROTOCOL["baseline_games"])
    p.add_argument(
        "--baseline-check-games",
        type=int,
        default=PROTOCOL["baseline_check_games"],
        help="per seat order",
    )
    p.add_argument("--replay-per-job", type=int, default=1)
    p.add_argument(
        "--workers",
        type=int,
        default=12,
        help="worker processes (0 runs the frozen, ISMCTS and replay stages "
        "in this process; the baselines stage needs at least 1)",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    check_settings(_settings(args))
    args.out.mkdir(parents=True, exist_ok=True)
    init_w, init_provenance = p1.load_phase0_init(args.init, "weights_avg")
    snapshot_w, snapshot_provenance = g.load_snapshot(
        args.snapshot, "weights_avg", arm=g.SNAPSHOT_ARM
    )
    args.commit = g._git_commit()
    args.eval_spec = {
        "track": TRACK,
        "algorithm": ALGORITHM,
        "matchup": MATCHUP,
        "information_model": INFORMATION_MODEL,
        "holdout_space": FINAL_SPACE,
        "sub_decisions": sub_decisions_record(),
        "holdout_opponent_seeds": list(range(args.opponent_seeds)),
        "snapshot_games_per_order": args.snapshot_games_per_order,
        "random_games_per_order": args.random_games_per_order,
        "game_seed": "FINAL_SPACE + opp*1_000_003 + g (phase2g.greedy_eval_g)",
        "eval_opponent_seed": "game_seed*31 + opp (fresh opponent per game)",
        "search_seed": "seed*1_000_000_007 + game_seed*31 + opp",
        "learner_seat": "seat 0 (first player) for order 'first', 1 for 'second'",
        "settings": _settings(args),
        "baseline_cells": [baseline_name(c) for c in BASELINE_CELLS],
        "primary_baseline": baseline_name(PRIMARY_BASELINE),
        "frozen_controls": list(FROZEN_POLICIES),
        "baseline_games": args.baseline_games,
        "baseline_check_games_per_order": args.baseline_check_games,
        "snapshot": snapshot_provenance,
        "init": init_provenance,
        "conditions": list(args.conditions),
        "seeds": list(args.seeds),
        "commit": args.commit,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    meta_path = args.out / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"runs": []}
    run = {
        "args": {
            k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
        },
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "commit": args.commit,
        "machine": {
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "python": sys.version.split()[0],
        },
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    meta["runs"].append(run)
    meta["eval_spec"] = args.eval_spec
    meta_path.write_text(json.dumps(meta, indent=1))
    if "baselines" in args.stages:
        td.main(baseline_argv(args))
    if "frozen" in args.stages:
        run_frozen(args, init_w, snapshot_w)
    if "ismcts" in args.stages:
        run_ismcts(args, snapshot_w)
    if "replay" in args.stages:
        replay = run_replay(args, snapshot_w)
        print(
            f"replay PYTHONHASHSEED={replay['pythonhashseed']}: "
            f"ismcts {replay['ismcts_all_match']}, "
            f"baselines {replay['baseline_all_match']}",
            flush=True,
        )
    if "analyze" in args.stages:
        analysis = analyze(args, snapshot_w)
        print(json.dumps(analysis["primary"], indent=1), flush=True)
    run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta_path.write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
