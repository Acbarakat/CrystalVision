"""ISMCTS v2 (issue #121): heuristic sub-decisions, informed or truncated
rollouts and a budget curve, against the committed snapshot.

    PYTHONPATH=. SDL_VIDEODRIVER=dummy PYTHONHASHSEED=0 \\
        python -m crystalvision.simulation.learning.phase_ismcts_v2 \\
        --out /tmp/opencode/ismcts-v2-runs/protocol

The protocol is pre-registered in ``docs/phase-ismcts-v2-protocol.md``
(committed with this code before any protocol game). Every arm is SO-ISMCTS
(:mod:`ismcts`, :mod:`ismcts_v2`) at c = 0.7, ``reveal=forget``, open-decklist
determinization, ``verify`` on and the exact early stop, playing the same
held-out games against the committed snapshot (deterministic sub-decisions,
as in #94). The arms (:data:`ARMS`):

``A0``
    The #94 settings: 50 iterations, uniform-random rollouts, the live env's
    sub-decisions (deterministic targets, random payments) for the searcher
    and in its simulations.
``A1``
    A0 plus the heuristic sub-decisions of #119 Stage A for the searcher's
    real moves and, for both seats, inside its simulations.
``A2``
    A1 with the committed snapshot's greedy linear policy (epsilon 0.1) as
    the rollout policy of both seats.
``A3``
    A1 with rollouts cut after ``HORIZON`` rollout steps, the cut scored by
    the committed leaf evaluator (:mod:`leaf_value`).
``A2_time`` / ``A3_time``
    A2 / A3 at the iteration counts that match A1's seconds per search
    (fixed before the run from the pilot calibration).
``A4_10`` / ``A4_25`` / ``A4_100``
    A0 at 10 / 25 / 100 iterations on the subset schedule (budget curve,
    calibration only).

Stages (``--stages``, default ``games replay analyze``; each resumes):

``calibrate``
    Pilot-space games (not protocol games) that time the arms in one pool;
    writes ``calibration.json`` with the equal-time iteration counts the
    pre-registration then fixes.
``games``
    Every held-out game of every arm and of the snapshot-mirror control,
    interleaved in one pool; each finished game is appended to
    ``<out>/games/<arm>/<condition>-seed<seed>.games.jsonl``.
``replay``
    Re-plays the first recorded game of every (arm, job) in fresh processes
    and writes ``replay-pythonhashseed<value>.json``.
``analyze``
    Per-arm job summaries and ``analysis.json``: the primary claims with the
    #94 gate, the secondaries, safety, replay evidence and cost.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import sys
import time
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import as_completed
from dataclasses import dataclass
from pathlib import Path

from .lazy import np

from . import extended as ext
from . import ismcts
from . import ismcts_v2 as v2
from . import phase2g as g
from .harness import sub_decisions_record
from .phase_ismcts import (
    _append,
    _pooled,
    _stat,
    gate,
    load_records,
    replay_evidence,
    summarize_games,
)
from .pool import game_pool
from .scores import vector

TRACK = "ismcts_v2"
ISSUE = 121
CONDITIONS = g.CONDITIONS
MIRRORS = tuple(c for c in CONDITIONS if c.startswith("same_"))
SEEDS = (34, 35, 36)
OPPONENT_SEEDS = 5
DEFAULT_SNAPSHOT = g.DEFAULT_SNAPSHOT
SNAPSHOT_SHA256 = "055215857232dfa4eca03804d7c01251f47d00ab4a67c4a6f0dd3678841e3708"

# Seed spaces, above every recorded one (ladder 200,000,000+, distillation
# 300,000,000+, #122 Stage 3 400,000,000+). Held-out game:
# HOLDOUT_SPACE + seed*SEED_STRIDE + opp*OPP_STRIDE + g, so each job seed has
# its own games; both seat orders play the same game seed.
HOLDOUT_SPACE = 600_000_000
SEED_STRIDE = 1_000_000
OPP_STRIDE = 10_000
PILOT_SPACE = 530_000_000  # timing calibration and exploratory pilots

# Fixed by docs/phase-ismcts-v2-protocol.md before any protocol game.
ITERATIONS = ismcts.ITERATIONS  # 50
EXPLORATION = ismcts.EXPLORATION  # 0.7
MAX_SIM_STEPS = ismcts.MAX_SIM_STEPS  # 5000 (safety cap; never the cut)
EPSILON = 0.1
HORIZON = 20
GAMES_PER_ORDER = 50  # per opponent seed and seat order: 500 per job
SUBSET_PER_ORDER = 10  # A4 subset: the first 10 games of each block
# Equal-time iteration counts, fixed by the calibration of protocol §11.3.
TIME_ITERATIONS = {"A2_time": 73, "A3_time": 159}
TIME_TOLERANCE = 1.10
# SHA-256 of the committed leaf evaluator (learning/weights/ismcts_v2_leaf_value.json)
LEAF_SHA256 = "43ba2e735f74525986adaf5d9f0e0f4677c3f8f637b432f93667e450d430b797"

ARMS: dict[str, dict] = {
    "A0": {"iterations": ITERATIONS, "sub_decisions": "deterministic"},
    "A1": {"iterations": ITERATIONS, "sub_decisions": "heuristic"},
    "A2": {
        "iterations": ITERATIONS,
        "sub_decisions": "heuristic",
        "rollout": "snapshot",
        "epsilon": EPSILON,
    },
    "A3": {
        "iterations": ITERATIONS,
        "sub_decisions": "heuristic",
        "horizon": HORIZON,
    },
    "A2_time": {
        "iterations": TIME_ITERATIONS["A2_time"],
        "sub_decisions": "heuristic",
        "rollout": "snapshot",
        "epsilon": EPSILON,
    },
    "A3_time": {
        "iterations": TIME_ITERATIONS["A3_time"],
        "sub_decisions": "heuristic",
        "horizon": HORIZON,
    },
    "A4_10": {"iterations": 10, "sub_decisions": "deterministic", "subset": True},
    "A4_25": {"iterations": 25, "sub_decisions": "deterministic", "subset": True},
    "A4_100": {"iterations": 100, "sub_decisions": "deterministic", "subset": True},
}
CONTROL = "snapshot_mirror"
PRIMARY = (("A1", "A0"), ("A2", "A1"), ("A3", "A1"))
EQUAL_TIME = (("A2_time", "A1"), ("A3_time", "A1"))
BUDGET_CURVE = (("A4_10", 10), ("A4_25", 25), ("A0", 50), ("A4_100", 100))
STAGES = ("calibrate", "games", "replay", "analyze")
DEFAULT_STAGES = ("games", "replay", "analyze")
INFORMATION_MODEL = (
    "reveal=forget, open decklist: the searcher sees its own Hand and every "
    "public zone; the opponent's Hand and Main Deck are redealt from their "
    "combined multiset and its own Main Deck is reshuffled"
)


@dataclass(frozen=True)
class Registration:
    """What one pre-registration fixes that another of the same protocol may
    change: the job seeds, the pilot games of the equal-time calibration and
    its iteration counts. The default is the #121 one; the rerun on the faster
    engine has its own (:mod:`phase_ismcts_v2_rerun`)."""

    seeds: tuple
    time_iterations: dict
    pilot_offset: int = 0


ORIGINAL = Registration(SEEDS, TIME_ITERATIONS)


def arm_settings(arm: str, time_iterations=None) -> dict:
    """The full settings of one arm (``time_iterations`` overrides the
    equal-time iteration counts, for the calibration stage only)."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {tuple(ARMS)}")
    spec = dict(ARMS[arm])
    if time_iterations and arm in time_iterations:
        spec["iterations"] = time_iterations[arm]
    heuristic = spec["sub_decisions"] == "heuristic"
    return {
        "iterations": spec["iterations"],
        "exploration": EXPLORATION,
        "max_sim_steps": MAX_SIM_STEPS,
        "reveal": "forget",
        "verify": True,
        "early_stop": True,
        "searcher_sub_decisions": spec["sub_decisions"],
        "sim_sub_decisions": "heuristic" if heuristic else None,
        "rollout": spec.get("rollout", "random"),
        "rollout_epsilon": spec.get("epsilon"),
        "horizon": spec.get("horizon"),
        "leaf_evaluator": v2.LEAF_VALUE_FILE if spec.get("horizon") else None,
        "schedule": "subset" if spec.get("subset") else "full",
    }


def make_arm_policy(settings: dict, seed: int, snapshot_w, evaluator=None):
    """The searcher of one game."""
    if settings["iterations"] is None:
        raise ValueError("equal-time iterations are not fixed yet")
    common = {
        "iterations": settings["iterations"],
        "exploration": settings["exploration"],
        "seed": seed,
        "reveal_mode": "forget",
        "max_sim_steps": settings["max_sim_steps"],
        "verify": settings["verify"],
        "early_stop": settings["early_stop"],
        "sim_sub_decisions": settings["sim_sub_decisions"],
    }
    if settings["rollout"] == "random" and settings["horizon"] is None:
        return ismcts.ISMCTSPolicy(**common)
    return v2.ISMCTSv2Policy(
        rollout=settings["rollout"],
        rollout_weights=snapshot_w if settings["rollout"] == "snapshot" else None,
        rollout_epsilon=settings["rollout_epsilon"] or 0.0,
        horizon=settings["horizon"],
        leaf_evaluator=evaluator if settings["horizon"] is not None else None,
        **common,
    )


def holdout_seed(seed: int, opp: int, game: int) -> int:
    return HOLDOUT_SPACE + seed * SEED_STRIDE + opp * OPP_STRIDE + game


def search_seed(seed: int, game_seed: int, opp: int) -> int:
    """The search RNG seed of one game (the same for every arm)."""
    return seed * 1_000_000_007 + game_seed * 31 + opp


def game_schedule(condition, seed, games_per_order, opponent_seeds=None):
    """Every held-out game of one (condition, seed) job, in a fixed order.

    The first ``SUBSET_PER_ORDER`` games of each (opponent seed, seat order)
    block form the subset schedule."""
    if opponent_seeds is None:
        opponent_seeds = OPPONENT_SEEDS
    tasks = []
    for opp in range(opponent_seeds):
        for order in ("first", "second"):
            for game in range(games_per_order):
                tasks.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "opponent": "snapshot",
                        "opp": opp,
                        "order": order,
                        "g": game,
                        "game_seed": holdout_seed(seed, opp, game),
                    }
                )
    return tasks


def task_key(task) -> tuple:
    return (task["opp"], task["order"], task["g"])


# ----------------------------------------------------------------------
# Playing
# ----------------------------------------------------------------------
_WORKER: dict = {}


def _init_worker(snapshot_w, time_iterations) -> None:
    _WORKER["snapshot_w"] = vector(snapshot_w)
    _WORKER["time_iterations"] = time_iterations


def _evaluator():
    if "evaluator" not in _WORKER:
        _WORKER["evaluator"] = v2.load_leaf_evaluator(sha256=LEAF_SHA256)
    return _WORKER["evaluator"]


def play_arm_game(task, snapshot_w=None, time_iterations=None) -> dict:
    """Play one game: the arm's searcher (or the snapshot, for the control)
    against the committed snapshot."""
    snapshot_w = _WORKER.get("snapshot_w") if snapshot_w is None else snapshot_w
    if time_iterations is None:
        time_iterations = _WORKER.get("time_iterations")
    ext._setup()
    crashes_before = len(ext.CRASHES)
    overflows_before = len(ext.OVERFLOWS)
    game_seed = task["game_seed"]
    opp = task["opp"]
    seat = 0 if task["order"] == "first" else 1
    arm = task["arm"]
    policies = [None, None]
    sub = None
    if arm == CONTROL:
        policy = g.FrozenSnapshotPolicy(snapshot_w, task["seed"])
        settings = None
    else:
        settings = arm_settings(arm, time_iterations)
        evaluator = _evaluator() if settings["horizon"] is not None else None
        policy = make_arm_policy(
            settings, search_seed(task["seed"], game_seed, opp), snapshot_w, evaluator
        )
        if settings["searcher_sub_decisions"] != "deterministic":
            sub = {seat: settings["searcher_sub_decisions"]}
    policies[seat] = policy
    policies[1 - seat] = g.make_opponent("snapshot", game_seed * 31 + opp, snapshot_w)
    decks, pair, label = ext.game_decks(task["condition"], game_seed, task["g"])
    start = time.perf_counter()
    result = ext.play_game(
        decks,
        pair,
        policies,
        seed=game_seed,
        reveal_mode="forget",
        label=label,
        sub_decisions=sub,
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
            "search": dict(policy.stats) if settings is not None else {},
            "card_log": (
                {k: dict(v) for k, v in policy.card_log.items()}
                if settings is not None
                else {"PlayCard": {}, "DiscardOne": {}}
            ),
            "sub_decisions": None if result is None else result.sub_decisions,
            "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
            "pid": os.getpid(),
            "finished_at": time.time(),
        }
    )
    return record


def games_path(out: Path, arm: str, condition, seed) -> Path:
    return out / "games" / arm / f"{condition}-seed{seed}.games.jsonl"


def arm_tasks(args, arm: str) -> list[dict]:
    """Every game of one arm (or the control), per job in schedule order."""
    subset = arm != CONTROL and ARMS[arm].get("subset")
    per_order = min(SUBSET_PER_ORDER, args.games_per_order) if subset else None
    tasks = []
    for cond in args.conditions:
        for seed in args.seeds:
            for task in game_schedule(cond, seed, args.games_per_order):
                if per_order is not None and task["g"] >= per_order:
                    continue
                tasks.append({**task, "arm": arm})
    return tasks


def all_tasks(args) -> list[dict]:
    """Every game of the run, interleaved so that every arm sees the same
    machine load: game by game, then job by job, then arm by arm."""
    per_arm = [arm_tasks(args, arm) for arm in [*args.arms, CONTROL]]
    by_game: dict = {}
    for tasks in per_arm:
        for task in tasks:
            key = (task["g"], task["opp"], task["order"])
            by_game.setdefault(key, []).append(task)
    ordered = []
    for key in sorted(by_game, key=lambda k: (k[0], k[1], k[2] != "first")):
        ordered.extend(by_game[key])
    return ordered


def run_games(args, snapshot_w) -> None:
    done: dict = {}
    for arm in [*args.arms, CONTROL]:
        for cond in args.conditions:
            for seed in args.seeds:
                path = games_path(args.out, arm, cond, seed)
                path.parent.mkdir(parents=True, exist_ok=True)
                done[(arm, cond, seed)] = {task_key(r) for r in load_records(path)}
    todo = [
        t
        for t in all_tasks(args)
        if task_key(t) not in done[(t["arm"], t["condition"], t["seed"])]
    ]
    total = len(todo)
    print(f"games: {total} to play", flush=True)
    start = time.perf_counter()
    with game_pool(
        args.workers,
        initializer=_init_worker,
        initargs=(snapshot_w.tolist(), args.time_iterations),
    ) as pool:
        futures = {pool.submit(play_arm_game, t): t for t in todo}
        for count, fut in enumerate(as_completed(futures), start=1):
            task = futures.pop(fut)
            path = games_path(args.out, task["arm"], task["condition"], task["seed"])
            _append(path, fut.result())
            if count % 50 == 0 or count == total:
                rate = count / max(1e-9, time.perf_counter() - start) * 3600
                print(f"games {count}/{total} ({rate:.0f}/h)", flush=True)


# ----------------------------------------------------------------------
# Replay
# ----------------------------------------------------------------------
REPLAY_FIELDS = ("won", "draw", "truncated", "steps", "turns")
REPLAY_SEARCH_FIELDS = (
    "decisions",
    "searches",
    "single_action",
    "iterations",
    "iterations_skipped",
    "sim_steps",
    "rollout_steps",
    "leaf_evaluations",
    "rollout_truncations",
    "verified_searches",
    "contamination",
)


def _replay_one(record, snapshot_w, time_iterations) -> dict:
    task = {
        k: record[k]
        for k in ("arm", "condition", "seed", "opp", "order", "g", "game_seed")
    }
    again = play_arm_game(task, vector(snapshot_w), time_iterations)
    match = (
        all(again[f] == record[f] for f in REPLAY_FIELDS)
        and all(
            again["search"].get(f) == record["search"].get(f)
            for f in REPLAY_SEARCH_FIELDS
        )
        and again["card_log"] == record["card_log"]
    )
    return {
        "arm": record["arm"],
        "job": f"{record['condition']}-seed{record['seed']}",
        "key": list(task_key(task)),
        "match": bool(match),
        "recorded": {f: record[f] for f in REPLAY_FIELDS},
        "replayed": {f: again[f] for f in REPLAY_FIELDS},
    }


def replay_picks(args) -> list[dict]:
    """The first recorded game (schedule order) of every (arm, job)."""
    picks = []
    for arm in [*args.arms, CONTROL]:
        for cond in args.conditions:
            for seed in args.seeds:
                records = load_records(games_path(args.out, arm, cond, seed))
                records.sort(key=lambda r: (r["opp"], r["order"] != "first", r["g"]))
                picks.extend(records[: args.replay_per_job])
    return picks


def run_replay(args, snapshot_w) -> dict:
    picks = replay_picks(args)
    with game_pool(args.workers) as pool:
        futures = [
            pool.submit(_replay_one, r, snapshot_w.tolist(), args.time_iterations)
            for r in picks
        ]
        checks = [f.result() for f in futures]
    seed_value = os.environ.get("PYTHONHASHSEED")
    out = {
        "pythonhashseed": seed_value,
        "games": checks,
        "all_match": bool(checks) and all(c["match"] for c in checks),
        # replay_evidence() reads these two keys
        "ismcts_games": checks,
        "baseline_selections": [],
    }
    path = args.out / f"replay-pythonhashseed{seed_value}.json"
    path.write_text(json.dumps(out, indent=1))
    return out


def load_replays(out: Path) -> list[dict]:
    return [json.loads(f.read_text()) for f in sorted(out.glob("replay-*.json"))]


def arm_replay_evidence(replays, arms) -> dict:
    """Replay evidence restricted to the games of ``arms``: every one of them
    matches, under at least two ``PYTHONHASHSEED`` values. ``status`` is
    ``failed`` if any replayed game differs, ``missing`` if a hash seed or an
    arm has no replay, else ``ok``."""
    files = []
    for r in replays:
        games = [c for c in r["games"] if c["arm"] in arms]
        files.append(
            {
                "pythonhashseed": r["pythonhashseed"],
                "games": games,
                "all_match": bool(games) and all(c["match"] for c in games),
                "ismcts_games": games,
                "baseline_selections": [],
            }
        )
    out = replay_evidence(files)
    replayed = {c["arm"] for f in files for c in f["games"]}
    if any(not c["match"] for f in files for c in f["games"]):
        out["status"] = "failed"
    elif out["pass"] and set(arms) <= replayed:
        out["status"] = "ok"
    else:
        out["status"] = "missing"
    out["pass"] = out["status"] == "ok"
    return out


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------
SAFETY_ZERO = (
    "aborted",
    "crashes",
    "overflows",
    "draws",
    "truncated",
    "contamination",
    "known_opponent_cards_kept",
)


def arm_safety(records, expected: int, control: bool = False) -> dict:
    keys = {(r["condition"], r["seed"], *task_key(r)) for r in records}
    search = Counter()
    for r in records:
        search.update(r["search"])
    out = {
        "games": len(records),
        "unique_games": len(keys),
        "expected": expected,
        "aborted": sum(r["aborted"] for r in records),
        "crashes": sum(1 for r in records if r["crash"]),
        "overflows": sum(1 for r in records if r["overflow"]),
        "draws": sum(r["draw"] for r in records),
        "truncated": sum(r["truncated"] for r in records),
        "contamination": search["contamination"],
        "verified_searches": search["verified_searches"],
        "searches": search["searches"],
        "known_opponent_cards_kept": search["known_opponent_cards_kept"],
        "rollout_truncations": search["rollout_truncations"],
    }
    failed = any(out[k] != 0 for k in SAFETY_ZERO) or (
        not control and out["verified_searches"] != out["searches"]
    )
    complete = out["unique_games"] == expected == out["games"]
    out["status"] = "failed" if failed else ("ok" if complete else "missing")
    out["ok"] = out["status"] == "ok"
    return out


def cost(records) -> dict:
    """Strength-per-second inputs: seconds per search and per game, and the
    search work per search."""
    search = Counter()
    for r in records:
        search.update(r["search"])
    searches = max(1, search["searches"])
    return {
        "games": len(records),
        "seconds_per_game": (
            float(np.mean([r["seconds"] for r in records])) if records else None
        ),
        "searches_per_game": search["searches"] / max(1, len(records)),
        "seconds_per_search": search["search_seconds"] / searches,
        "iterations_per_search": search["iterations"] / searches,
        "iterations_skipped_per_search": search.get("iterations_skipped", 0) / searches,
        "sim_steps_per_search": search["sim_steps"] / searches,
        "sim_steps_per_iteration": search["sim_steps"] / max(1, search["iterations"]),
        "rollout_steps_per_iteration": search.get("rollout_steps", 0)
        / max(1, search["iterations"]),
        "leaf_evaluations_per_iteration": search.get("leaf_evaluations", 0)
        / max(1, search["iterations"]),
        "seconds_per_iteration": search["search_seconds"]
        / max(1, search["iterations"]),
        "maxrss_mb": max((r["maxrss_mb"] for r in records), default=0),
    }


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


def _restrict(records, subset: bool):
    if not subset:
        return records
    return [r for r in records if r["g"] < SUBSET_PER_ORDER]


def analyze(args, snapshot_w) -> dict:
    arms = [*args.arms, CONTROL]
    records = {}
    for arm in arms:
        records[arm] = {}
        for cond in args.conditions:
            for seed in args.seeds:
                records[arm][(cond, seed)] = load_records(
                    games_path(args.out, arm, cond, seed)
                )

    def table(arm, subset=False):
        out = {}
        for key, rs in records[arm].items():
            rs = _restrict(rs, subset)
            if rs:
                out[key] = summarize_games(rs, key[0])
        return out

    full = {arm: table(arm) for arm in arms}
    subset = {arm: table(arm, subset=True) for arm in arms}
    for arm in arms:
        for (cond, seed), summary in full[arm].items():
            job = {
                "track": TRACK,
                "arm": arm,
                "settings": (
                    None if arm == CONTROL else arm_settings(arm, args.time_iterations)
                ),
                "condition": cond,
                "seed": seed,
                "commit": args.commit,
                "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                "final_eval_vs_snapshot": summary,
            }
            path = args.out / "games" / arm / f"{cond}-seed{seed}.json"
            path.write_text(json.dumps(job, indent=1))

    safety = {}
    for arm in arms:
        flat = [r for rs in records[arm].values() for r in rs]
        safety[arm] = arm_safety(flat, len(arm_tasks(args, arm)), arm == CONTROL)
    replays = load_replays(args.out)
    evidence_all = arm_replay_evidence(replays, set(arms))

    def compare(a, b, conditions=None, min_conditions=3):
        result = g.paired_analysis(_pairs(full[a], full[b], conditions))
        safe = combine(safety[a]["status"], safety[b]["status"])
        evidence = arm_replay_evidence(replays, {a, b})
        result["gate"] = gate(result, safe == "ok", evidence["pass"], min_conditions)
        result["safety_status"] = safe
        result["replay"] = evidence
        result["verdict"] = verdict(result["gate"], safe, evidence["status"])
        return result

    primary = {}
    for a, b in PRIMARY:
        if a in args.arms and b in args.arms:
            res = compare(a, b)
            res["mirror_only"] = compare(a, b, MIRRORS, min_conditions=2)
            primary[f"{a} - {b}"] = res

    costs = {arm: cost([r for rs in records[arm].values() for r in rs]) for arm in arms}
    equal_time = {}
    for a, b in EQUAL_TIME:
        if a in args.arms and b in args.arms:
            res = compare(a, b)
            res["mirror_only"] = compare(a, b, MIRRORS, min_conditions=2)
            ratio = costs[a]["seconds_per_search"] / max(
                1e-9, costs[b]["seconds_per_search"]
            )
            res["seconds_per_search_ratio"] = ratio
            res["at_equal_time"] = ratio <= TIME_TOLERANCE
            if res["verdict"] == "PASS" and not res["at_equal_time"]:
                res["verdict"] = "PARTIAL"  # not shown at equal time
            equal_time[f"{a} - {b}"] = res

    curve = []
    for arm, budget in BUDGET_CURVE:
        if arm in args.arms:
            curve.append(
                {
                    "arm": arm,
                    "iterations": budget,
                    "vs_snapshot_subset": _pooled(subset[arm]) if subset[arm] else None,
                    "cost_subset": cost(
                        [r for rs in records[arm].values() for r in _restrict(rs, True)]
                    ),
                }
            )
    curve_steps = {}
    present = [arm for arm, _ in BUDGET_CURVE if arm in args.arms]
    for lo, hi in zip(present, present[1:]):
        curve_steps[f"{hi} - {lo}"] = g.paired_analysis(_pairs(subset[hi], subset[lo]))

    full_arms = [a for a in args.arms if not ARMS[a].get("subset")]
    descriptive = {}
    for i, a in enumerate(full_arms):
        for b in full_arms[i + 1 :]:
            descriptive[f"{a} - {b}"] = g.paired_analysis(_pairs(full[a], full[b]))

    analysis = {
        "track": TRACK,
        "issue": ISSUE,
        "commit": args.commit,
        "eval_spec": args.eval_spec,
        "arms": {arm: arm_settings(arm, args.time_iterations) for arm in args.arms},
        "primary": primary,
        "secondary": {
            "absolute_vs_snapshot": {
                arm: _pooled(full[arm]) for arm in arms if full[arm]
            },
            "equal_time": equal_time,
            "budget_curve": curve,
            "budget_curve_steps": curve_steps,
            "descriptive_pairs": descriptive,
            "per_match_vs_snapshot": {
                arm: _pool_matches(full[arm].values()) for arm in arms
            },
        },
        "cost": costs,
        "safety": safety,
        "safety_ok": all(s["ok"] for s in safety.values()),
        "replay": evidence_all,
    }
    (args.out / "analysis.json").write_text(json.dumps(analysis, indent=1))
    return analysis


def _pool_matches(evals) -> dict:
    pooled: dict = {}
    for ev in evals:
        for match, stat in ev.get("by_match", {}).items():
            cell = pooled.setdefault(match, [0, 0])
            cell[0] += stat["wins"]
            cell[1] += stat["games"]
    return {k: _stat(*v) for k, v in sorted(pooled.items())}


def combine(*statuses: str) -> str:
    """``failed`` beats ``missing`` beats ``ok``."""
    if "failed" in statuses:
        return "failed"
    if "missing" in statuses:
        return "missing"
    return "ok"


def verdict(checks: dict, safety_status: str, evidence_status: str) -> str:
    """The #94 rules (protocol section 7).

    ``FAIL`` (a verified negative result) when the paired CI or the seed rule
    fails, or when a safety count or a replay is nonzero / mismatched;
    ``PARTIAL`` when the strength items hold but some games or replay
    evidence are missing; ``PASS`` when every computed gate item holds (tests
    and lint, gate item 5, are checked outside the analysis).
    """
    strength = (
        checks["paired_ci95_low_gt_0_and_pooled_diff_gt_0"]
        and checks["conditions_ahead_2_of_3"]
    )
    status = combine(safety_status, evidence_status)
    if not strength or status == "failed":
        return "FAIL"
    if status == "missing":
        return "PARTIAL"
    return "PASS"


# ----------------------------------------------------------------------
# Calibration (pilot space; before the pre-registration)
# ----------------------------------------------------------------------
CALIBRATION_ARMS = ("A1", "A2", "A3")


def calibration_tasks(games: int, arms, offset: int = 0) -> list[dict]:
    """Pilot games: game ``k`` has condition ``CONDITIONS[k % 5]``, seat
    order ``(k // 5) % 2``, seed ``PILOT_SPACE + offset + k``; every arm plays
    every game (interleaved)."""
    tasks = []
    for k in range(games):
        game_seed = PILOT_SPACE + offset + k
        for arm in arms:
            tasks.append(
                {
                    "arm": arm,
                    "condition": CONDITIONS[k % len(CONDITIONS)],
                    "seed": 0,
                    "opponent": "snapshot",
                    "opp": 0,
                    "order": "first" if (k // 5) % 2 == 0 else "second",
                    "g": k,
                    "game_seed": game_seed,
                }
            )
    return tasks


def run_calibration(args, snapshot_w) -> dict:
    """Time A1/A2/A3 at 50 iterations in one pool, set the equal-time
    iteration counts, then time A1 against A2/A3 at those counts."""
    offset = args.pilot_offset
    out = {"pilot_space": PILOT_SPACE + offset, "games": args.calibration_games}

    def play(tasks, time_iterations):
        with game_pool(
            args.workers,
            initializer=_init_worker,
            initargs=(snapshot_w.tolist(), time_iterations),
        ) as pool:
            futures = [pool.submit(play_arm_game, t) for t in tasks]
            return [f.result() for f in futures]

    first = play(
        calibration_tasks(args.calibration_games, CALIBRATION_ARMS, offset), None
    )
    per_arm = {
        arm: cost([r for r in first if r["arm"] == arm]) for arm in CALIBRATION_ARMS
    }
    ref = per_arm["A1"]["seconds_per_search"]
    proposed = {
        "A2_time": max(
            1, round(ITERATIONS * ref / per_arm["A2"]["seconds_per_search"])
        ),
        "A3_time": max(
            1, round(ITERATIONS * ref / per_arm["A3"]["seconds_per_search"])
        ),
    }
    out["round1"] = {"cost": per_arm, "proposed_iterations": proposed}
    tasks = calibration_tasks(
        args.calibration_games,
        ("A1", "A2_time", "A3_time"),
        offset=offset + 100_000,
    )
    second = play(tasks, proposed)
    per_arm2 = {
        arm: cost([r for r in second if r["arm"] == arm])
        for arm in ("A1", "A2_time", "A3_time")
    }
    ref2 = per_arm2["A1"]["seconds_per_search"]
    adjusted = {
        arm: max(1, round(proposed[arm] * ref2 / per_arm2[arm]["seconds_per_search"]))
        for arm in proposed
    }
    out["round2"] = {
        "cost": per_arm2,
        "ratios": {arm: per_arm2[arm]["seconds_per_search"] / ref2 for arm in proposed},
        "adjusted_iterations": adjusted,
    }
    out["records"] = {
        "round1": [
            {k: r[k] for k in ("arm", "condition", "g", "won", "steps", "seconds")}
            for r in first
        ],
        "round2": [
            {k: r[k] for k in ("arm", "condition", "g", "won", "steps", "seconds")}
            for r in second
        ],
    }
    (args.out / "calibration.json").write_text(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_parser(registration: Registration = ORIGINAL) -> ArgumentParser:
    p = ArgumentParser("ISMCTS v2 (issue #121) against the committed snapshot")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stages", nargs="+", default=list(DEFAULT_STAGES), choices=STAGES)
    p.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--seeds", type=int, nargs="+", default=list(registration.seeds))
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--games-per-order", type=int, default=GAMES_PER_ORDER)
    p.add_argument("--replay-per-job", type=int, default=1)
    p.add_argument("--calibration-games", type=int, default=40)
    p.add_argument(
        "--workers",
        type=int,
        default=12,
        help="worker processes (0 runs every task in this process)",
    )
    return p


def main(argv=None, registration: Registration = ORIGINAL) -> int:
    parser = build_parser(registration)
    args = parser.parse_args(argv)
    args.time_iterations = dict(registration.time_iterations)
    args.pilot_offset = registration.pilot_offset
    unfixed = [a for a in args.arms if args.time_iterations.get(a, 0) is None]
    if unfixed and set(args.stages) - {"calibrate"}:
        parser.error(f"the equal-time iterations of {unfixed} are not fixed yet")
    args.out.mkdir(parents=True, exist_ok=True)
    snapshot_w, provenance = g.load_weights(
        args.snapshot, "weights_avg", arm=g.SNAPSHOT_ARM
    )
    if provenance["sha256"] != SNAPSHOT_SHA256:
        raise ValueError("the snapshot file is not the committed snapshot")
    args.commit = g._git_commit()
    args.eval_spec = {
        "track": TRACK,
        "issue": ISSUE,
        "information_model": INFORMATION_MODEL,
        "holdout_space": HOLDOUT_SPACE,
        "game_seed": "HOLDOUT_SPACE + seed*1_000_000 + opp*10_000 + g",
        "opponent": "committed snapshot, deterministic sub-decisions, "
        "seeded game_seed*31 + opp",
        "search_seed": "seed*1_000_000_007 + game_seed*31 + opp (every arm)",
        "learner_seat": "seat 0 (first player) for order 'first', 1 for 'second'",
        "opponent_seeds": OPPONENT_SEEDS,
        "games_per_order": args.games_per_order,
        "subset_per_order": SUBSET_PER_ORDER,
        "arms": {arm: arm_settings(arm, args.time_iterations) for arm in args.arms},
        "time_iterations": args.time_iterations,
        "time_tolerance": TIME_TOLERANCE,
        "leaf_evaluator_sha256": LEAF_SHA256,
        "sub_decisions_heuristic_seat": sub_decisions_record({0: "heuristic"}),
        "snapshot": provenance,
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
    if "calibrate" in args.stages:
        calibration = run_calibration(args, snapshot_w)
        print(json.dumps(calibration["round2"]["ratios"], indent=1), flush=True)
    if "games" in args.stages:
        run_games(args, snapshot_w)
    if "replay" in args.stages:
        replay = run_replay(args, snapshot_w)
        print(
            f"replay PYTHONHASHSEED={replay['pythonhashseed']}: {replay['all_match']}",
            flush=True,
        )
    if "analyze" in args.stages:
        analysis = analyze(args, snapshot_w)
        print(
            json.dumps(
                {k: v["verdict"] for k, v in analysis["primary"].items()}, indent=1
            ),
            flush=True,
        )
    run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta_path.write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
