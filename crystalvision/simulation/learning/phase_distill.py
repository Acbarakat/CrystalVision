"""Search distillation (Expert Iteration) runner: issue #122.

    PYTHONPATH=. SDL_VIDEODRIVER=dummy PYTHONHASHSEED=0 \\
        python -m crystalvision.simulation.learning.phase_distill \\
        --out /tmp/opencode/distill-runs/protocol

The protocol is pre-registered in ``docs/phase-distill-protocol.md``. Every
game in it uses the heuristic sub-decisions (#119 Stage A) for both seats.

Stages (``--stages``, default all, in this order; each one resumes):

``data``
    ISMCTS teacher games (:mod:`distill`): self-play and against the committed
    snapshot, per condition and data block. One JSON line per game in
    ``<out>/data/b<block>.games.jsonl`` and a ``GameRecorder`` file per game in
    ``<out>/data/records``.
``encode``
    Checks that every game record replays to its recorded digest, re-plays
    every game from its action log and encodes the recorded decisions into
    ``<out>/dataset/distill.npz`` (+ manifest with its SHA-256).
``train``
    One network per seed (``<out>/networks/net-seed<seed>.pt`` + ``.json``),
    on the GPU when there is one.
``baselines``
    The strongest linear learner cell, ``td_lambda_random_cards``, retrained
    on the same seeds by ``phase_td.main`` with ``--sub-decisions heuristic``.
``eval``
    Every network on the verified held-out games (``FINAL_SPACE``, opponent
    seeds 0-4, both seat orders) against the committed snapshot and
    ``RandomPolicy``, on the CPU with deterministic settings, plus the frozen
    controls (snapshot mirror, ``RandomPolicy``) on the same games.
``search``
    ISMCTS at the teacher's settings on a subset of those held-out games (the
    gap to the teacher, and the Stage 2 reference), then the guided searches
    (``guided.GuidedISMCTSPolicy``) on the same subset: equal iterations, and
    equal wall-clock time by the registered calibration rule.
``replay``
    Re-plays the first game of every evaluation job, every baseline job's
    checkpoint selection and a sample of generation records, and writes
    ``replay-pythonhashseed<value>.json``.
``analyze``
    ``analysis.json``: the paired primary comparison, gate, secondaries,
    safety, replay evidence and costs.
"""

from __future__ import annotations

import hashlib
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

from . import distill as d
from . import extended as ext
from . import ismcts
from . import phase2g as g
from .harness import sub_decisions_record, wilson
from .policies import RandomPolicy

TRACK = "search_distillation"
STAGES = ("data", "encode", "train", "baselines", "eval", "search", "replay", "analyze")
CONDITIONS = d.CONDITIONS
MIRRORS = tuple(c for c in CONDITIONS if c.startswith("same_"))
FINAL_SPACE = g.FINAL_SPACE
SEEDS = (25, 26, 27)
SUB_DECISIONS = d.SUB_DECISIONS
PRIMARY_BASELINE = "td_lambda_random_cards"
EVAL_OPPONENTS = ("snapshot", "random")
FROZEN_CONTROLS = ("snapshot_mirror", "random_policy")
SEARCH_POLICIES = ("ismcts", "guided_iter", "guided_time")

# Fixed by docs/phase-distill-protocol.md.
PROTOCOL = {
    "sub_decisions": SUB_DECISIONS,
    "reveal": "forget",
    "teacher": dict(d.TEACHER),
    "data_blocks": [0, 1],
    # Games per condition, one entry per data block (block 0: the pilot block).
    "selfplay_games": [32, 64],
    "snapshot_games": [32, 64],
    "seeds": list(SEEDS),
    "opponent_seeds": 5,
    "snapshot_games_per_order": 50,
    "random_games_per_order": 50,
    "search_games_per_order": 10,  # the ISMCTS / guided held-out subset
    "baseline_games": 500,
    "baseline_check_games": 50,
    "eval_chunk": 25,
}


# ----------------------------------------------------------------------
# Workers
# ----------------------------------------------------------------------
_WORKER: dict = {}


def _init_worker(snapshot_w, extra=None) -> None:
    _WORKER["snapshot_w"] = np.asarray(snapshot_w, dtype=np.float64)
    _WORKER.update(extra or {})


class _InlineExecutor:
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


def _run_tasks(tasks, fn, path_for, workers, snapshot_w, label, extra=None):
    """Run ``fn(task)`` for every task whose id is not yet recorded; append
    each result to ``path_for(task)`` as it finishes."""
    done: dict[Path, set] = {}
    todo = []
    for task in tasks:
        path = path_for(task)
        if path not in done:
            done[path] = {r["id"] for r in d.load_jsonl(path)}
        if task["id"] not in done[path]:
            todo.append(task)
    print(f"{label}: {len(todo)} of {len(tasks)} tasks to run", flush=True)
    if not todo:
        return 0
    start = time.perf_counter()
    last = 0.0
    with _executor(workers, _init_worker, (snapshot_w, extra)) as pool:
        futures = {pool.submit(fn, task): task for task in todo}
        for count, future in enumerate(as_completed(futures), 1):
            record = future.result()
            d.append_jsonl(path_for(futures[future]), record)
            elapsed = time.perf_counter() - start
            if count == len(todo) or elapsed - last >= 60:
                last = elapsed
                print(f"{label}: {count}/{len(todo)} ({elapsed:.0f}s)", flush=True)
    return len(todo)


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def data_path(out: Path, block: int) -> Path:
    return out / "data" / f"b{block}.games.jsonl"


def _play_data_task(task):
    return d.play_task(task, _WORKER["snapshot_w"], _WORKER["records_dir"])


def block_games(args, block: int) -> dict:
    """Games per condition of a data block: ``--selfplay-games`` and
    ``--snapshot-games`` give one count per ``--data-blocks`` entry, or one
    count for every block."""
    i = list(args.data_blocks).index(block)

    def pick(counts):
        return counts[0] if len(counts) == 1 else counts[i]

    return {
        "selfplay": pick(args.selfplay_games),
        "vs_snapshot": pick(args.snapshot_games),
    }


def data_tasks(args) -> list[dict]:
    tasks = []
    for block in args.data_blocks:
        tasks.extend(
            d.tasks_for(
                block,
                block_games(args, block),
                conditions=args.conditions,
                teacher=_teacher_settings(args),
            )
        )
    # Self-play games cost about twice as much: start them first.
    tasks.sort(key=lambda t: (t["kind"] != "selfplay", t["block"], t["id"]))
    return tasks


def run_data(args, snapshot_w) -> None:
    records_dir = args.out / "data" / "records"
    _run_tasks(
        data_tasks(args),
        _play_data_task,
        lambda t: data_path(args.out, t["block"]),
        args.workers,
        snapshot_w,
        "data",
        {"records_dir": str(records_dir)},
    )


def load_data_records(args) -> list[dict]:
    wanted = {t["id"] for t in data_tasks(args)}
    records = []
    for block in args.data_blocks:
        for record in d.load_jsonl(data_path(args.out, block)):
            if record["id"] in wanted:
                records.append(record)
    return records


def _teacher_settings(args) -> dict:
    return {
        **d.TEACHER,
        "iterations": args.iterations,
        "exploration": args.exploration,
        "max_sim_steps": args.max_sim_steps,
    }


# ----------------------------------------------------------------------
# Encode and train
# ----------------------------------------------------------------------
def dataset_path(out: Path) -> Path:
    return out / "dataset" / "distill.npz"


def network_path(out: Path, seed: int) -> Path:
    return out / "networks" / f"net-seed{seed}.pt"


def _verify_record(record_and_dir):
    record, games_dir = record_and_dir
    try:
        return record["id"], d.verify_game_record(record, games_dir)
    except Exception as error:  # noqa: BLE001 - counted as a failed check
        return record["id"], repr(error)


def run_encode(args) -> dict:
    path = dataset_path(args.out)
    if path.with_suffix(".manifest.json").exists():
        manifest = json.loads(path.with_suffix(".manifest.json").read_text())
        print(f"encode: {path} exists ({manifest['decisions']} decisions)", flush=True)
        return manifest
    records = load_data_records(args)
    expected = len(data_tasks(args))
    if len(records) != expected:
        raise RuntimeError(f"encode: {len(records)} of {expected} data games recorded")
    games_dir = str(args.out / "data" / "records")
    start = time.perf_counter()
    usable = [r for r in records if not r["aborted"]]
    with _executor(args.workers) as pool:
        futures = [pool.submit(_verify_record, (r, games_dir)) for r in usable]
        checks = dict(f.result() for f in futures)
    failed = {k: v for k, v in checks.items() if v is not True}
    data = d.build_dataset(records, workers=args.workers)
    sources = {}
    for block in args.data_blocks:
        raw = data_path(args.out, block).read_bytes()
        sources[f"b{block}"] = {
            "file": data_path(args.out, block).name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "games": sum(1 for r in records if r["block"] == block),
        }
    manifest = d.save_dataset(
        data,
        path,
        meta={
            "sources": sources,
            "games_recorded": len(records),
            "games_aborted": sum(r["aborted"] for r in records),
            "record_replays_checked": len(checks),
            "record_replays_failed": failed,
            "by_kind": dict(Counter(str(k) for k in data["game_kind"])),
            "by_condition": dict(Counter(str(c) for c in data["game_condition"])),
            "decisions_by_kind": {
                kind: int(
                    sum(1 for gi in data["game"] if str(data["game_kind"][gi]) == kind)
                )
                for kind in d.KINDS
            },
            "sub_decisions": SUB_DECISIONS,
            "teacher": _teacher_settings(args),
            "seconds": time.perf_counter() - start,
            "commit": args.commit,
        },
    )
    print(
        f"encode: {manifest['decisions']} decisions from {manifest['games']} games, "
        f"{len(failed)} record replay failures, sha256 {manifest['sha256'][:12]}",
        flush=True,
    )
    return manifest


# Fixed after the pilot (docs/phase-distill-protocol.md §10).
TRAINING = {
    "epochs": 40,
    "batch_size": 128,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "value_weight": 0.25,
    "val_fraction": 0.1,
    "patience": 8,
    "select": "val_policy_ce",
    "target": "chosen",
    "value_target": "root",
    "value_refit": True,
    "value_epochs": 60,
}


def run_train(args) -> None:
    from . import encoder as enc
    from . import network as net

    data, manifest = d.load_dataset(dataset_path(args.out))
    for seed in args.seeds:
        path = network_path(args.out, seed)
        if path.with_suffix(".json").exists():
            print(f"train: {path.name} exists", flush=True)
            continue
        import torch

        config = net.NetConfig()
        model, metrics = d.train_network(data, seed, config, **TRAINING)
        table = enc.CardTable()
        for code in data["codes"]:
            table.add_code(str(code))
        net.save_checkpoint(
            model,
            path,
            table,
            meta={
                "track": TRACK,
                "seed": seed,
                "dataset": {
                    "file": manifest["file"],
                    "sha256": manifest["sha256"],
                    "decisions": manifest["decisions"],
                    "games": manifest["games"],
                },
                "training": metrics,
                "sub_decisions": SUB_DECISIONS,
                "commit": args.commit,
                "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                "device_name": (
                    torch.cuda.get_device_name(0)
                    if metrics["device"] == "cuda"
                    else platform.processor()
                ),
            },
        )
        best = metrics["best"]
        print(
            f"train: seed {seed} best epoch {metrics['best_epoch']} "
            f"val policy KL {best.get('val_policy_kl', float('nan')):.4f} "
            f"top1 {best.get('val_top1', float('nan')):.3f} "
            f"value acc {best.get('val_value_acc', float('nan')):.3f} "
            f"({metrics['seconds']:.0f}s on {metrics['device']})",
            flush=True,
        )


# ----------------------------------------------------------------------
# Baselines
# ----------------------------------------------------------------------
def baseline_argv(args) -> list[str]:
    """``phase_td`` arguments for the paired ``td_lambda_random_cards`` cell
    under the protocol's sub-decision mode (its other defaults are the
    registered BD learner settings)."""
    return [
        "--out",
        str(args.out / "baselines"),
        "--seeds",
        *map(str, args.seeds),
        "--conditions",
        *args.conditions,
        "--arms",
        "cards",
        "--algorithms",
        "td_lambda",
        "--train-opponents",
        "random",
        "--sub-decisions",
        SUB_DECISIONS,
        "--games",
        str(args.baseline_games),
        "--check-games",
        str(args.baseline_check_games),
        "--eval-games",
        str(2 * args.opponent_seeds * args.snapshot_games_per_order),
        "--opponent-seeds",
        str(args.opponent_seeds),
        "--init",
        str(args.init),
        "--snapshot",
        str(args.snapshot),
        "--workers",
        str(max(1, args.workers)),
        "--resume",
    ]


def load_baselines(out: Path) -> dict:
    """``{(condition, seed): result}`` of the baseline jobs."""
    results = {}
    for f in sorted((out / "baselines").glob("*-cards-random-td_lambda-seed*.json")):
        if ".weights." in f.name:
            continue
        r = json.loads(f.read_text())
        results[(r["condition"], r["seed"])] = r
    return results


# ----------------------------------------------------------------------
# Held-out games (network, frozen controls, searches)
# ----------------------------------------------------------------------
def holdout_games(
    condition, opponent, opponent_seeds, games_per_order, space=FINAL_SPACE
) -> list[dict]:
    """The held-out games of ``phase2g.greedy_eval_g`` in its order (``space``:
    the first game seed; Stage 3 uses a fresh one)."""
    games = []
    for opp in range(opponent_seeds):
        for order in ("first", "second"):
            for k in range(games_per_order):
                games.append(
                    {
                        "condition": condition,
                        "opponent": opponent,
                        "opp": opp,
                        "order": order,
                        "g": k,
                        "game_seed": space + opp * 1_000_003 + k,
                    }
                )
    return games


def search_seed(seed: int, game_seed: int, opp: int) -> int:
    return seed * 1_000_000_007 + game_seed * 31 + opp


def _network_evaluator(path: str, sha256: str | None = None):
    cache = _WORKER.setdefault("evaluators", {})
    if path not in cache:
        from . import network as net

        net.cpu_inference_mode(1)
        model, sidecar = net.load_checkpoint(path)
        cache[path] = (net.NetworkEvaluator(model), sidecar)
    if sha256 is not None and cache[path][1]["weights_sha256"] != sha256:
        raise ValueError(f"{path}: weights sha256 is not the registered {sha256}")
    return cache[path]


def make_eval_policy(task: dict, game: dict):
    """The task's policy for one game: ``task["kind"]`` (default: the task's
    ``policy`` label) names the policy kind."""
    kind = task.get("kind", task["policy"])
    snapshot_w = _WORKER["snapshot_w"]
    if kind == "network":
        from . import network as net

        evaluator, _sidecar = _network_evaluator(
            task["network"], task.get("network_sha256")
        )
        return net.NetworkPolicy(None, evaluator=evaluator)
    if kind == "snapshot_mirror":
        from . import phase1 as p1

        return p1.frozen(g.SNAPSHOT_ARM, snapshot_w, task["seed"])
    if kind == "random_policy":
        policy = RandomPolicy(task["seed"])
        policy.training = False
        return policy
    seed = search_seed(task["seed"], game["game_seed"], game["opp"])
    if kind == "ismcts":
        teacher = task["teacher"]
        # The teacher's settings with the exact early stop (#94): the same moves
        # as a full 50-iteration search, about 12% cheaper. As the wall-clock
        # reference this makes the equal-time comparison stricter.
        return ismcts.ISMCTSPolicy(
            iterations=teacher["iterations"],
            exploration=teacher["exploration"],
            seed=seed,
            reveal_mode="forget",
            max_sim_steps=teacher["max_sim_steps"],
            verify=True,
            early_stop=True,
        )
    if kind in ("guided_iter", "guided_time", "guided_calibration", "guided"):
        from . import guided

        evaluator, _sidecar = _network_evaluator(
            task["network"], task.get("network_sha256")
        )
        return guided.GuidedISMCTSPolicy(
            evaluator,
            iterations=task["iterations"],
            seed=seed,
            verify=True,
            root=task.get("root", "gumbel"),
        )
    raise ValueError(f"unknown evaluation policy {kind!r}")


def play_eval_game(task: dict, game: dict) -> dict:
    """One held-out game: the task's policy vs the game's opponent, with the
    protocol's sub-decisions for both seats (identical to ``greedy_eval_g``)."""
    ext._setup()
    crashes = len(ext.CRASHES)
    overflows = len(ext.OVERFLOWS)
    seat = 0 if game["order"] == "first" else 1
    policy = make_eval_policy(task, game)
    policies = [None, None]
    policies[seat] = policy
    policies[1 - seat] = g.make_opponent(
        game["opponent"], game["game_seed"] * 31 + game["opp"], _WORKER["snapshot_w"]
    )
    decks, pair, label = ext.game_decks(game["condition"], game["game_seed"], game["g"])
    start = time.perf_counter()
    result = ext.play_game(
        decks,
        pair,
        policies,
        seed=game["game_seed"],
        reveal_mode="forget",
        label=label,
        sub_decisions=task["sub_decisions"],
    )
    seconds = time.perf_counter() - start
    stats = getattr(policy, "stats", None)
    return {
        **game,
        "seat": seat,
        "label": label,
        "match": g.match_label(game["condition"], label, seat),
        "aborted": result is None,
        "crash": ext.CRASHES[crashes]["error"] if len(ext.CRASHES) > crashes else None,
        "overflow": (
            ext.OVERFLOWS[overflows] if len(ext.OVERFLOWS) > overflows else None
        ),
        "won": bool(result is not None and result.winner == seat),
        "draw": bool(result is not None and result.draw),
        "truncated": bool(result is not None and result.truncated),
        "steps": None if result is None else result.steps,
        "turns": None if result is None else result.turns,
        "seconds": seconds,
        "stats": dict(stats) if isinstance(stats, dict) else None,
        "card_log": (
            {k: dict(v) for k, v in policy.card_log.items()}
            if hasattr(policy, "card_log")
            else None
        ),
    }


def run_eval_task(task: dict) -> dict:
    games = [play_eval_game(task, game) for game in task["games"]]
    return {
        "id": task["id"],
        "policy": task["policy"],
        "seed": task["seed"],
        "condition": task["condition"],
        "opponent": task["opponent"],
        "games": games,
        "maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "pid": os.getpid(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }


def eval_path(out: Path, policy: str) -> Path:
    return out / "eval" / f"{policy}.jsonl"


def _chunks(games, size):
    return [games[i : i + size] for i in range(0, len(games), size)]


def eval_tasks(args) -> list[dict]:
    """Network seeds and frozen controls on every held-out game."""
    tasks = []
    per_opponent = {
        "snapshot": args.snapshot_games_per_order,
        "random": args.random_games_per_order,
    }
    policies = [("network", seed) for seed in args.seeds]
    policies += [(name, seed) for name in FROZEN_CONTROLS for seed in args.seeds[:1]]
    for policy, seed in policies:
        for condition in args.conditions:
            for opponent in EVAL_OPPONENTS:
                games = holdout_games(
                    condition, opponent, args.opponent_seeds, per_opponent[opponent]
                )
                for c, chunk in enumerate(_chunks(games, PROTOCOL["eval_chunk"])):
                    task = {
                        "id": f"{policy}-seed{seed}-{condition}-{opponent}-{c}",
                        "policy": policy,
                        "seed": seed,
                        "condition": condition,
                        "opponent": opponent,
                        "games": chunk,
                        "sub_decisions": SUB_DECISIONS,
                    }
                    if policy == "network":
                        task["network"] = str(network_path(args.out, seed))
                    tasks.append(task)
    return tasks


def run_eval(args, snapshot_w) -> None:
    _run_tasks(
        eval_tasks(args),
        run_eval_task,
        lambda t: eval_path(args.out, t["policy"]),
        args.workers,
        snapshot_w,
        "eval",
    )


# Stage 2: the equal-wall-clock budget comes from a registered calibration.
CALIBRATION_SPACE_BLOCK = 8  # DISTILL_SPACE block of the calibration games
CALIBRATION_GAMES = 4  # per condition, against the snapshot
GUIDED_SEED_INDEX = 0  # Stage 2 uses the first seed's network
MAX_GUIDED_ITERATIONS = 2000


def calibration_tasks(args) -> list[dict]:
    tasks = []
    net_seed = args.seeds[GUIDED_SEED_INDEX]
    for policy in ("ismcts", "guided_calibration"):
        for condition in args.conditions:
            for k in range(CALIBRATION_GAMES):
                seed = d.game_seed(CALIBRATION_SPACE_BLOCK, condition, "vs_snapshot", k)
                game = {
                    "condition": condition,
                    "opponent": "snapshot",
                    "opp": 0,
                    "order": "first" if k % 2 == 0 else "second",
                    "g": k,
                    "game_seed": seed,
                }
                tasks.append(
                    {
                        "id": f"calibration-{policy}-{condition}-{k}",
                        "policy": policy,
                        "seed": net_seed,
                        "condition": condition,
                        "opponent": "snapshot",
                        "games": [game],
                        "sub_decisions": SUB_DECISIONS,
                        "teacher": _teacher_settings(args),
                        "network": str(network_path(args.out, net_seed)),
                        "iterations": args.iterations,
                    }
                )
    return tasks


def calibration(args) -> dict:
    """Equal-time iterations: the vanilla search's mean seconds per search
    divided by the guided search's mean seconds per iteration, both measured
    on the calibration games in one pool (floor, capped)."""
    path = args.out / "search" / "calibration.json"
    if path.exists():
        return json.loads(path.read_text())
    records = d.load_jsonl(args.out / "search" / "calibration.jsonl")
    sums = {}
    for record in records:
        for game in record["games"]:
            s = sums.setdefault(record["policy"], Counter())
            s.update(
                {
                    "search_seconds": game["stats"]["search_seconds"],
                    "searches": game["stats"]["searches"],
                    "iterations": game["stats"]["iterations"],
                    "games": 1,
                }
            )
    vanilla = sums["ismcts"]["search_seconds"] / max(1, sums["ismcts"]["searches"])
    guided_it = sums["guided_calibration"]["search_seconds"] / max(
        1, sums["guided_calibration"]["iterations"]
    )
    iterations = int(
        min(MAX_GUIDED_ITERATIONS, max(1, math.floor(vanilla / guided_it)))
    )
    out = {
        "rule": "floor(vanilla seconds per search / guided seconds per iteration), "
        f"capped at {MAX_GUIDED_ITERATIONS}",
        "vanilla_seconds_per_search": vanilla,
        "guided_seconds_per_iteration": guided_it,
        "guided_time_iterations": iterations,
        "sums": {k: dict(v) for k, v in sums.items()},
        "commit": args.commit,
    }
    path.write_text(json.dumps(out, indent=1))
    return out


def search_tasks(args, guided_time_iterations=None) -> list[dict]:
    """ISMCTS and the guided searches on the held-out subset (vs snapshot)."""
    tasks = []
    seed = args.seeds[0]
    net = str(network_path(args.out, args.seeds[GUIDED_SEED_INDEX]))
    budgets = {
        "ismcts": args.iterations,
        "guided_iter": args.iterations,
        "guided_time": guided_time_iterations,
    }
    for policy in SEARCH_POLICIES:
        if budgets[policy] is None:
            continue
        for condition in args.conditions:
            games = holdout_games(
                condition, "snapshot", args.opponent_seeds, args.search_games_per_order
            )
            for game in games:
                key = f"{game['opp']}-{game['order']}-{game['g']}"
                tasks.append(
                    {
                        "id": f"{policy}-{condition}-{key}",
                        "policy": policy,
                        "seed": seed,
                        "condition": condition,
                        "opponent": "snapshot",
                        "games": [game],
                        "sub_decisions": SUB_DECISIONS,
                        "teacher": _teacher_settings(args),
                        "network": net,
                        "iterations": budgets[policy],
                    }
                )
    # Most expensive first: vanilla ISMCTS, then equal-time guided.
    rank = {"ismcts": 0, "guided_time": 1, "guided_iter": 2}
    tasks.sort(key=lambda t: rank[t["policy"]])
    return tasks


def run_search(args, snapshot_w) -> None:
    path = args.out / "search" / "calibration.jsonl"
    stage2 = "stage2" in args.search_parts
    if stage2:
        _run_tasks(
            calibration_tasks(args),
            run_eval_task,
            lambda t: path,
            args.workers,
            snapshot_w,
            "calibration",
        )
        budget = calibration(args)["guided_time_iterations"]
        print(f"search: guided_time uses {budget} iterations", flush=True)
    else:
        budget = None
    tasks = search_tasks(args, budget)
    if not stage2:
        tasks = [t for t in tasks if t["policy"] == "ismcts"]
    _run_tasks(
        tasks,
        run_eval_task,
        lambda t: args.out / "search" / f"{t['policy']}.jsonl",
        args.workers,
        snapshot_w,
        "search",
    )


# ----------------------------------------------------------------------
# Replay
# ----------------------------------------------------------------------
GAME_FIELDS = ("won", "draw", "truncated", "steps", "turns")
STAT_FIELDS = (
    "decisions",
    "searches",
    "single_action",
    "iterations",
    "sim_steps",
    "network_calls",
)


def _replay_eval_game(task_and_record):
    task, record = task_and_record
    game = {
        k: record[k]
        for k in ("condition", "opponent", "opp", "order", "g", "game_seed")
    }
    again = play_eval_game(task, game)
    stats_match = True
    if record.get("stats") is not None:
        stats_match = all(
            (again["stats"] or {}).get(f) == record["stats"].get(f)
            for f in STAT_FIELDS
            if f in record["stats"]
        )
    match = (
        all(again[f] == record[f] for f in GAME_FIELDS)
        and stats_match
        and again["card_log"] == record["card_log"]
    )
    return {
        "policy": task["policy"],
        "seed": task["seed"],
        "condition": game["condition"],
        "game": [game["opp"], game["order"], game["g"]],
        "match": bool(match),
        "recorded": {f: record[f] for f in GAME_FIELDS},
        "replayed": {f: again[f] for f in GAME_FIELDS},
    }


def _replay_baseline(name_result):
    from . import phase_td as td

    name, result = name_result
    replay = td.replay_selection(result, _WORKER["snapshot_w"])
    return {"job": name, "match": bool(replay["match"])}


def _replay_data(record):
    task = {k: record[k] for k in d.make_task(0, d.CONDITIONS[0], d.KINDS[0], 0)}
    if "rollin" in record:  # a Stage 3 DAgger game
        task["rollin"] = record["rollin"]
    again = d.play_task(task, _WORKER["snapshot_w"])
    fields = ("winner", "steps", "turns", "actions", "decisions", "record_digest")
    return {
        "id": record["id"],
        "match": all(again[f] == record[f] for f in fields),
    }


def _first_records(path: Path, key) -> list:
    """The first game of every group (``key(task record)``) in a JSONL file."""
    firsts = {}
    for record in d.load_jsonl(path):
        group = key(record)
        if group is None:
            continue
        current = firsts.get(group)
        if current is None or record["id"] < current["id"]:
            firsts[group] = record
    return [firsts[k] for k in sorted(firsts)]


def run_replay(args, snapshot_w) -> dict:
    from . import network as net

    eval_checks, search_checks = [], []
    picks = []
    for policy in ("network", *FROZEN_CONTROLS):
        for rec in _first_records(
            eval_path(args.out, policy),
            lambda r: (
                (r["seed"], r["condition"])
                if r["opponent"] == "snapshot" and r["id"].endswith("-0")
                else None
            ),
        ):
            task = {k: v for k, v in rec.items() if k not in ("games",)}
            task["sub_decisions"] = SUB_DECISIONS
            if policy == "network":
                task["network"] = str(network_path(args.out, rec["seed"]))
            picks.append(("eval", task, rec["games"][0]))
    for policy in SEARCH_POLICIES:
        path = args.out / "search" / f"{policy}.jsonl"
        tasks = {t["id"]: t for t in search_tasks(args, _guided_budget(args))}
        for rec in _first_records(path, lambda r: r["condition"]):
            task = dict(tasks[rec["id"]])
            task.pop("games")
            picks.append(("search", task, rec["games"][0]))
    baselines = load_baselines(args.out)
    data_picks = []
    for block in args.data_blocks:
        records = sorted(
            (
                r
                for r in d.load_jsonl(data_path(args.out, block))
                if r["kind"] == "vs_snapshot"
            ),
            key=lambda r: (r["condition"], r["k"]),
        )
        data_picks.extend(records[: args.replay_data_per_block])
    with _executor(args.workers, _init_worker, (snapshot_w, None)) as pool:
        game_futures = [
            (kind, pool.submit(_replay_eval_game, (task, record)))
            for kind, task, record in picks
        ]
        baseline_futures = [
            pool.submit(
                _replay_baseline,
                (f"{cond}-cards-random-td_lambda-seed{seed}", result),
            )
            for (cond, seed), result in sorted(baselines.items())
        ]
        data_futures = [pool.submit(_replay_data, r) for r in data_picks]
        for kind, future in game_futures:
            (eval_checks if kind == "eval" else search_checks).append(future.result())
        baseline_checks = [f.result() for f in baseline_futures]
        data_checks = [f.result() for f in data_futures]
    checkpoints = []
    for seed in args.seeds:
        path = network_path(args.out, seed)
        if path.exists():
            try:
                net.load_checkpoint(path)
                checkpoints.append({"seed": seed, "match": True})
            except ValueError as error:
                checkpoints.append({"seed": seed, "match": False, "error": str(error)})
    seed_value = os.environ.get("PYTHONHASHSEED")
    out = {
        "pythonhashseed": seed_value,
        "eval_games": eval_checks,
        "search_games": search_checks,
        "baseline_selections": baseline_checks,
        "data_games": data_checks,
        "checkpoints": checkpoints,
    }
    groups = (
        "eval_games",
        "search_games",
        "baseline_selections",
        "data_games",
        "checkpoints",
    )
    for group in groups:
        out[f"{group}_all_match"] = bool(out[group]) and all(
            c["match"] for c in out[group]
        )
    out["all_match"] = all(out[f"{group}_all_match"] for group in groups)
    path = args.out / f"replay-pythonhashseed{seed_value}.json"
    path.write_text(json.dumps(out, indent=1))
    print(
        f"replay PYTHONHASHSEED={seed_value}: "
        + ", ".join(f"{group} {out[f'{group}_all_match']}" for group in groups),
        flush=True,
    )
    return out


def _guided_budget(args):
    path = args.out / "search" / "calibration.json"
    if path.exists():
        return json.loads(path.read_text())["guided_time_iterations"]
    return None


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------
_T975 = {
    n: v
    for n, v in zip(
        range(1, 31),
        (
            12.706,
            4.303,
            3.182,
            2.776,
            2.571,
            2.447,
            2.365,
            2.306,
            2.262,
            2.228,
            2.201,
            2.179,
            2.160,
            2.145,
            2.131,
            2.120,
            2.110,
            2.101,
            2.093,
            2.086,
            2.080,
            2.074,
            2.069,
            2.064,
            2.060,
            2.056,
            2.052,
            2.048,
            2.045,
            2.042,
        ),
    )
}


def _stat(wins, games):
    rate, lo, hi = wilson(wins, games)
    return {"games": games, "wins": wins, "win_rate": rate, "ci95": [lo, hi]}


def summarize(games: list[dict]) -> dict:
    """``greedy_eval_g``-shaped summary of per-game records (aborted games are
    left out of the rates and counted)."""
    done = [r for r in games if not r["aborted"]]
    out = _stat(sum(r["won"] for r in done), len(done))
    out["pass_gate"] = out["ci95"][0] > 0.5
    out["aborted"] = len(games) - len(done)
    out["crashes"] = sum(1 for r in games if r["crash"])
    out["overflows"] = sum(1 for r in games if r["overflow"])
    out["draws"] = sum(r["draw"] for r in done)
    out["truncated"] = sum(r["truncated"] for r in done)
    steps = [r["steps"] for r in done]
    turns = [r["turns"] for r in done]
    out["mean_steps"] = float(np.mean(steps)) if steps else 0.0
    out["max_steps"] = max(steps, default=0)
    out["mean_turns"] = float(np.mean(turns)) if turns else 0.0
    out["max_turns"] = max(turns, default=0)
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
    out["seconds"] = float(sum(r["seconds"] for r in games))
    out["seconds_per_game"] = out["seconds"] / max(1, len(games))
    stats = Counter()
    for r in games:
        if r.get("stats"):
            stats.update(
                {k: v for k, v in r["stats"].items() if isinstance(v, (int, float))}
            )
    out["stats"] = dict(stats)
    if stats.get("searches"):
        out["stats"]["seconds_per_search"] = stats["search_seconds"] / stats["searches"]
    return out


def _game_key(r) -> tuple:
    return (r["condition"], r["opponent"], r["opp"], r["order"], r["g"])


def game_paired(a_games, b_games) -> dict:
    """Game-level paired difference ``a - b`` on the games both played."""
    a = {_game_key(r): r for r in a_games if not r["aborted"]}
    b = {_game_key(r): r for r in b_games if not r["aborted"]}
    keys = sorted(set(a) & set(b))
    diffs = np.asarray([float(a[k]["won"]) - float(b[k]["won"]) for k in keys])
    n = len(diffs)
    mean = float(diffs.mean()) if n else 0.0
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0
    half = 1.959964 * sd / math.sqrt(n) if n > 1 else 0.0
    per_condition = {}
    for k, diff in zip(keys, diffs):
        per_condition.setdefault(k[0], []).append(diff)
    return {
        "games": n,
        "a_wins": int(sum(a[k]["won"] for k in keys)),
        "b_wins": int(sum(b[k]["won"] for k in keys)),
        "a_win_rate": float(np.mean([a[k]["won"] for k in keys])) if n else 0.0,
        "b_win_rate": float(np.mean([b[k]["won"] for k in keys])) if n else 0.0,
        "mean_diff": mean,
        "paired_ci95": [mean - half, mean + half],
        "a_only_wins": int(sum(1 for d_ in diffs if d_ > 0)),
        "b_only_wins": int(sum(1 for d_ in diffs if d_ < 0)),
        "per_condition": {
            c: {"games": len(v), "mean_diff": float(np.mean(v))}
            for c, v in sorted(per_condition.items())
        },
    }


def load_eval(out: Path, policy: str, folder: str = "eval") -> dict:
    """``{(seed, condition, opponent): [game, ...]}`` for one policy."""
    cells: dict = {}
    for record in d.load_jsonl(out / folder / f"{policy}.jsonl"):
        key = (record["seed"], record["condition"], record["opponent"])
        cells.setdefault(key, []).extend(record["games"])
    return cells


def gate(analysis, safety_ok, evidence_ok, min_conditions: int = 3) -> dict:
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


def replay_evidence(out: Path) -> dict:
    replays = [json.loads(f.read_text()) for f in sorted(out.glob("replay-*.json"))]
    seeds = sorted({str(r["pythonhashseed"]) for r in replays})
    all_match = bool(replays) and all(r["all_match"] for r in replays)
    return {
        "pythonhashseeds": seeds,
        "files": len(replays),
        "all_match": all_match,
        "checked": {
            group: sum(len(r[group]) for r in replays)
            for group in (
                "eval_games",
                "search_games",
                "baseline_selections",
                "data_games",
                "checkpoints",
            )
        },
        "pass": all_match and len(seeds) >= 2,
    }


def _scan_nonfinite(value) -> int:
    if isinstance(value, float):
        return int(not math.isfinite(value))
    if isinstance(value, dict):
        return sum(_scan_nonfinite(v) for v in value.values())
    if isinstance(value, list):
        return sum(_scan_nonfinite(v) for v in value)
    return 0


def analyze(args) -> dict:
    networks = load_eval(args.out, "network")
    controls = {name: load_eval(args.out, name) for name in FROZEN_CONTROLS}
    baselines = load_baselines(args.out)

    def network_stat(seed, condition, opponent):
        return summarize(networks.get((seed, condition, opponent), []))

    def comparison(opponent, conditions):
        pairs = []
        for condition in conditions:
            for seed in args.seeds:
                base = baselines.get((condition, seed))
                if base is None:
                    continue
                pairs.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "a": network_stat(seed, condition, opponent),
                        "b": g.selected_eval(base, opponent),
                    }
                )
        return g.paired_analysis(pairs)

    primary = comparison("snapshot", args.conditions)
    mirror_only = comparison("snapshot", [c for c in args.conditions if c in MIRRORS])
    vs_random = comparison("random", args.conditions)

    # Absolute strength: every network game vs the snapshot, pooled.
    all_snapshot = [
        r for (s, c, o), games in networks.items() if o == "snapshot" for r in games
    ]
    absolute = summarize(all_snapshot)
    per_seed = {
        str(seed): summarize(
            [
                r
                for (s, c, o), games in networks.items()
                if o == "snapshot" and s == seed
                for r in games
            ]
        )
        for seed in args.seeds
    }
    per_condition = {
        condition: {
            "network": summarize(
                [
                    r
                    for (s, c, o), games in networks.items()
                    if o == "snapshot" and c == condition
                    for r in games
                ]
            ),
            "baseline": _stat(
                sum(
                    g.selected_eval(b, "snapshot")["wins"]
                    for (c, _), b in baselines.items()
                    if c == condition
                ),
                sum(
                    g.selected_eval(b, "snapshot")["games"]
                    for (c, _), b in baselines.items()
                    if c == condition
                ),
            ),
        }
        for condition in args.conditions
    }
    frozen = {
        name: {
            opponent: summarize(
                [
                    r
                    for (s, c, o), games in cells.items()
                    if o == opponent
                    for r in games
                ]
            )
            for opponent in EVAL_OPPONENTS
        }
        for name, cells in controls.items()
    }

    # Search subset: ISMCTS (the teacher) and the guided searches.
    search = {}
    for policy in SEARCH_POLICIES:
        cells = load_eval(args.out, policy, folder="search")
        games = [r for v in cells.values() for r in v]
        if games:
            search[policy] = {"games": games, "summary": summarize(games)}
    gap = {}
    if "ismcts" in search:
        teacher_games = search["ismcts"]["games"]
        for seed in args.seeds:
            net_games = [
                r
                for (s, c, o), v in networks.items()
                if s == seed and o == "snapshot"
                for r in v
            ]
            gap[str(seed)] = game_paired(net_games, teacher_games)
    stage2 = {}
    if "ismcts" in search:
        for policy in ("guided_iter", "guided_time"):
            if policy in search:
                stage2[policy] = game_paired(
                    search[policy]["games"], search["ismcts"]["games"]
                )
                stage2[policy]["seconds_per_search"] = search[policy]["summary"][
                    "stats"
                ].get("seconds_per_search")
        if stage2:
            stage2["ismcts_seconds_per_search"] = search["ismcts"]["summary"][
                "stats"
            ].get("seconds_per_search")
            stage2["calibration"] = (
                json.loads((args.out / "search" / "calibration.json").read_text())
                if (args.out / "search" / "calibration.json").exists()
                else None
            )

    # Costs per game (wall time of the whole game, both seats' policies).
    cost = {
        "network": absolute["seconds_per_game"],
        "linear_q_snapshot_mirror": frozen.get("snapshot_mirror", {})
        .get("snapshot", {})
        .get("seconds_per_game"),
        "random_policy": frozen.get("random_policy", {})
        .get("snapshot", {})
        .get("seconds_per_game"),
        **{f"{p}_subset": search[p]["summary"]["seconds_per_game"] for p in search},
    }
    network_calls = Counter()
    for r in all_snapshot:
        network_calls.update(r.get("stats") or {})
    cost["network_calls_per_game"] = network_calls["network_calls"] / max(
        1, len(all_snapshot)
    )

    # Safety.
    data_records = load_data_records(args)
    eval_games = [
        r for cells in (networks, *controls.values()) for v in cells.values() for r in v
    ]
    search_games = [r for p in search.values() for r in p["games"]]
    searches = Counter()
    for r in search_games:
        searches.update(r.get("stats") or {})
    data_search = Counter()
    for r in data_records:
        for stats in r["search"].values():
            data_search.update(stats)
    manifest_path = dataset_path(args.out).with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    baseline_issues = {
        "jobs": len(baselines),
        "expected_jobs": len(args.conditions) * len(args.seeds),
        "crashes": sum(b.get("aborted_crash_games", 0) for b in baselines.values()),
        "overflows": sum(
            b.get("aborted_overflow_games", 0) for b in baselines.values()
        ),
        "remedy_aborted": sum(
            b.get("remedy_aborted_games", 0) for b in baselines.values()
        ),
        "train_draws": sum(b.get("train_draws", 0) for b in baselines.values()),
        "selected_draws": sum(
            g.selected_eval(b, o).get("draws", 0)
            for b in baselines.values()
            for o in EVAL_OPPONENTS
        ),
        "selected_truncated": sum(
            g.selected_eval(b, o).get("truncated", 0)
            for b in baselines.values()
            for o in EVAL_OPPONENTS
        ),
        "nonfinite": sum(
            _scan_nonfinite(b.get("weights_avg", {})) for b in baselines.values()
        ),
    }
    safety = {
        "data_games": len(data_records),
        "data_aborted": sum(r["aborted"] for r in data_records),
        "data_engine_crashes": sum(r.get("engine_crashes", 0) for r in data_records),
        "data_searches": data_search["searches"],
        "data_verified_searches": data_search["verified_searches"],
        "data_contamination": data_search["contamination"],
        "data_known_opponent_cards_kept": data_search["known_opponent_cards_kept"],
        "record_replays_failed": (
            len(manifest.get("record_replays_failed", {})) if manifest else None
        ),
        "eval_games": len(eval_games),
        "eval_aborted": sum(r["aborted"] for r in eval_games),
        "eval_draws": sum(r["draw"] for r in eval_games),
        "eval_truncated": sum(r["truncated"] for r in eval_games),
        "search_games": len(search_games),
        "search_aborted": sum(r["aborted"] for r in search_games),
        "search_draws": sum(r["draw"] for r in search_games),
        "search_truncated": sum(r["truncated"] for r in search_games),
        "search_searches": searches["searches"],
        "search_verified": searches["verified_searches"],
        "search_contamination": searches["contamination"],
        "baselines": baseline_issues,
    }
    expected_network_games = (
        len(args.seeds)
        * len(args.conditions)
        * 2
        * args.opponent_seeds
        * (args.snapshot_games_per_order + args.random_games_per_order)
    )
    network_games = sum(len(v) for v in networks.values())
    safety["network_games"] = network_games
    safety["expected_network_games"] = expected_network_games
    safety_ok = (
        safety["data_aborted"] == 0
        and safety["data_verified_searches"] == safety["data_searches"]
        and safety["data_contamination"] == 0
        and safety["data_known_opponent_cards_kept"] == 0
        and safety["record_replays_failed"] == 0
        and network_games == expected_network_games
        and safety["eval_aborted"] == 0
        and safety["eval_draws"] == 0
        and safety["eval_truncated"] == 0
        and safety["search_aborted"] == 0
        and safety["search_verified"] == safety["search_searches"]
        and safety["search_contamination"] == 0
        and baseline_issues["jobs"] == baseline_issues["expected_jobs"]
        and all(
            baseline_issues[k] == 0
            for k in (
                "crashes",
                "overflows",
                "remedy_aborted",
                "train_draws",
                "selected_draws",
                "selected_truncated",
                "nonfinite",
            )
        )
    )
    safety["pass"] = bool(safety_ok)
    evidence = replay_evidence(args.out)
    verdict = gate(primary, safety_ok, evidence["pass"])
    sidecars = {}
    for seed in args.seeds:
        path = network_path(args.out, seed).with_suffix(".json")
        if path.exists():
            side = json.loads(path.read_text())
            sidecars[str(seed)] = {
                "weights_sha256": side["weights_sha256"],
                "parameters": side["parameters"],
                "best": side["training"]["best"],
                "best_epoch": side["training"]["best_epoch"],
                "device": side["training"]["device"],
                "seconds": side["training"]["seconds"],
            }
    analysis = {
        "track": TRACK,
        "sub_decisions": sub_decisions_record(SUB_DECISIONS),
        "primary": primary,
        "gate": verdict,
        "secondary": {
            "absolute_vs_snapshot": absolute,
            "absolute_per_seed": per_seed,
            "mirror_only": mirror_only,
            "vs_random": vs_random,
            "per_condition": per_condition,
            "frozen_controls": frozen,
            "gap_to_teacher": gap,
            "teacher_subset": search.get("ismcts", {}).get("summary"),
        },
        "stage2": stage2,
        "search_summaries": {p: v["summary"] for p, v in search.items()},
        "cost_seconds_per_game": cost,
        "safety": safety,
        "replay": evidence,
        "dataset": {
            k: manifest.get(k)
            for k in (
                "sha256",
                "decisions",
                "games",
                "by_kind",
                "by_condition",
                "decisions_by_kind",
                "sources",
            )
        },
        "networks": sidecars,
        "commit": args.commit,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    (args.out / "analysis.json").write_text(json.dumps(analysis, indent=1))
    return analysis


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_parser() -> ArgumentParser:
    p = ArgumentParser("Search distillation (Expert Iteration), issue #122")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
    p.add_argument("--snapshot", type=Path, default=g.DEFAULT_SNAPSHOT)
    p.add_argument("--init", type=Path, default=g.DEFAULT_INIT)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument(
        "--data-blocks", type=int, nargs="+", default=PROTOCOL["data_blocks"]
    )
    p.add_argument(
        "--selfplay-games",
        type=int,
        nargs="+",
        default=PROTOCOL["selfplay_games"],
        help="per condition: one count per data block, or one for all",
    )
    p.add_argument(
        "--snapshot-games",
        type=int,
        nargs="+",
        default=PROTOCOL["snapshot_games"],
        help="per condition: one count per data block, or one for all",
    )
    p.add_argument("--iterations", type=int, default=d.TEACHER["iterations"])
    p.add_argument("--exploration", type=float, default=d.TEACHER["exploration"])
    p.add_argument("--max-sim-steps", type=int, default=d.TEACHER["max_sim_steps"])
    p.add_argument("--opponent-seeds", type=int, default=PROTOCOL["opponent_seeds"])
    p.add_argument(
        "--snapshot-games-per-order",
        type=int,
        default=PROTOCOL["snapshot_games_per_order"],
    )
    p.add_argument(
        "--random-games-per-order", type=int, default=PROTOCOL["random_games_per_order"]
    )
    p.add_argument(
        "--search-games-per-order", type=int, default=PROTOCOL["search_games_per_order"]
    )
    p.add_argument(
        "--search-parts",
        nargs="+",
        default=["ismcts", "stage2"],
        choices=("ismcts", "stage2"),
        help="the search stage's parts: the teacher subset, and Stage 2 "
        "(calibration plus the guided searches)",
    )
    p.add_argument("--baseline-games", type=int, default=PROTOCOL["baseline_games"])
    p.add_argument(
        "--baseline-check-games", type=int, default=PROTOCOL["baseline_check_games"]
    )
    p.add_argument("--replay-data-per-block", type=int, default=1)
    p.add_argument("--workers", type=int, default=12)
    return p


def check_settings(args) -> None:
    """Reject settings the protocol did not register."""
    if SUB_DECISIONS != "heuristic":
        raise ValueError(
            "the distillation protocol is registered for heuristic sub-decisions"
        )
    for counts in (args.selfplay_games, args.snapshot_games):
        if len(counts) not in (1, len(args.data_blocks)):
            raise ValueError("give one game count per data block, or one for all")
        if max(counts) >= d.KIND_STRIDE or min(counts) < 0:
            raise ValueError("data game counts must fit the seed layout")
    if len(set(args.data_blocks)) != len(args.data_blocks):
        raise ValueError("duplicate data block")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    check_settings(args)
    args.out.mkdir(parents=True, exist_ok=True)
    snapshot_w, snapshot_provenance = g.load_snapshot(
        args.snapshot, "weights_avg", arm=g.SNAPSHOT_ARM
    )
    args.commit = g._git_commit()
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
        "spec": {
            "track": TRACK,
            "protocol": PROTOCOL,
            "training": TRAINING,
            "sub_decisions": sub_decisions_record(SUB_DECISIONS),
            "snapshot": snapshot_provenance,
            "holdout_space": FINAL_SPACE,
            "data_space": d.DISTILL_SPACE,
            "game_seed": "FINAL_SPACE + opp*1_000_003 + g (phase2g.greedy_eval_g)",
            "data_game_seed": "DISTILL_SPACE + block*1e6 + condition*1e5 + kind*5e4 + k",
        },
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    meta["runs"].append(run)
    meta_path.write_text(json.dumps(meta, indent=1))
    if "data" in args.stages:
        run_data(args, snapshot_w)
    if "encode" in args.stages:
        run_encode(args)
    if "train" in args.stages:
        run_train(args)
    if "baselines" in args.stages:
        from . import phase_td as td

        td.main(baseline_argv(args))
    if "eval" in args.stages:
        run_eval(args, snapshot_w)
    if "search" in args.stages:
        run_search(args, snapshot_w)
    if "replay" in args.stages:
        run_replay(args, snapshot_w)
    if "analyze" in args.stages:
        analysis = analyze(args)
        print(
            json.dumps(
                {"primary": analysis["primary"], "gate": analysis["gate"]}, indent=1
            ),
            flush=True,
        )
    run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta_path.write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
