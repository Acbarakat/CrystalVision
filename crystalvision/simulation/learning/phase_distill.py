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

import json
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
    "selfplay_games": 32,  # per condition and block
    "snapshot_games": 32,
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


def data_tasks(args) -> list[dict]:
    tasks = []
    for block in args.data_blocks:
        tasks.extend(
            d.tasks_for(
                block,
                {"selfplay": args.selfplay_games, "vs_snapshot": args.snapshot_games},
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
    p.add_argument("--data-blocks", type=int, nargs="+", default=PROTOCOL["data_blocks"])
    p.add_argument("--selfplay-games", type=int, default=PROTOCOL["selfplay_games"])
    p.add_argument("--snapshot-games", type=int, default=PROTOCOL["snapshot_games"])
    p.add_argument("--iterations", type=int, default=d.TEACHER["iterations"])
    p.add_argument("--exploration", type=float, default=d.TEACHER["exploration"])
    p.add_argument("--max-sim-steps", type=int, default=d.TEACHER["max_sim_steps"])
    p.add_argument("--workers", type=int, default=12)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    snapshot_w, snapshot_provenance = g.load_snapshot(
        args.snapshot, "weights_avg", arm=g.SNAPSHOT_ARM
    )
    args.commit = g._git_commit()
    meta_path = args.out / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"runs": []}
    run = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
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
    meta_path.write_text(json.dumps(meta, indent=1))
    if "data" in args.stages:
        run_data(args, snapshot_w)
    run["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    meta_path.write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
