"""The rerun of ISMCTS v2 (issue #121) on the faster engine (#128).

    PYTHONPATH=. SDL_VIDEODRIVER=dummy PYTHONHASHSEED=0 \\
        python -m crystalvision.simulation.learning.phase_ismcts_v2_rerun \\
        --out runs/protocol

The protocol is pre-registered in ``docs/phase-ismcts-v2-rerun-protocol.md``.
Arms, settings, claims, gate and analysis are those of
:mod:`phase_ismcts_v2`; only its :class:`~phase_ismcts_v2.Registration`
differs: fresh job seeds, fresh pilot games and equal-time iteration counts
calibrated again on this engine.

``ladder-check`` replays the first cached game of every ladder cell and
compares the outcome and the search counts with the record: before the ladder
rows (do the cached games still replay on this engine?) and after them (are the
new rows deterministic?).

    python -m crystalvision.simulation.learning.phase_ismcts_v2_rerun \\
        ladder-check --cache runs/ladder/cache --out check.json
"""

from __future__ import annotations

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

from ..engine import compiled
from . import extended as ext
from . import ladder
from . import phase2g as g
from . import phase_ismcts_v2 as pv2
from .pool import game_pool

SEEDS = (37, 38, 39)
PILOT_OFFSET = 200_000  # pilot games 530,200,000+ and 530,300,000+
# Fixed by the calibration of protocol section 5, before any rerun game.
TIME_ITERATIONS: dict = {"A2_time": None, "A3_time": None}
REGISTRATION = pv2.Registration(SEEDS, TIME_ITERATIONS, PILOT_OFFSET)

# The ladder rows of #121: the #122 held-out table's players and the three
# ISMCTS v2 players (results document of #121, section 7).
LADDER_BLOCK = "heldout"
LADDER_NEW = ("ismcts50_v2_a1", "ismcts50_v2_a2", "ismcts50_v2_a3")
LADDER_PLAYERS = (
    "random",
    "bd_init",
    "snapshot_det",
    "snapshot_heur",
    "ismcts10",
    "ismcts25",
    "ismcts50",
    "ismcts50_heur",
    "network_heur",
    "network3_heur",
    "network3_it2_heur",
    "guided50_heur",
    *LADDER_NEW,
)

# What a replay of a cached ladder game must repeat. Seconds, the commit and
# the hash seed may differ.
LADDER_FIELDS = (
    "index",
    "seed",
    "a_seat",
    "first_player",
    "label",
    "aborted",
    "a_won",
    "b_won",
    "draw",
    "truncated",
    "steps",
    "turns",
    "sub_decisions",
)


def _outcome(record: dict) -> dict:
    out = {f: record.get(f) for f in LADDER_FIELDS}
    for name in ("a_search", "b_search"):
        if name in record:
            out[name] = {k: v for k, v in record[name].items() if k != "search_seconds"}
    return out


def ladder_picks(cache, players, conditions, only=()) -> list[tuple]:
    """``(a, b, condition, record)``: the lowest cached game of every cell
    (with ``only``: of the cells with one of those players)."""
    picks = []
    for a, b in ladder.pairing_list(players):
        if only and a.id not in only and b.id not in only:
            continue
        for condition in conditions:
            records = cache.load(a, b, condition, LADDER_BLOCK)
            if records:
                picks.append((a, b, condition, records[min(records)]))
    return picks


def _replay_cell(a, b, condition, record) -> dict:
    again = ladder.play_one(a, b, condition, LADDER_BLOCK, record["index"])
    recorded, replayed = _outcome(record), _outcome(again)
    return {
        "a": a.key,
        "b": b.key,
        "condition": condition,
        "index": record["index"],
        "recorded_commit": record.get("commit"),
        "match": recorded == replayed,
        "differs": {
            k: [recorded.get(k), replayed.get(k)]
            for k in {*recorded, *replayed}
            if recorded.get(k) != replayed.get(k)
        },
    }


def ladder_check(
    cache_dir: Path, players, conditions, only=(), workers: int = 12
) -> dict:
    cache = ladder.Cache(cache_dir)
    picks = ladder_picks(cache, players, conditions, only)
    preload = ladder._preloads([{"a": a, "b": b} for a, b, _c, _r in picks])
    with game_pool(workers, preload=preload) as pool:
        futures = [pool.submit(_replay_cell, *pick) for pick in picks]
        games = [f.result() for f in futures]
    return {
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "commit": g._git_commit(),
        "compiled_engine": compiled.active(),
        "checked": len(games),
        "matched": sum(c["match"] for c in games),
        "all_match": bool(games) and all(c["match"] for c in games),
        "games": games,
    }


def ladder_check_main(argv) -> int:
    p = ArgumentParser("replay cached ladder games")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--players", nargs="+", default=list(LADDER_PLAYERS))
    p.add_argument("--conditions", nargs="+", default=list(ladder.CONDITIONS))
    p.add_argument(
        "--new-only",
        action="store_true",
        help="only the cells with an ISMCTS v2 player",
    )
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args(argv)
    ext._setup()
    result = ladder_check(
        args.cache,
        ladder.resolve_players(args.players),
        args.conditions,
        LADDER_NEW if args.new_only else (),
        args.workers,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(
        f"ladder-check PYTHONHASHSEED={result['pythonhashseed']}: "
        f"{result['matched']}/{result['checked']} matched",
        flush=True,
    )
    return 0 if result["all_match"] else 1


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "ladder-check":
        return ladder_check_main(argv[1:])
    return pv2.main(argv, REGISTRATION)


if __name__ == "__main__":
    raise SystemExit(main())
