"""Pre-registered A/B of the heuristic sub-decisions (issue #119, Stage A).

Protocol: ``docs/phase-subdecisions-protocol.md`` (this module's constants are
that document). Both seats play the same policy; seat A gets a sub-decision
arm, seat B keeps the harness defaults; every arm of a cell plays the same
paired schedule (game seed, decks, first player, policy seeds)::

    PYTHONHASHSEED=0 python -m crystalvision.simulation.learning.phase_subdecisions \\
        --out runs/subdecisions --workers 12
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import extended as ext
from . import phase2g as g
from .harness import wilson

CONDITIONS = ("starter_mix", "random_opus1", "same_FFVII", "same_FFX", "same_FFXIII")
POLICIES = ("random", "snapshot")
# arm -> ``SUB_DECISION_SPECS`` key for seat A (None: the harness defaults).
ARMS = {
    "control": None,
    "targets": "heuristic-targets",
    "payments": "heuristic-payments",
    "both": "heuristic",
}
SPACES = {"random": 94_000_000, "snapshot": 95_000_000}
CONDITION_STRIDE = 100_000
GAMES = 1000
SNAPSHOT = Path(__file__).parent / "weights" / "phase1_cards_random_opus1_select.json"
MIN_EFFECT = 0.05
MIN_POSITIVE_CONDITIONS = 4
PROTOCOL = {
    "conditions": list(CONDITIONS),
    "policies": list(POLICIES),
    "arms": ARMS,
    "spaces": SPACES,
    "condition_stride": CONDITION_STRIDE,
    "games_per_cell": GAMES,
    "snapshot": SNAPSHOT.name,
    "min_effect": MIN_EFFECT,
    "min_positive_conditions": MIN_POSITIVE_CONDITIONS,
}


def schedule(policy: str, condition: str, index: int) -> dict:
    """The paired schedule of game ``index``: identical in every arm."""
    seed = SPACES[policy] + CONDITIONS.index(condition) * CONDITION_STRIDE + index
    return {
        "seed": seed,
        "seat_a": index % 2,
        "first_player": (index // 2) % 2,
        "deck_index": index // 2,
    }


def play_cell(task: dict) -> dict:
    """All games of one (policy, condition, arm) cell, in schedule order."""
    policy, condition, arm = task["policy"], task["condition"], task["arm"]
    snapshot = None
    if policy == "snapshot":
        snapshot, _ = g.load_snapshot(SNAPSHOT, "weights_avg", arm=g.SNAPSHOT_ARM)
    spec_key = ARMS[arm]
    games = []
    for index in range(task["start"], task["stop"]):
        plan = schedule(policy, condition, index)
        decks, pair, label = ext.game_decks(condition, plan["seed"], plan["deck_index"])
        policies = [
            g.make_opponent(policy, plan["seed"] * 2 + s, snapshot) for s in (0, 1)
        ]
        sub = None if spec_key is None else {plan["seat_a"]: spec_key}
        result = ext.play_game(
            decks,
            pair,
            policies,
            seed=plan["seed"],
            first_player=plan["first_player"],
            label=label,
            sub_decisions=sub,
        )
        if result is None:
            games.append({"index": index, "aborted": True})
            continue
        games.append(
            {
                "index": index,
                "aborted": False,
                "won": result.winner == plan["seat_a"],
                "draw": result.draw,
                "truncated": result.truncated,
                "steps": result.steps,
            }
        )
    return {**task, "games": games}


def _tasks(policies, conditions, arms, games, chunk):
    for policy in policies:
        for condition in conditions:
            for arm in arms:
                for start in range(0, games, chunk):
                    yield {
                        "policy": policy,
                        "condition": condition,
                        "arm": arm,
                        "start": start,
                        "stop": min(games, start + chunk),
                    }


def run(
    out: Path,
    workers: int,
    games: int = GAMES,
    policies=POLICIES,
    conditions=CONDITIONS,
    arms=tuple(ARMS),
    chunk: int = 125,
) -> dict:
    """Play the A/B; returns (and writes) the raw per-game cells."""
    out.mkdir(parents=True, exist_ok=True)
    cells: dict[tuple, dict[int, dict]] = {}
    tasks = list(_tasks(policies, conditions, arms, games, chunk))
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for done, part in enumerate(pool.map(play_cell, tasks), 1):
            cell = cells.setdefault(
                (part["policy"], part["condition"], part["arm"]), {}
            )
            for game in part["games"]:
                cell[game["index"]] = game
            if done % 20 == 0 or done == len(tasks):
                print(
                    f"{done}/{len(tasks)} chunks, {time.perf_counter() - start:.0f}s",
                    flush=True,
                )
    raw = {
        "protocol": PROTOCOL,
        "protocol_doc_sha256": hashlib.sha256(
            (
                Path(__file__).parents[3] / "docs" / "phase-subdecisions-protocol.md"
            ).read_bytes()
        ).hexdigest(),
        "provenance": {
            **ext._git_commit(),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        },
        "seconds": time.perf_counter() - start,
        "cells": [
            {
                "policy": p,
                "condition": c,
                "arm": a,
                "games": [cell[i] for i in sorted(cell)],
            }
            for (p, c, a), cell in sorted(cells.items())
        ],
    }
    (out / "raw.json").write_text(json.dumps(raw))
    return raw


# ---------------------------------------------------------------------------
# Analysis (pure functions over the raw cells)


def paired(arm_games, control_games):
    """Paired outcomes over games both arms completed.

    ``(n, wins_arm, wins_control, arm_only, control_only)``.
    """
    control = {game["index"]: game for game in control_games}
    n = wa = wc = b = c = 0
    for game in arm_games:
        other = control.get(game["index"])
        if game["aborted"] or other is None or other["aborted"]:
            continue
        n += 1
        wa += game["won"]
        wc += other["won"]
        b += game["won"] and not other["won"]
        c += other["won"] and not game["won"]
    return n, wa, wc, b, c


def paired_diff(n, b, c):
    """(difference, low, high): mean paired difference with a 95% normal CI."""
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = (b - c) / n
    variance = max(0.0, (b + c) / n - mean * mean)
    half = 1.959964 * math.sqrt(variance / n)
    return mean, mean - half, mean + half


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarize(raw: dict) -> dict:
    """Per-cell and pooled seat A win rates and paired effects, plus verdicts."""
    cells = {(c["policy"], c["condition"], c["arm"]): c["games"] for c in raw["cells"]}
    policies = sorted({k[0] for k in cells}, key=POLICIES.index)
    conditions = [c for c in CONDITIONS if any(k[1] == c for k in cells)]
    arms = [a for a in ARMS if any(k[2] == a for k in cells)]
    out = {"cells": {}, "pooled": {}, "verdict": {}}
    for policy in policies:
        for arm in arms:
            totals = [0, 0, 0, 0, 0]
            positive = 0
            for condition in conditions:
                games = cells[(policy, condition, arm)]
                done = [game for game in games if not game["aborted"]]
                wins = sum(game["won"] for game in done)
                n, wa, wc, b, c = paired(games, cells[(policy, condition, "control")])
                diff = paired_diff(n, b, c)
                out["cells"][f"{policy}/{condition}/{arm}"] = {
                    "games": len(done),
                    "aborted": len(games) - len(done),
                    "wins": wins,
                    "win_rate": wilson(wins, len(done)),
                    "paired_n": n,
                    "diff_vs_control": diff,
                    "arm_only": b,
                    "control_only": c,
                    "mcnemar_p": mcnemar_p(b, c),
                }
                positive += arm != "control" and diff[0] > 0
                totals = [x + y for x, y in zip(totals, (n, wa, wc, b, c))]
            n, wa, wc, b, c = totals
            out["pooled"][f"{policy}/{arm}"] = {
                "paired_n": n,
                "wins": wa,
                "win_rate": wilson(wa, n),
                "diff_vs_control": paired_diff(n, b, c),
                "positive_conditions": positive,
            }
    for policy in policies:
        both = out["pooled"].get(f"{policy}/both")
        targets = out["pooled"].get(f"{policy}/targets")
        control = out["pooled"].get(f"{policy}/control")
        if not (both and targets and control):
            continue
        out["verdict"][policy] = {
            "both_effect_at_least_0.05_and_ci_above_0": both["diff_vs_control"][0]
            >= MIN_EFFECT
            and both["diff_vs_control"][1] > 0,
            "targets_ci_above_0": targets["diff_vs_control"][1] > 0,
            "both_positive_in_4_of_5_conditions": both["positive_conditions"]
            >= MIN_POSITIVE_CONDITIONS,
            "control_ci_contains_half": control["win_rate"][1]
            <= 0.5
            <= control["win_rate"][2],
        }
        out["verdict"][policy]["reproduced"] = all(out["verdict"][policy].values())
    return out


def markdown(summary: dict) -> str:
    """Result tables for ``docs/phase-subdecisions-results.md``."""

    def rate(triple):
        return f"{triple[0]:.3f} [{triple[1]:.3f}, {triple[2]:.3f}]"

    def diff(triple):
        return f"{triple[0]:+.3f} [{triple[1]:+.3f}, {triple[2]:+.3f}]"

    lines = []
    arms = [a for a in ARMS if any(k.endswith("/" + a) for k in summary["pooled"])]
    for policy in sorted(
        {k.split("/")[0] for k in summary["pooled"]}, key=POLICIES.index
    ):
        lines += [
            f"### {policy}",
            "",
            "Seat A win rate (Wilson 95% CI); paired difference vs control (95% CI).",
            "",
        ]
        lines += [
            "| Condition | " + " | ".join(arms) + " |",
            "| --- |" + " --- |" * len(arms),
        ]
        for condition in CONDITIONS:
            cells = []
            for arm in arms:
                cell = summary["cells"].get(f"{policy}/{condition}/{arm}")
                if cell is None:
                    cells.append("-")
                elif arm == "control":
                    cells.append(rate(cell["win_rate"]))
                else:
                    cells.append(
                        f"{rate(cell['win_rate'])}<br>{diff(cell['diff_vs_control'])}"
                    )
            lines.append(f"| {condition} | " + " | ".join(cells) + " |")
        pooled = []
        for arm in arms:
            cell = summary["pooled"][f"{policy}/{arm}"]
            pooled.append(
                rate(cell["win_rate"])
                if arm == "control"
                else f"**{rate(cell['win_rate'])}**<br>{diff(cell['diff_vs_control'])}"
            )
        lines += ["| **pooled** | " + " | ".join(pooled) + " |", ""]
    lines += [
        "### Verdict",
        "",
        "| Policy | Criterion | Result |",
        "| --- | --- | --- |",
    ]
    for policy, checks in summary["verdict"].items():
        for name, ok in checks.items():
            lines.append(f"| {policy} | {name} | {'yes' if ok else 'NO'} |")
    return "\n".join(lines) + "\n"


def build_parser() -> ArgumentParser:
    p = ArgumentParser("Pre-registered sub-decision A/B (#119)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--games", type=int, default=GAMES)
    p.add_argument(
        "--analyze-only", action="store_true", help="re-summarize OUT/raw.json"
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.analyze_only:
        raw = json.loads((args.out / "raw.json").read_text())
    else:
        if os.environ.get("PYTHONHASHSEED") != "0":
            raise SystemExit("run with PYTHONHASHSEED=0 (see the protocol)")
        raw = run(args.out, args.workers, args.games)
    summary = summarize(raw)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    (args.out / "summary.md").write_text(markdown(summary))
    print(markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
