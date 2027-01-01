"""Phase 2 Option G: stronger opponent / frozen snapshot self-play.

    PYTHONPATH=. SDL_VIDEODRIVER=dummy PYTHONHASHSEED=0 \
        python -m crystalvision.simulation.learning.phase2g \
        --out /tmp/opencode/phase2g-runs/protocol500

The protocol is pre-registered in ``docs/phase2-g-protocol.md`` (written
before any run): BD learner settings, ``checkpoint_select`` on,
``checkpoint_ema`` absent, ``reveal=forget``, fresh seeds 13-15, the five
verified conditions, and the ``cards``/``base21`` arms. Each cell trains
against either ``RandomPolicy`` (fresh paired baseline) or a frozen
snapshot of the committed checkpoint-selected Phase 1 ``cards`` policy
(``weights/phase1_cards_random_opus1_select.json``, ``weights_avg``).

The snapshot opponent is a fresh frozen greedy agent per game, seeded
exactly like the ``RandomPolicy`` it replaces, so G and baseline cells
share game seeds, decks, seats, and first player. Delivered policies are
checkpoint-selected ``w_avg`` weights, scored held-out against the
snapshot (primary) and against random (secondary).
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from array import array
from argparse import ArgumentParser, BooleanOptionalAction
from concurrent.futures import as_completed
from functools import cached_property
from pathlib import Path

from .lazy import np
from .linear_q import best_indices
from .scores import scores, vector

from ..engine.sha import sha256
from . import extended as ext
from . import phase1 as p1
from .harness import sub_decisions_record, wilson
from .policies import RandomPolicy
from .pool import game_pool

CONDITIONS = p1.CONDITIONS
ARMS = p1.ARMS
TRAIN_OPPONENTS = ("snapshot", "random")
TRAIN_SPACE, CHECK_SPACE, FINAL_SPACE = p1.TRAIN_SPACE, p1.CHECK_SPACE, p1.FINAL_SPACE
DEFAULT_INIT = Path(__file__).parent / "weights" / "phase0_linear_q_select.json"
DEFAULT_SNAPSHOT = (
    Path(__file__).parent / "weights" / "phase1_cards_random_opus1_select.json"
)
INIT_VECTORS = ("weights_avg", "weights")
SNAPSHOT_ARM = "cards"

# The verified BD protocol (PR #87), fixed by docs/phase2-g-protocol.md.
PROTOCOL = {
    "alpha": 0.01,
    "avg_beta": 0.0001,
    "gamma": 0.995,
    "epsilon": 0.1,
    "alpha_decay": None,
    "weight_average": True,
    "checkpoint_select": True,
    "reveal": "forget",
}


def load_snapshot(path, vector: str = "weights_avg", arm: str = SNAPSHOT_ARM):
    """``(weights, provenance)`` of a committed checkpoint's chosen vector."""
    weights, provenance = load_weights(path, vector, arm)
    return np.array(weights), provenance


def load_weights(path, which: str = "weights_avg", arm: str = SNAPSHOT_ARM):
    """:func:`load_snapshot` without numpy: the weights are an ``array``.

    ``which`` is ``"weights_avg"`` (the checkpoint-selected policy the
    file scored with) or ``"weights"`` (raw ``w``). A file without the
    requested vector, or with a different feature schema for ``arm``,
    raises rather than falling back.
    """
    if which not in INIT_VECTORS:
        raise ValueError(f"vector must be one of {INIT_VECTORS}")
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    names = p1.AGENTS[arm].feature_names()
    if tuple(data.get("features", ())) != tuple(names):
        raise ValueError(f"{path} does not use the {arm} feature schema")
    named = data.get(which)
    if named is None:
        raise ValueError(f"{path} has no {which!r} vector to snapshot")
    weights = vector(named[n] for n in names)
    if not all(map(math.isfinite, weights)):
        raise ValueError(f"{path} {which!r} contains non-finite weights")
    provenance = {
        "path": str(path),
        "vector": which,
        "arm": arm,
        "sha256": sha256(raw).hexdigest(),
        "source": data.get("source"),
        "condition": data.get("condition"),
        "seed": data.get("seed"),
        "commit": data.get("commit"),
        "checkpoint": data.get("checkpoint"),
        "after_games": data.get("after_games"),
        "selection_win_rate": data.get("selection_win_rate"),
        "scored_with": data.get("scored_with"),
        "reveal": data.get("reveal"),
    }
    fe = data.get("final_eval") or {}
    if fe:
        provenance["final_eval"] = {
            k: fe.get(k) for k in ("games", "wins", "win_rate", "ci95")
        }
    return weights, provenance


class FrozenSnapshotPolicy:
    """A frozen greedy checkpoint policy used as an opponent.

    It plays what :func:`phase1.frozen` does with the same weights and seed, which is
    what ``agent`` is, but does not need numpy (``scores.py``). It has a copy of
    ``weights`` and ignores outcomes, so no game can train or mutate it. A fresh
    instance per game gives a fresh tie-break RNG, mirroring
    ``RandomPolicy(game_seed)`` and :func:`phase1.frozen`.
    """

    name = "snapshot"

    def __init__(self, weights, seed=None, arm: str = SNAPSHOT_ARM) -> None:
        self._weights = array("d", weights)  # a copy
        self._seed = seed
        self._rng = random.Random(seed)
        self._rows = p1.AGENTS[arm].rows
        self.arm = arm
        self.last_q: float | None = None

    @property
    def weights(self) -> np.ndarray:
        return np.array(self._weights)

    @cached_property
    def agent(self):
        """A learner's agent with these weights, as it is before its first game."""
        return p1.frozen(self.arm, self.weights, self._seed)

    @property
    def training(self) -> bool:
        return False

    def choose_index(self, env, seat: int) -> int:
        count = env.count_actions()
        if count == 1 and not env.logged:
            self.last_q = None
            return 0
        values = scores(self._rows(env, seat), self._weights)
        if count == 1:
            self.last_q = values[0]
            return 0
        if not all(map(math.isfinite, values)):
            raise FloatingPointError(f"Non-finite Q-values: {values}")
        best = best_indices(values)
        index = best[self._rng.randrange(len(best))]
        self.last_q = values[index]
        return index

    def observe_outcome(self, *_args, **_kwargs) -> None:
        # A frozen opponent never learns from the game outcome.
        return None


def make_opponent(kind, seed, snapshot_weights=None, snapshot_arm: str = SNAPSHOT_ARM):
    """One opponent object for one game, seeded as the training schedule
    seeds its policies."""
    if kind == "random":
        return RandomPolicy(seed)
    if kind == "snapshot":
        if snapshot_weights is None:
            raise ValueError("snapshot opponent requires snapshot weights")
        return FrozenSnapshotPolicy(snapshot_weights, seed, arm=snapshot_arm)
    raise ValueError(f"opponent must be one of {TRAIN_OPPONENTS}")


def match_label(condition, label, learner_seat):
    """Learner-centric matchup label for ``by_match`` reporting."""
    if condition.startswith("same_"):
        return label
    if " v " in label:
        mine, theirs = label.split(" v ")
        sides = (mine, theirs)
    elif "/" in label:
        sides = tuple(label.split("/"))
    else:
        return label
    return f"{sides[learner_seat]} v {sides[1 - learner_seat]}"


def _stat(wins, games):
    rate, lo, hi = wilson(wins, games)
    return {"games": games, "wins": wins, "win_rate": rate, "ci95": [lo, hi]}


def greedy_eval_g(
    learner,
    condition,
    games_per_order,
    opponent_seeds,
    space,
    reveal,
    eval_opponent,
    snapshot_weights=None,
    sub_decisions=None,
):
    """Frozen ``learner`` vs ``eval_opponent``, both seat orders.

    Same seed derivation as :func:`phase1.greedy_eval` (so schedules are
    paired across opponent kinds), plus per-match reporting and the
    draws/truncated/length fields Phase 1 omits. ``sub_decisions`` (opt-in,
    issue #119/#122) is passed to ``harness.play_game``; ``None`` keeps the
    defaults every verified result used.
    """
    if reveal != "forget":
        raise ValueError("Option G is registered for reveal=forget only")
    was = learner.training
    learner.training = False
    wins = games = draws = truncated = 0
    steps, turns = [], []
    seats = {"first": [0, 0], "second": [0, 0]}
    by_opp, by_match = {}, {}
    for opp in opponent_seeds:
        for order in ("first", "second"):
            for g in range(games_per_order):
                game_seed = space + opp * 1_000_003 + g
                seat = 0 if order == "first" else 1
                policies = [None, None]
                policies[seat] = learner
                policies[1 - seat] = make_opponent(
                    eval_opponent, game_seed * 31 + opp, snapshot_weights
                )
                decks, pair, label = ext.game_decks(condition, game_seed, g)
                result = ext.play_game(
                    decks,
                    pair,
                    policies,
                    seed=game_seed,
                    reveal_mode=reveal,
                    label=label,
                    sub_decisions=sub_decisions,
                )
                if result is None:
                    continue
                won = result.winner == seat
                wins += won
                games += 1
                draws += result.draw
                truncated += result.truncated
                steps.append(result.steps)
                turns.append(result.turns)
                seats[order][0] += won
                seats[order][1] += 1
                w = by_opp.setdefault(str(opp), [0, 0])
                w[0] += won
                w[1] += 1
                m = by_match.setdefault(match_label(condition, label, seat), [0, 0])
                m[0] += won
                m[1] += 1
    learner.training = was
    out = _stat(wins, games)
    out["opponent"] = eval_opponent
    out["pass_gate"] = out["ci95"][0] > 0.5
    out["draws"] = draws
    out["truncated"] = truncated
    out["draw_rate"] = draws / max(1, games)
    out["mean_steps"] = float(np.mean(steps)) if steps else 0.0
    out["max_steps"] = max(steps, default=0)
    out["mean_turns"] = float(np.mean(turns)) if turns else 0.0
    out["max_turns"] = max(turns, default=0)
    out["avg_game_length_steps"] = out["mean_steps"]
    out["avg_game_length_turns"] = out["mean_turns"]
    out["seat_split"] = {k: _stat(*v) for k, v in seats.items()}
    out["by_opponent_seed"] = {k: _stat(*v) for k, v in sorted(by_opp.items())}
    out["by_match"] = {k: _stat(*v) for k, v in sorted(by_match.items())}
    return out


def run_schedule_g(
    learner,
    condition,
    games,
    seed,
    space,
    reveal,
    train_opponent,
    snapshot_weights=None,
    logger=None,
    tag="",
    sub_decisions=None,
):
    """Training schedule mirroring :func:`phase1.run_schedule`, with the
    opponent chosen by ``train_opponent`` (seeded identically either way).
    ``sub_decisions`` as in :func:`greedy_eval_g`."""
    if reveal != "forget":
        raise ValueError("Option G is registered for reveal=forget only")
    results = []
    for g in range(games):
        game_seed = space + seed * 100003 + g
        learner_seat = g % 2
        first = (g // 2) % 2
        policies = [None, None]
        policies[learner_seat] = learner
        policies[1 - learner_seat] = make_opponent(
            train_opponent, game_seed, snapshot_weights
        )
        decks, pair, label = ext.game_decks(condition, game_seed, g // 2)
        result = ext.play_game(
            decks,
            pair,
            policies,
            seed=game_seed,
            first_player=first,
            reveal_mode=reveal,
            logger=logger,
            game_id=f"phase2g-{condition}-{tag}-{seed}-{g}",
            label=label,
            sub_decisions=sub_decisions,
        )
        row = {
            "went_first": first == learner_seat,
            "learner_seat": learner_seat,
            "first_player": first,
            "deck": label,
            "match": match_label(condition, label, learner_seat),
            "opponent": train_opponent,
            "game_seed": game_seed,
        }
        if result is None:
            row.update(won=False, draw=False, aborted=True, steps=0, turns=0)
        else:
            row.update(
                won=result.winner == learner_seat,
                draw=result.draw,
                steps=result.steps,
                turns=result.turns,
            )
        results.append(row)
    return results


def _subtract_counts(before, after):
    """``after`` minus ``before`` for nested count dicts.

    Numeric leaves present in ``after`` are kept even when the diff is
    0, so a ``reveal=forget`` final log shows its zero known-card
    counts explicitly instead of dropping the keys.
    """
    if isinstance(after, dict):
        out = {}
        for key, value in after.items():
            prior = before.get(key, 0) if isinstance(before, dict) else 0
            sub = _subtract_counts(prior, value)
            if sub != {}:
                out[key] = sub
        return out
    return after - before


def job(condition, arm, seed, phase0_w, snapshot_w, train_opponent, args_dict):
    if train_opponent not in TRAIN_OPPONENTS:
        raise ValueError(f"train_opponent must be one of {TRAIN_OPPONENTS}")
    if args_dict.get("reveal") != "forget":
        raise ValueError("Option G is registered for reveal=forget only")
    if args_dict.get("checkpoint_ema") is not None:
        raise ValueError("checkpoint_ema is not part of Option G")
    if args_dict.get("alpha_decay") is not None:
        raise ValueError("alpha_decay is not part of Option G")
    if snapshot_w is None:
        raise ValueError("Option G jobs require the snapshot weights")

    class A:  # simple namespace that pickles via dict, as in phase1.job
        pass

    args = A()
    args.__dict__.update(args_dict)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    ext._setup()
    ext.OVERFLOWS.clear()
    ext.CRASHES.clear()
    start = time.perf_counter()
    snapshot_weights = np.asarray(snapshot_w, dtype=np.float64)
    learner = p1.make_learner(arm, seed, np.asarray(phase0_w), args)
    names = learner.feature_names()

    def named(weights):
        return {n: float(v) for n, v in zip(names, weights)}

    logger = None
    if getattr(args, "traj_dir", None) and seed == args.seeds[0]:
        from .trajectory import TrajectoryLogger

        logger = TrajectoryLogger(
            Path(args.traj_dir) / f"{condition}-{arm}-{train_opponent}",
            games_per_file=100,
        )
    reveal = args.reveal
    checkpoints = [
        {
            "after_games": 0,
            **greedy_eval_g(
                learner,
                condition,
                args.check_games,
                (0,),
                CHECK_SPACE,
                reveal,
                train_opponent,
                snapshot_weights,
            ),
        }
    ]
    snapshots = [ext._eval_weights(learner)]
    raw_snapshots = [learner.w.copy()]
    rng_states = [learner.rng.getstate()]
    train_results = []
    for b in range(0, args.games, args.block):
        chunk = run_schedule_g(
            learner,
            condition,
            min(args.block, args.games - b),
            seed,
            TRAIN_SPACE + b,
            reveal,
            train_opponent,
            snapshot_weights,
            logger=logger,
            tag=f"{arm}-{train_opponent}",
        )
        train_results.extend(chunk)
        rng_states.append(learner.rng.getstate())
        ev = greedy_eval_g(
            learner,
            condition,
            args.check_games,
            (0,),
            CHECK_SPACE,
            reveal,
            train_opponent,
            snapshot_weights,
        )
        checkpoints.append({"after_games": b + len(chunk), **ev})
        snapshots.append(ext._eval_weights(learner))
        raw_snapshots.append(learner.w.copy())
    if logger:
        logger.close()

    opp = tuple(range(args.opponent_seeds))
    per_order = args.eval_games // (2 * len(opp))

    def vs(kind):
        return greedy_eval_g(
            learner,
            condition,
            per_order,
            opp,
            FINAL_SPACE,
            reveal,
            kind,
            snapshot_weights,
        )

    # Per-card / reveal counts for the last policy's final evals only:
    # diff the learner's cumulative logs around the two final evals.
    card_before = copy.deepcopy(getattr(learner, "card_log", {}))
    reveal_before = copy.deepcopy(getattr(learner, "reveal_log", {}))
    final_train = vs(train_opponent)
    final_snapshot = final_train if train_opponent == "snapshot" else vs("snapshot")
    final_random = final_train if train_opponent == "random" else vs("random")
    card_log_final = _subtract_counts(card_before, getattr(learner, "card_log", {}))
    reveal_log_final = _subtract_counts(
        reveal_before, getattr(learner, "reveal_log", {})
    )

    stem = Path(args.out) / f"{condition}-{arm}-{train_opponent}-seed{seed}"
    provenance = {
        "phase": 2,
        "option": "G",
        "arm": arm,
        "condition": condition,
        "seed": seed,
        "reveal": reveal,
        "train_opponent": train_opponent,
        "games": args.games,
        "init": args.init_provenance,
        "snapshot": args.snapshot_provenance,
        "commit": args.commit,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    weights_path = stem.with_name(stem.name + ".weights.json")
    p1.save_weights(
        learner,
        weights_path,
        **provenance,
        checkpoint="final",
        after_games=args.games,
        scored_with="weights_avg",
        final_eval=final_train,
        final_eval_vs_snapshot=final_snapshot,
        final_eval_vs_random=final_random,
    )
    done = [r for r in train_results if not r.get("aborted")]
    after100 = [c["win_rate"] for c in checkpoints if c["after_games"] >= 100]
    result = {
        "condition": condition,
        "arm": arm,
        "seed": seed,
        "train_opponent": train_opponent,
        "opponent": train_opponent,
        "reveal": reveal,
        "init": args.init_provenance,
        "snapshot": args.snapshot_provenance,
        "commit": args.commit,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "eval_spec": args.eval_spec,
        "seconds": time.perf_counter() - start,
        "train_blocks": ext.blocks(train_results, args.block),
        "train_win_rate": wilson(sum(r["won"] for r in done), len(done)),
        "train_draws": sum(r["draw"] for r in done),
        "train_avg_steps": float(np.mean([r["steps"] for r in done])) if done else 0,
        "train_seat": {
            k: wilson(
                sum(r["won"] for r in done if r["went_first"] == f),
                sum(1 for r in done if r["went_first"] == f),
            )
            for k, f in (("went_first", True), ("went_second", False))
        },
        "checkpoints": [
            {
                "after_games": c["after_games"],
                "win_rate": c["win_rate"],
                "ci95": c["ci95"],
                "games": c["games"],
                "wins": c["wins"],
                "draws": c["draws"],
                "truncated": c["truncated"],
                "draw_rate": c["draw_rate"],
                "mean_steps": c["mean_steps"],
                "max_steps": c["max_steps"],
                "mean_turns": c["mean_turns"],
                "max_turns": c["max_turns"],
                "opponent": c["opponent"],
                "eval_weights": named(w),
                "weights": named(raw),
            }
            for c, w, raw in zip(checkpoints, snapshots, raw_snapshots)
        ],
        "convergence": {
            "checkpoint_min_after_100": min(after100) if after100 else None,
            "checkpoint_mean_after_300": (
                float(
                    np.mean(
                        [c["win_rate"] for c in checkpoints if c["after_games"] >= 300]
                    )
                )
                if any(c["after_games"] >= 300 for c in checkpoints)
                else None
            ),
            "checkpoint_dips_le_030_after_100": sum(1 for v in after100 if v <= 0.30),
            "train_opponent": train_opponent,
        },
        "final_eval": final_train,
        "final_eval_vs_snapshot": final_snapshot,
        "final_eval_vs_random": final_random,
        "aborted_overflow_games": len(ext.OVERFLOWS),
        "overflows": ext.OVERFLOWS[:10],
        "aborted_crash_games": len(ext.CRASHES),
        "crashes": ext.CRASHES[:10],
        "weights": learner.weights_dict(),
        "weights_avg": learner.weights_avg_dict(),
        "weights_file": str(weights_path),
        "card_log": getattr(learner, "card_log", {}),
        "card_log_final": card_log_final,
        "reveal_log": getattr(learner, "reveal_log", {}),
        "reveal_log_final": reveal_log_final,
        "trajectories": [str(p) for p in logger.paths] if logger else [],
    }
    if len(snapshots) < 2 or not args.checkpoint_select:
        return result
    remedy_start = time.perf_counter()
    aborted_before = len(ext.OVERFLOWS) + len(ext.CRASHES)
    remedies = ext.checkpoint_remedies(
        checkpoints,
        snapshots,
        check_eval=lambda w: greedy_eval_g(
            p1.frozen(arm, w, seed),
            condition,
            args.check_games,
            (0,),
            CHECK_SPACE,
            reveal,
            train_opponent,
            snapshot_weights,
        ),
        holdout_eval=lambda w: greedy_eval_g(
            p1.frozen(arm, w, seed),
            condition,
            per_order,
            opp,
            FINAL_SPACE,
            reveal,
            "snapshot",
            snapshot_weights,
        ),
        select=True,
        ema_rate=None,
        named=named,
        rng_states=rng_states,
        raw_snapshots=raw_snapshots,
        holdout_seed=seed,
    )
    sel = remedies["checkpoint_select"]
    k = sel["checkpoint_index"]
    sel_vs_random = greedy_eval_g(
        p1.frozen(arm, snapshots[k], seed),
        condition,
        per_order,
        opp,
        FINAL_SPACE,
        reveal,
        "random",
        snapshot_weights,
    )
    sel["holdout_opponent"] = "snapshot"
    sel["selection_opponent"] = train_opponent
    sel["train_opponent"] = train_opponent
    sel["final_eval_vs_snapshot"] = sel["final_eval"]
    sel["final_eval_vs_random"] = sel_vs_random
    path = stem.with_name(stem.name + ".select.weights.json")
    p1.save_weights(
        p1.snapshot(arm, learner, raw_snapshots[k], snapshots[k]),
        path,
        **provenance,
        checkpoint="select",
        after_games=sel["after_games"],
        selection_win_rate=sel["selection_win_rate"],
        selection_opponent=train_opponent,
        scored_with="weights_avg",
        final_eval=sel["final_eval"],
        final_eval_vs_snapshot=sel["final_eval"],
        final_eval_vs_random=sel_vs_random,
        final_eval_rng_state=ext._rng_state_json(rng_states[k]),
    )
    sel["weights_file"] = str(path)
    result.update(remedies)
    result["remedy_aborted_games"] = (
        len(ext.OVERFLOWS) + len(ext.CRASHES) - aborted_before
    )
    result["remedy_seconds"] = time.perf_counter() - remedy_start
    return result


def replay_selection(result, snapshot_weights=None):
    """Re-run the selected checkpoint's selection eval exactly.

    Rebuilds the frozen selected agent, restores the learner RNG state
    recorded before that checkpoint's eval, and replays the checkpoint
    games vs the training opponent. ``match`` requires the replayed
    wins/games to equal the recorded selection score.
    """
    sel = result["checkpoint_select"]
    k = sel["checkpoint_index"]
    cp = result["checkpoints"][k]
    arm = result["arm"]
    weights = np.array(
        [sel["weights"][n] for n in p1.AGENTS[arm].feature_names()], dtype=np.float64
    )
    agent = p1.frozen(arm, weights, seed=None)
    agent.rng.setstate(ext._rng_state_from_json(sel["selection_rng_state"]))
    spec = result["eval_spec"]
    replay = greedy_eval_g(
        agent,
        result["condition"],
        spec["check_games_per_order"],
        tuple(spec["check_opponent_seeds"]),
        spec["check_space"],
        result["reveal"],
        result["train_opponent"],
        snapshot_weights,
    )
    expected_wins = round(sel["selection_win_rate"] * sel["selection_games"])
    match = (replay["wins"], replay["games"]) == (
        expected_wins,
        sel["selection_games"],
    ) and cp["after_games"] == sel["after_games"]
    return {"selection": replay, "expected_wins": expected_wins, "match": match}


# ---------------------------------------------------------------------------
# Paired analysis (pure functions over job result dicts; see the protocol)


_T975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def newcombe_ci(w1, n1, w2, n2):
    """Newcombe hybrid-score 95% CI for ``p1 - p2`` from Wilson intervals."""
    p1r, lo1, hi1 = wilson(w1, n1)
    p2r, lo2, hi2 = wilson(w2, n2)
    diff = p1r - p2r
    lo = diff - math.sqrt((p1r - lo1) ** 2 + (hi2 - p2r) ** 2)
    hi = diff + math.sqrt((hi1 - p1r) ** 2 + (p2r - lo2) ** 2)
    return diff, lo, hi


def paired_analysis(pairs):
    """Pooled + paired analysis of matched (condition, seed) win rates.

    ``pairs`` items carry ``a``/``b`` eval stat dicts (``wins``/``games``/
    ``win_rate``). Returns pooled wins/games per side, the pooled
    difference, a paired t 95% CI on the per-pair rate differences, a
    Newcombe pooled 95% CI, and per-condition seed-ahead counts.
    """
    diffs = []
    per_condition = {}
    wa = wb = na = nb = 0
    for pair in pairs:
        a, b = pair["a"], pair["b"]
        diffs.append(a["win_rate"] - b["win_rate"])
        wa += a["wins"]
        na += a["games"]
        wb += b["wins"]
        nb += b["games"]
        cond = per_condition.setdefault(pair["condition"], {"diffs": [], "ahead": 0})
        cond["diffs"].append(a["win_rate"] - b["win_rate"])
        cond["ahead"] += a["win_rate"] > b["win_rate"]
    n = len(diffs)
    mean_diff = float(np.mean(diffs)) if diffs else 0.0
    if n > 1:
        sd = float(np.std(diffs, ddof=1))
        crit = _T975.get(n - 1, 1.96)
        half = crit * sd / math.sqrt(n)
    else:
        sd = 0.0
        half = 0.0
    pooled_a = wa / na if na else 0.0
    pooled_b = wb / nb if nb else 0.0
    _, nlo, nhi = newcombe_ci(wa, na, wb, nb)
    return {
        "pairs": n,
        "a_wins": wa,
        "a_games": na,
        "a_win_rate": pooled_a,
        "b_wins": wb,
        "b_games": nb,
        "b_win_rate": pooled_b,
        "pooled_diff": pooled_a - pooled_b,
        "paired_mean_diff": mean_diff,
        "paired_sd": sd,
        "paired_ci95": [mean_diff - half, mean_diff + half],
        "pooled_newcombe_ci95": [nlo, nhi],
        "pairs_a_ahead": sum(1 for d in diffs if d > 0),
        "conditions_a_ahead_2_of_3": sum(
            1 for c in per_condition.values() if c["ahead"] >= 2
        ),
        "n_conditions": len(per_condition),
        "per_condition": {
            k: {
                "ahead": v["ahead"],
                "seeds": len(v["diffs"]),
                "mean_diff": float(np.mean(v["diffs"])) if v["diffs"] else 0.0,
                "diffs": v["diffs"],
            }
            for k, v in sorted(per_condition.items())
        },
    }


def selected_eval(result, opponent):
    """The checkpoint-selected policy's held-out eval vs ``opponent``."""
    sel = result.get("checkpoint_select")
    if opponent == "snapshot":
        if sel is not None:
            return sel["final_eval_vs_snapshot"]
        return result["final_eval_vs_snapshot"]
    if opponent == "random":
        if sel is not None:
            return sel["final_eval_vs_random"]
        return result["final_eval_vs_random"]
    raise ValueError(f"opponent must be one of {TRAIN_OPPONENTS}")


def index_results(results):
    return {
        (r["train_opponent"], r["arm"], r["condition"], r["seed"]): r for r in results
    }


def compare_results(results, a_key, b_key, eval_opponent="snapshot"):
    """Paired ``a_key`` minus ``b_key`` over matching (condition, seed)."""
    idx = index_results(results)
    pairs = []
    for (train_opp, arm, condition, seed), res in sorted(idx.items()):
        if (train_opp, arm) != a_key:
            continue
        other = idx.get((b_key[0], b_key[1], condition, seed))
        if other is None:
            continue
        pairs.append(
            {
                "condition": condition,
                "seed": seed,
                "a": selected_eval(res, eval_opponent),
                "b": selected_eval(other, eval_opponent),
            }
        )
    return paired_analysis(pairs)


def pool_by_match(results):
    """Pooled ``by_match`` wins/games over the given job results' selected
    snapshot evals (falls back to last-policy snapshot evals)."""
    pooled = {}
    for res in results:
        ev = selected_eval(res, "snapshot")
        for match, stat in ev.get("by_match", {}).items():
            cell = pooled.setdefault(match, [0, 0])
            cell[0] += stat["wins"]
            cell[1] += stat["games"]
    return {k: _stat(*v) for k, v in sorted(pooled.items())}


def _git_commit():
    return p1._git_commit()


def build_parser() -> ArgumentParser:
    p = ArgumentParser("Phase 2 Option G: stronger opponent / self-play")
    p.add_argument(
        "--init",
        type=Path,
        default=DEFAULT_INIT,
        help="Phase 0 weights/result JSON (default: the committed BD "
        "checkpoint_select file phase0_linear_q_select.json)",
    )
    p.add_argument(
        "--init-vector",
        default="weights_avg",
        choices=INIT_VECTORS,
        help="which init vector to start from (default: weights_avg)",
    )
    p.add_argument(
        "--snapshot",
        type=Path,
        default=DEFAULT_SNAPSHOT,
        help="committed checkpoint_select cards file used as the frozen "
        "snapshot opponent (default: phase1_cards_random_opus1_select.json)",
    )
    p.add_argument(
        "--snapshot-vector",
        default="weights_avg",
        choices=INIT_VECTORS,
        help="which snapshot vector the opponent scores with "
        "(default: weights_avg, the selected policy)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--games", type=int, default=500)
    p.add_argument("--block", type=int, default=50)
    p.add_argument("--check-games", type=int, default=50, help="per seat order")
    p.add_argument("--eval-games", type=int, default=500)
    p.add_argument("--opponent-seeds", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=[13, 14, 15])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument(
        "--train-opponents",
        nargs="+",
        default=list(TRAIN_OPPONENTS),
        choices=TRAIN_OPPONENTS,
        help="training opponents (default: snapshot self-play and the "
        "freshly paired RandomPolicy baseline)",
    )
    p.add_argument("--reveal", default="forget", choices=("forget",))
    p.add_argument("--alpha", type=float, default=PROTOCOL["alpha"])
    p.add_argument("--gamma", type=float, default=PROTOCOL["gamma"])
    p.add_argument("--epsilon", type=float, default=PROTOCOL["epsilon"])
    p.add_argument("--avg-beta", type=float, default=PROTOCOL["avg_beta"])
    p.add_argument(
        "--checkpoint_select",
        action=BooleanOptionalAction,
        default=True,
        help="deliver the best checkpoint by checkpoint eval (on by default)",
    )
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--traj-dir", type=Path)
    p.add_argument("--resume", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    phase0_w, args.init_provenance = p1.load_phase0_init(args.init, args.init_vector)
    snapshot_w, args.snapshot_provenance = load_snapshot(
        args.snapshot, args.snapshot_vector, arm=SNAPSHOT_ARM
    )
    args.commit = _git_commit()
    opp_seeds = tuple(range(args.opponent_seeds))
    per_order = args.eval_games // (2 * len(opp_seeds))
    args.eval_spec = {
        "train_space": TRAIN_SPACE,
        "check_space": CHECK_SPACE,
        "holdout_space": FINAL_SPACE,
        "sub_decisions": sub_decisions_record(),
        "games": args.games,
        "block": args.block,
        "check_games_per_order": args.check_games,
        "check_opponent_seeds": [0],
        "holdout_games_per_order": per_order,
        "holdout_opponent_seeds": list(opp_seeds),
        "eval_games": args.eval_games,
        "opponent_seeds": args.opponent_seeds,
        "train_opponent_seed": "game_seed (training space + seed*100003 + g)",
        "eval_opponent_seed": "game_seed*31 + opp (fresh opponent per game)",
        "train_opponents": list(args.train_opponents),
        "snapshot": args.snapshot_provenance,
        "init": args.init_provenance,
        "learner": {
            "alpha": args.alpha,
            "avg_beta": args.avg_beta,
            "gamma": args.gamma,
            "epsilon": args.epsilon,
            "alpha_decay": None,
            "weight_average": True,
            "checkpoint_select": args.checkpoint_select,
            "checkpoint_ema": None,
        },
        "reveal": args.reveal,
        "conditions": list(args.conditions),
        "arms": list(args.arms),
        "seeds": list(args.seeds),
        "commit": args.commit,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }
    args_dict = {
        k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()
    }
    meta = {
        "args": args_dict,
        "eval_spec": args.eval_spec,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "commit": args.commit,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    with game_pool(args.workers) as pool:
        futures = {
            pool.submit(
                job,
                cond,
                arm,
                seed,
                phase0_w.tolist(),
                snapshot_w.tolist(),
                train_opp,
                args_dict,
            ): (cond, arm, train_opp, seed)
            for cond in args.conditions
            for arm in args.arms
            for seed in args.seeds
            for train_opp in args.train_opponents
            if not (
                args.resume
                and (args.out / f"{cond}-{arm}-{train_opp}-seed{seed}.json").exists()
            )
        }
        for fut in as_completed(futures):
            cond, arm, train_opp, seed = futures.pop(fut)
            try:
                res = fut.result()
            except Exception as error:  # noqa: BLE001
                print(
                    f"{cond} {arm} {train_opp} seed {seed}: FAILED {error!r}",
                    flush=True,
                )
                continue
            (args.out / f"{cond}-{arm}-{train_opp}-seed{seed}.json").write_text(
                json.dumps(res, indent=1, default=p1._json_default)
            )
            sel = res.get("checkpoint_select")
            if sel is not None:
                fe = sel["final_eval_vs_snapshot"]
                print(
                    f"{cond} {arm} {train_opp} seed {seed}: "
                    f"selected-vs-snapshot {fe['win_rate']:.3f} "
                    f"[{fe['ci95'][0]:.3f},{fe['ci95'][1]:.3f}] "
                    f"after {sel['after_games']} ({res['seconds']:.0f}s)",
                    flush=True,
                )
            else:
                fe = res["final_eval_vs_snapshot"]
                print(
                    f"{cond} {arm} {train_opp} seed {seed}: "
                    f"vs-snapshot {fe['win_rate']:.3f} ({res['seconds']:.0f}s)",
                    flush=True,
                )
    results = [
        json.loads(f.read_text())
        for f in sorted(args.out.glob("*-seed*[0-9].json"))
        if ".select." not in f.name and ".weights." not in f.name
    ]
    (args.out / "raw.json").write_text(json.dumps(results, indent=1))
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (args.out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
