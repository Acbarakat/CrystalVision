"""Extended Phase 0: 500-game training trends, same-deck vs different-deck.

    PYTHONPATH=. SDL_VIDEODRIVER=dummy python -m crystalvision.simulation.learning.extended \
        --out ../phase0-runs/protocol500 --games 500 --seeds 1 2 3

The command-line defaults are the Phase 0 protocol adopted in item 46
(docs/phase0-convergence.md): weight averaging on with ``avg_beta=0.0001``,
``alpha=0.01``, ``epsilon=0.1``, no ``alpha_decay``, and ``checkpoint_select``
on, which also saves each job's delivered policy under ``<out>/weights/``.
The item 42 learner is ``--alpha 0.05 --avg_beta 0.001``.  :func:`job` and
:class:`LinearQAgent` keep their library defaults (the original learner).

For each condition and learner seed: train a fresh zero-weight linear-Q
learner for ``--games`` games against RandomPolicy, with a greedy
checkpoint eval every ``--block`` games on a fixed eval set, a frozen
zero-weight control on the same schedule, and a final greedy eval of
``--eval-games`` games (opponent seeds x both seat orders).

Conditions:
  same_FFVII / same_FFXIII / same_FFX  both seats play that starter (mirror)
  starter_mix    the original Phase 0 protocol (all starter pairings)
  random_opus1   fresh two-element random Opus I decks for both seats each game
  random_mono    fresh random_mono_deck for both seats each game
"""

from __future__ import annotations

import json
import os
import random
import time
import traceback
from argparse import ArgumentParser, BooleanOptionalAction
from concurrent.futures import as_completed
from pathlib import Path

from .lazy import load_numpy, np

from .decks import random_mono_deck, random_opus1_deck, starter_decks
from .features import FEATURE_NAMES
from .harness import deck_pairs, sub_decisions_record, wilson
from .harness import play_game as _play_game
from .linear_q import LinearQAgent
from .policies import RandomPolicy
from .pool import game_pool
from .trajectory import TrajectoryLogger

CONDITIONS = (
    "same_FFVII",
    "same_FFXIII",
    "same_FFX",
    "starter_mix",
    "random_opus1",
    "random_mono",
)
TRAIN_SPACE, CHECK_SPACE, FINAL_SPACE = 0, 7_000_000, 9_000_000

_STARTERS = None
_DATABASE = None
OVERFLOWS: list[dict] = []
CRASHES: list[dict] = []


class ActionOverflow(RuntimeError):
    """Base legal actions exceeded the AEC action space; details attached."""


def _patch_overflow_details():
    """Re-raise env action-space overflows with a breakdown of action types."""
    from collections import Counter

    from ..envs import pettingzoo as pz

    original = pz.GameEnv._decision_actions
    if getattr(original, "_extended", False):
        return

    def wrapped(self):
        try:
            return original(self)
        except RuntimeError as error:
            if "exceed" not in str(error):
                raise
            game = self.game
            legal = game.legal_actions()
            player = game.state.players[game.decision_player]
            raise ActionOverflow(
                {
                    "error": str(error),
                    "action_types": dict(Counter(type(a).__name__ for a in legal)),
                    "phase": str(getattr(game.state, "phase", None)),
                    "turn": game.state.turn,
                    "hand": len(player.hand),
                    "field": len(player.forwards) + len(player.backups),
                    "sample": [repr(a)[:160] for a in legal[:3]],
                }
            ) from error

    wrapped._extended = True
    pz.GameEnv._decision_actions = wrapped


def _setup():
    global _STARTERS, _DATABASE
    _patch_overflow_details()
    if _STARTERS is None:
        from ..engine.cards import load_card_database
        from ..engine.memory import forget_start

        forget_start()  # the code that imports ran
        _DATABASE = load_card_database()
        _STARTERS = starter_decks(_DATABASE)


def play_game(decks, pair, policies, seed, label="", **kwargs):
    """harness.play_game, but an action-space overflow aborts only this game
    (returns None, recorded in OVERFLOWS) and an engine crash is recorded in CRASHES instead of the whole run.
    """
    try:
        return _play_game(decks, pair, policies, seed=seed, **kwargs)
    except ActionOverflow as error:
        for policy in policies:
            if hasattr(policy, "_episode"):
                policy._episode = []
        OVERFLOWS.append({"seed": seed, "decks": label, **error.args[0]})
        return None
    except Exception:  # noqa: BLE001 - record engine crashes, keep training
        for policy in policies:
            if hasattr(policy, "_episode"):
                policy._episode = []
        codes = sorted({c.code for name in set(pair) for c in decks[name]})
        CRASHES.append(
            {
                "seed": seed,
                "decks": label,
                "codes": codes,
                "error": traceback.format_exc(-6),
            }
        )
        return None


def game_decks(condition: str, game_seed: int, index: int):
    """(decks, pair, label) for one game; deterministic in ``game_seed``."""
    _setup()
    if condition.startswith("same_"):
        name = "2016_" + condition[5:]
        return {name: _STARTERS[name]}, (name, name), name
    if condition == "starter_mix":
        pairs = deck_pairs(sorted(_STARTERS))
        pair = pairs[index % len(pairs)]
        return _STARTERS, pair, "/".join(pair)
    rng = random.Random(game_seed * 7919 + 17)
    if condition == "random_opus1":
        ea, a = random_opus1_deck(rng, _DATABASE)
        eb, b = random_opus1_deck(rng, _DATABASE)
        label = f"{'+'.join(ea)} v {'+'.join(eb)}"
    elif condition == "random_mono":
        ea, a = random_mono_deck(rng, database=_DATABASE)
        eb, b = random_mono_deck(rng, database=_DATABASE)
        label = f"{ea} v {eb}"
    else:
        raise ValueError(condition)
    return {"a": a, "b": b}, ("a", "b"), label


def run_schedule(
    learner, condition, games, seed, space, logger=None, tag="train", sub_decisions=None
):
    """Training-style schedule: learner alternates seats and first player."""
    results = []
    for g in range(games):
        game_seed = space + seed * 100003 + g
        learner_seat = g % 2
        policies = [None, None]
        policies[learner_seat] = learner
        policies[1 - learner_seat] = RandomPolicy(game_seed)
        decks, pair, label = game_decks(condition, game_seed, g // 2)
        result = play_game(
            decks,
            pair,
            policies,
            seed=game_seed,
            first_player=(g // 2) % 2,
            logger=logger,
            game_id=f"ext500-{condition}-{tag}-{seed}-{g}",
            label=label,
            sub_decisions=sub_decisions,
        )
        if result is None:
            results.append(
                {
                    "won": False,
                    "draw": False,
                    "aborted": True,
                    "deck": label,
                    "went_first": (g // 2) % 2 == learner_seat,
                    "steps": 0,
                }
            )
            continue
        results.append(
            {
                "won": result.winner == learner_seat,
                "draw": result.draw,
                "went_first": result.first_player == learner_seat,
                "steps": result.steps,
                "deck": label,
            }
        )
    return results


def greedy_eval(
    learner, condition, games_per_order, opponent_seeds, space, sub_decisions=None
):
    """Frozen learner vs RandomPolicy, both seat orders per opponent seed."""
    was = learner.training
    learner.training = False
    wins = n = draws = truncated = 0
    steps, turns = [], []
    seats = {"first": [0, 0], "second": [0, 0]}
    by_opp = {}
    labels = {}
    for opp in opponent_seeds:
        for order in ("first", "second"):
            for g in range(games_per_order):
                game_seed = space + opp * 1_000_003 + g
                learner_seat = 0 if order == "first" else 1
                policies = [None, None]
                policies[learner_seat] = learner
                policies[1 - learner_seat] = RandomPolicy(game_seed * 31 + opp)
                decks, pair, label = game_decks(condition, game_seed, g)
                result = play_game(
                    decks,
                    pair,
                    policies,
                    seed=game_seed,
                    label=label,
                    sub_decisions=sub_decisions,
                )
                if result is None:
                    continue
                won = result.winner == learner_seat
                wins += won
                n += 1
                draws += result.draw
                truncated += result.truncated
                steps.append(result.steps)
                turns.append(result.turns)
                seats[order][0] += won
                seats[order][1] += 1
                w = by_opp.setdefault(str(opp), [0, 0])
                w[0] += won
                w[1] += 1
                lw = labels.setdefault(label.split(" v ")[0], [0, 0])
                lw[0] += won
                lw[1] += 1
    learner.training = was

    def stat(w, k):
        r, lo, hi = wilson(w, k)
        return {"games": k, "wins": w, "win_rate": r, "ci95": [lo, hi]}

    out = stat(wins, n)
    out["pass_gate"] = out["ci95"][0] > 0.5
    # Draws count as not won.  Game length is in decisions (both seats) and turns.
    out["draws"] = draws
    out["truncated"] = truncated
    out["mean_steps"] = float(np.mean(steps)) if steps else 0.0
    out["max_steps"] = max(steps, default=0)
    out["mean_turns"] = float(np.mean(turns)) if turns else 0.0
    out["seat_split"] = {k: stat(*v) for k, v in seats.items()}
    out["by_opponent_seed"] = {k: stat(*v) for k, v in by_opp.items()}
    if not condition.startswith("same_") and condition != "starter_mix":
        out["by_learner_deck_element"] = {
            k: stat(*v) for k, v in sorted(labels.items())
        }
    return out


def _eval_weights(learner) -> np.ndarray:
    """The weights the learner's greedy choices score with (``w_avg`` when
    weight averaging is on, else ``w``), copied."""
    return (learner.w_avg if learner.w_avg is not None else learner.w).copy()


def _frozen(weights, seed) -> LinearQAgent:
    """Greedy agent with fixed ``weights``.  Its tie-break RNG is fresh on
    every call, so its eval does not depend on what was evaluated before."""
    agent = LinearQAgent(seed=seed, weights=weights)
    agent.training = False
    return agent


def _named(weights) -> dict[str, float]:
    return {name: float(v) for name, v in zip(FEATURE_NAMES, weights)}


def _vector(named: dict[str, float]) -> np.ndarray:
    return np.array([named[name] for name in FEATURE_NAMES], dtype=np.float64)


def _rng_state_json(state) -> list:
    """``random.Random.getstate()`` as plain JSON lists."""
    version, internal, gauss = state
    return [version, list(internal), gauss]


def _rng_state_from_json(data) -> tuple:
    version, internal, gauss = data
    return (version, tuple(internal), gauss)


def _git_commit() -> dict:
    """Commit of the code that ran, and whether tracked files differed."""
    import subprocess

    here = Path(__file__).parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=here,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = (
            subprocess.run(
                ["git", "diff", "--quiet", "HEAD", "--", "."],
                cwd=here.parents[2],
                capture_output=True,
            ).returncode
            != 0
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def blocks(results, size):
    out = []
    # Running totals for the cumulative columns (rescanning the prefix for
    # every block was quadratic in the number of games).
    cum_done = cum_wins = 0
    for start in range(0, len(results), size):
        chunk = results[start : start + size]
        done = [r for r in chunk if not r.get("aborted")]
        w = sum(r["won"] for r in done)
        rate, lo, hi = wilson(w, len(done))
        cum_done += len(done)
        cum_wins += w
        crate, clo, chi = wilson(cum_wins, cum_done)
        out.append(
            {
                "games": f"{start + 1}-{start + len(chunk)}",
                "completed": len(done),
                "wins": w,
                "win_rate": rate,
                "ci95": [lo, hi],
                "cumulative_win_rate": crate,
                "cumulative_ci95": [clo, chi],
            }
        )
    return out


def job(
    condition,
    seed,
    games,
    block,
    check_games,
    eval_games,
    opp_seeds,
    traj_dir,
    alpha_decay=None,
    weight_average=False,
    avg_beta=0.001,
    checkpoint_select=True,
    checkpoint_ema=None,
    alpha=0.05,
    epsilon=0.1,
    epsilon_final=None,
    epsilon_decay_games=0,
):
    """One learner run.  Every checkpoint keeps the weights its greedy eval
    used (``eval_weights``) and the raw weights (``weights``).  Two
    post-training remedies reuse them; neither touches training, the
    checkpoints, the control or ``final_eval``:

    * ``checkpoint_select`` (the Phase 0 protocol, on by default): the
      trained checkpoint with the best checkpoint eval (latest on ties),
      re-evaluated on the held-out final-eval games.  It is the delivered
      policy; it keeps what is needed to replay both scores exactly (see
      :func:`save_checkpoint_select` and :func:`replay_checkpoint_select`).
    * ``checkpoint_ema`` (opt-in): an EMA across the trained checkpoints'
      weights, ``ema = (1 - rate) * ema + rate * checkpoint``, evaluated
      after each checkpoint on the checkpoint games and at the end on the
      held-out final-eval games.
    """
    _setup()
    start = time.perf_counter()
    OVERFLOWS.clear()
    CRASHES.clear()
    hyper = {
        "alpha": alpha,
        "gamma": 0.995,
        "epsilon": epsilon,
        "epsilon_final": epsilon_final,
        "epsilon_decay_games": epsilon_decay_games,
        "alpha_decay": alpha_decay,
        "weight_average": weight_average,
        "avg_beta": avg_beta,
    }
    learner = LinearQAgent(seed=seed, **hyper)
    logger = (
        TrajectoryLogger(Path(traj_dir) / condition, games_per_file=100)
        if traj_dir
        else None
    )
    train_results, checkpoints = [], []
    # The learner's tie-break RNG state before each greedy eval: with the
    # eval weights it replays that eval exactly (getstate() draws nothing).
    rng_states = [learner.rng.getstate()]
    checkpoints.append(
        {
            "after_games": 0,
            **greedy_eval(learner, condition, check_games, (0,), CHECK_SPACE),
        }
    )
    snapshots = [_eval_weights(learner)]
    raw_snapshots = [learner.w.copy()]
    for b in range(0, games, block):
        chunk = run_schedule(
            learner,
            condition,
            min(block, games - b),
            seed,
            TRAIN_SPACE + b,
            logger=logger,
        )
        train_results.extend(chunk)
        rng_states.append(learner.rng.getstate())
        ev = greedy_eval(learner, condition, check_games, (0,), CHECK_SPACE)
        checkpoints.append({"after_games": b + len(chunk), **ev})
        snapshots.append(_eval_weights(learner))
        raw_snapshots.append(learner.w.copy())
    if logger:
        logger.close()
    control_agent = LinearQAgent(seed=seed, **hyper)
    control_agent.training = False
    control = run_schedule(control_agent, condition, games, seed, TRAIN_SPACE)
    per_order = eval_games // (2 * len(opp_seeds))
    final_rng_state = learner.rng.getstate()
    final = greedy_eval(learner, condition, per_order, opp_seeds, FINAL_SPACE)
    result = {
        "condition": condition,
        "seed": seed,
        "learner": hyper,
        "provenance": {
            **_git_commit(),
            "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        },
        "eval_spec": {
            "check_games_per_order": check_games,
            "check_opponent_seeds": [0],
            "check_space": CHECK_SPACE,
            "holdout_games_per_order": per_order,
            "holdout_opponent_seeds": list(opp_seeds),
            "holdout_space": FINAL_SPACE,
            "sub_decisions": sub_decisions_record(),
        },
        "seconds": time.perf_counter() - start,
        "train_blocks": blocks(train_results, block),
        "train_win_rate": wilson(
            sum(r["won"] for r in train_results),
            sum(not r.get("aborted") for r in train_results),
        ),
        "train_draws": sum(r["draw"] for r in train_results),
        "train_mean_steps": float(
            np.mean([r["steps"] for r in train_results if not r.get("aborted")] or [0])
        ),
        "train_seat": {
            k: wilson(
                sum(r["won"] for r in train_results if r["went_first"] == f),
                sum(
                    1
                    for r in train_results
                    if r["went_first"] == f and not r.get("aborted")
                ),
            )
            for k, f in (("went_first", True), ("went_second", False))
        },
        "checkpoints": [
            {
                "after_games": c["after_games"],
                "win_rate": c["win_rate"],
                "ci95": c["ci95"],
                "games": c["games"],
                "eval_weights": _named(w),
                "weights": _named(raw),
            }
            for c, w, raw in zip(checkpoints, snapshots, raw_snapshots)
        ],
        "control_blocks": blocks(control, block),
        "control_win_rate": wilson(
            sum(r["won"] for r in control), sum(not r.get("aborted") for r in control)
        ),
        "final_eval": final,
        # The learner's tie-break RNG before final_eval: with ``weights_avg``
        # (or ``weights`` without averaging) it replays final_eval exactly.
        "final_eval_rng_state": _rng_state_json(final_rng_state),
        "aborted_overflow_games": len(OVERFLOWS),
        "overflows": OVERFLOWS[:20],
        "aborted_crash_games": len(CRASHES),
        "crashes": CRASHES[:20],
        "weights": learner.weights_dict(),
        # EMA weights used for evaluation when weight_average is on, else None.
        "weights_avg": learner.weights_avg_dict(),
        "trajectories": [str(p) for p in logger.paths] if logger else [],
    }
    if len(snapshots) < 2 or not (checkpoint_select or checkpoint_ema is not None):
        return result
    remedy_start = time.perf_counter()
    aborted_before = len(OVERFLOWS) + len(CRASHES)

    result.update(
        checkpoint_remedies(
            checkpoints,
            snapshots,
            check_eval=lambda w: greedy_eval(
                _frozen(w, seed), condition, check_games, (0,), CHECK_SPACE
            ),
            holdout_eval=lambda w: greedy_eval(
                _frozen(w, seed), condition, per_order, opp_seeds, FINAL_SPACE
            ),
            select=checkpoint_select,
            ema_rate=checkpoint_ema,
            rng_states=rng_states,
            raw_snapshots=raw_snapshots,
            holdout_seed=seed,
        )
    )
    # Kept out of the main counters above, which describe the training run.
    result["remedy_aborted_games"] = len(OVERFLOWS) + len(CRASHES) - aborted_before
    result["remedy_seconds"] = time.perf_counter() - remedy_start
    return result


def checkpoint_remedies(
    checkpoints,
    snapshots,
    check_eval,
    holdout_eval,
    select=False,
    ema_rate=None,
    named=_named,
    rng_states=None,
    raw_snapshots=None,
    holdout_seed=None,
):
    """The opt-in post-training remedies over checkpoint snapshots.

    ``checkpoints[i]`` is a checkpoint eval (``after_games``, ``win_rate``)
    and ``snapshots[i]`` the weights it scored with; index 0 is the
    untrained start and is skipped. ``check_eval(weights)`` scores frozen
    weights on the checkpoint games and ``holdout_eval(weights)`` on the
    held-out final-eval games. Returns ``checkpoint_select`` and/or
    ``checkpoint_ema`` entries (see :func:`job`); training is not touched.

    ``rng_states`` and ``raw_snapshots`` (the job's, when given) add the
    selected checkpoint's tie-break RNG state and its raw ``w`` to the
    ``checkpoint_select`` entry, so the saved policy replays both scores.
    """
    out = {}
    if select:
        # Selected on the checkpoint games, scored on the held-out games.
        k = max(
            range(1, len(checkpoints)), key=lambda i: (checkpoints[i]["win_rate"], i)
        )
        entry = {
            "after_games": checkpoints[k]["after_games"],
            "checkpoint_index": k,
            "selection_win_rate": checkpoints[k]["win_rate"],
            "selection_ci95": checkpoints[k]["ci95"],
            "selection_games": checkpoints[k]["games"],
            "final_eval": holdout_eval(snapshots[k]),
            # ``weights`` is what both evals scored with (the checkpoint's
            # ``w_avg`` when averaging is on).
            "weights": named(snapshots[k]),
        }
        if rng_states is not None:
            # The learner's RNG before that checkpoint's eval: replays the
            # selection score exactly with ``weights``.
            entry["selection_rng_state"] = _rng_state_json(rng_states[k])
            # The held-out score uses a fresh greedy agent seeded with this.
            entry["holdout_tiebreak_seed"] = holdout_seed
        if raw_snapshots is not None:
            # The raw w of the selected checkpoint.
            entry["raw_weights"] = named(raw_snapshots[k])
        out["checkpoint_select"] = entry
    if ema_rate is not None:
        ema, curve = None, []
        for c, w in zip(checkpoints[1:], snapshots[1:]):
            ema = w.copy() if ema is None else (1.0 - ema_rate) * ema + ema_rate * w
            ev = check_eval(ema)
            curve.append(
                {
                    "after_games": c["after_games"],
                    "win_rate": ev["win_rate"],
                    "ci95": ev["ci95"],
                    "games": ev["games"],
                }
            )
        out["checkpoint_ema"] = {
            "rate": ema_rate,
            "checkpoints": curve,
            "final_eval": holdout_eval(ema),
            "weights": named(ema),
        }
    return out


def save_checkpoint_select(result: dict, path: Path | str) -> dict:
    """Write a job's ``checkpoint_select`` policy as a loadable checkpoint.

    The file is a :meth:`LinearQAgent.save` file (``weights`` = raw w at the
    selected checkpoint, ``weights_avg`` = the EMA both evals scored with, or
    ``null`` without averaging, and the hyperparameters) plus provenance:
    ``source``, ``condition``, ``seed``, ``commit``, the ``checkpoint``
    (which one, its selection score, the RNG state that replays it), the
    held-out ``final_eval`` and the ``eval_spec`` both evals used.
    """
    sel = result["checkpoint_select"]
    hyper = result["learner"]
    agent = LinearQAgent(**hyper)
    agent.w = _vector(sel["raw_weights"])
    if agent.weight_average:
        agent.w_avg = _vector(sel["weights"])
    elif sel["weights"] != sel["raw_weights"]:
        raise ValueError("eval weights differ from raw weights without averaging")
    agent.save(path)
    data = json.loads(Path(path).read_text())
    data.update(
        {
            "source": "checkpoint_select",
            "condition": result["condition"],
            "seed": result["seed"],
            "commit": result["provenance"]["commit"],
            "commit_dirty": result["provenance"]["dirty"],
            "pythonhashseed": result["provenance"]["pythonhashseed"],
            "checkpoint": {
                "index": sel["checkpoint_index"],
                "after_games": sel["after_games"],
                "selection_win_rate": sel["selection_win_rate"],
                "selection_ci95": sel["selection_ci95"],
                "selection_games": sel["selection_games"],
                "selection_rng_state": sel["selection_rng_state"],
                "rule": "best checkpoint eval after game 0, latest on ties",
            },
            "holdout_tiebreak_seed": sel["holdout_tiebreak_seed"],
            "final_eval": sel["final_eval"],
            "last_policy_final_eval": {
                k: result["final_eval"][k]
                for k in ("games", "wins", "win_rate", "ci95")
            },
            "eval_spec": result["eval_spec"],
        }
    )
    Path(path).write_text(json.dumps(data, indent=2))
    return data


def replay_checkpoint_select(path: Path | str) -> dict:
    """Re-run both evals of a :func:`save_checkpoint_select` file.

    Returns the replayed selection eval and held-out eval next to the saved
    ones; ``match`` is True when both reproduce game for game in wins.
    """
    _setup()
    data = json.loads(Path(path).read_text())
    spec, cp = data["eval_spec"], data["checkpoint"]
    condition = data["condition"]

    def agent(seed):
        loaded = LinearQAgent.load(path, seed=seed)
        loaded.training = False
        return loaded

    check_agent = agent(None)
    check_agent.rng.setstate(_rng_state_from_json(cp["selection_rng_state"]))
    check = greedy_eval(
        check_agent,
        condition,
        spec["check_games_per_order"],
        tuple(spec["check_opponent_seeds"]),
        spec["check_space"],
    )
    holdout = greedy_eval(
        agent(data["holdout_tiebreak_seed"]),
        condition,
        spec["holdout_games_per_order"],
        tuple(spec["holdout_opponent_seeds"]),
        spec["holdout_space"],
    )
    saved = data["final_eval"]
    match = (check["wins"], check["games"]) == (
        round(cp["selection_win_rate"] * cp["selection_games"]),
        cp["selection_games"],
    ) and holdout == saved
    return {"selection": check, "holdout": holdout, "match": match}


PROTOCOL = {
    "weight_average": True,
    "avg_beta": 0.0001,
    "alpha": 0.01,
    "epsilon": 0.1,
    "alpha_decay": None,
    "checkpoint_select": True,
}


def build_parser() -> ArgumentParser:
    """The ``extended`` command line; its learner defaults are :data:`PROTOCOL`."""
    parser = ArgumentParser("Phase 0 extended 500-game trend run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--games", type=int, default=500)
    parser.add_argument("--block", type=int, default=50)
    parser.add_argument("--check-games", type=int, default=50, help="per seat order")
    parser.add_argument("--eval-games", type=int, default=500)
    parser.add_argument("--opponent-seeds", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--traj-dir", type=Path, help="log trajectories for the first seed here"
    )
    parser.add_argument(
        "--resume", action="store_true", help="skip jobs whose result file exists"
    )
    parser.add_argument(
        "--alpha_decay",
        type=float,
        default=None,
        help="alpha decay rate (1/update_count scaling); measured harmful, leave unset",
    )
    parser.add_argument(
        "--weight_average",
        action=BooleanOptionalAction,
        default=PROTOCOL["weight_average"],
        help="greedy play scores with the EMA of the weights (protocol: on)",
    )
    parser.add_argument(
        "--avg_beta",
        type=float,
        default=PROTOCOL["avg_beta"],
        help="EMA beta for weight averaging (protocol 0.0001; item 42 used 0.001)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=PROTOCOL["alpha"],
        help="base step size (protocol 0.01; item 42 used 0.05)",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=PROTOCOL["epsilon"],
        help="(initial) exploration rate",
    )
    parser.add_argument(
        "--epsilon_final",
        type=float,
        default=None,
        help="epsilon schedule: fall linearly to this rate (default: no schedule)",
    )
    parser.add_argument(
        "--epsilon_decay_games",
        type=int,
        default=0,
        help="epsilon schedule: over this many training games",
    )
    parser.add_argument(
        "--checkpoint_select",
        action=BooleanOptionalAction,
        default=PROTOCOL["checkpoint_select"],
        help="score the best checkpoint (by checkpoint eval) on the held-out "
        "final-eval games and save it as the delivered policy "
        "(the Phase 0 protocol; on by default)",
    )
    parser.add_argument(
        "--checkpoint_ema",
        type=float,
        default=None,
        help="also score an EMA across checkpoint weights with this rate "
        "(not recommended: unsafe in Phase 1)",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    opp_seeds = tuple(range(args.opponent_seeds))
    results = []
    with game_pool(args.workers, preload=[load_numpy]) as pool:
        futures = {
            pool.submit(
                job,
                cond,
                seed,
                args.games,
                args.block,
                args.check_games,
                args.eval_games,
                opp_seeds,
                str(args.traj_dir) if args.traj_dir and seed == args.seeds[0] else None,
                args.alpha_decay,
                args.weight_average,
                args.avg_beta,
                args.checkpoint_select,
                args.checkpoint_ema,
                args.alpha,
                args.epsilon,
                args.epsilon_final,
                args.epsilon_decay_games,
            ): (cond, seed)
            for cond in args.conditions
            for seed in args.seeds
            if not (args.resume and (args.out / f"{cond}-seed{seed}.json").exists())
        }
        for future in as_completed(futures):
            cond, seed = futures.pop(future)
            try:
                res = future.result()
            except Exception as error:  # noqa: BLE001 - keep the other jobs
                print(f"{cond} seed {seed}: FAILED {error!r}", flush=True)
                continue
            results.append(res)
            (args.out / f"{cond}-seed{seed}.json").write_text(json.dumps(res, indent=1))
            if "checkpoint_select" in res:
                (args.out / "weights").mkdir(exist_ok=True)
                save_checkpoint_select(
                    res, args.out / "weights" / f"{cond}-seed{seed}.select.json"
                )
            fe = res["final_eval"]
            print(
                f"{cond} seed {seed}: train {res['train_win_rate'][0]:.3f} "
                f"final {fe['win_rate']:.3f} {fe['ci95']} control "
                f"{res['control_win_rate'][0]:.3f} ({res['seconds']:.0f}s)",
                flush=True,
            )
    results = [
        json.loads(path.read_text()) for path in sorted(args.out.glob("*-seed*.json"))
    ]
    (args.out / "raw.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
