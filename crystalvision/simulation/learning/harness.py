"""Play, train and evaluate policies on the base-action AEC env."""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..engine.rules import GameRules
from ..envs.pettingzoo import FFTCGAECEnv, SeededSelectors
from .features import state_features
from .policies import RandomPolicy, play_out

MAX_STEPS = 5000


def sub_decisions_record(spec=None) -> dict:
    """JSON-able sub-decision policy per seat for result / run metadata.

    ``spec`` is what ``play_game(sub_decisions=...)`` takes; ``None`` is the
    default every earlier result used: "deterministic" selectors (first legal
    target, EX Burst and "you may" always yes, discard index 0) and the env's
    seeded random payment agent.
    """
    return SeededSelectors.from_spec(None, spec).describe()


@dataclass
class GameResult:
    seed: int
    first_player: int
    winner: int | None
    draw: bool
    steps: int
    turns: int
    decks: tuple[str, str]
    truncated: bool = False
    sub_decisions: dict | None = None


def wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    """(rate, low, high): Wilson score 95% interval for a binomial rate."""
    if n == 0:
        return 0.0, 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, centre - half, centre + half


def deck_pairs(names):
    """Every ordered (seat0, seat1) deck pairing, mirrors included."""
    return list(itertools.product(names, repeat=2))


def play_game(
    decks: dict[str, list],
    pair: tuple[str, str],
    policies,
    seed: int,
    first_player: int = 0,
    reveal_mode: str = "forget",
    selectors: SeededSelectors | None = None,
    rules: GameRules | None = None,
    logger=None,
    game_id: str | None = None,
    sub_decisions=None,
) -> GameResult:
    """Play one game; ``policies[seat]`` implements ``choose_index(env, seat)``.

    ``sub_decisions`` (opt-in, issue #119) picks the per-seat sub-decision
    policy for in-resolution choices and payments: a key of
    ``envs.pettingzoo.SUB_DECISION_SPECS`` ("heuristic", ...) for both seats,
    or a ``{seat: key}`` mapping. ``None`` keeps the defaults. It builds the
    game's :class:`SeededSelectors` from the game seed, so it cannot be
    combined with explicit ``selectors``.
    """
    if sub_decisions is not None:
        if selectors is not None:
            raise ValueError("pass selectors or sub_decisions, not both")
        selectors = SeededSelectors.from_spec(seed, sub_decisions)
    env = FFTCGAECEnv(
        [decks[pair[0]], decks[pair[1]]],
        seed=seed,
        rules=rules,
        reveal_all={0: reveal_mode, 1: reveal_mode},
        action_mode="base",
        selectors=selectors or SeededSelectors(seed),
        first_player=first_player,
    )
    env.reset(seed=seed)
    # Policies pick from the environment's own legal actions and only look at the
    # game, so it need not check each action or how the game stands now.
    env.play_trusted()
    env.logged = logger is not None
    steps = 0
    if logger is None and all(type(policy) is RandomPolicy for policy in policies):
        steps = play_out(env, policies, steps, MAX_STEPS)
    while not env.over and steps < MAX_STEPS:
        actions = env.legal_actions
        if not actions:
            break
        seat = env.decision_player
        env.agent_selection = env.possible_agents[seat]
        policy = policies[seat]
        index = policy.choose_index(env, seat)
        if logger is not None:
            logger.decision(
                game_id=game_id,
                step=steps,
                seat=seat,
                agent=policy.name,
                state=[round(float(v), 4) for v in state_features(env.game, seat)],
                action=repr(actions[index]),
                action_index=index,
                legal_actions=[repr(a) for a in actions],
                q=getattr(policy, "last_q", None) if policy.name != "random" else None,
                reveal_mode=reveal_mode,
                went_first=first_player == seat,
            )
        # Without PettingZoo's rewards and terminations: the winner is read below.
        env.advance(index)
        steps += 1
    game = env.game
    winner = game.state.winner
    result = GameResult(
        seed=seed,
        first_player=first_player,
        winner=winner,
        draw=winner is None,
        steps=steps,
        turns=game.state.turn,
        decks=pair,
        truncated=not game.over,
        sub_decisions=env.selectors.describe(),
    )
    for seat, policy in enumerate(policies):
        reward = 0.0 if winner is None else (1.0 if winner == seat else -1.0)
        policy.observe_outcome(reward)
    if logger is not None:
        logger.game(
            game_id=game_id,
            outcome="draw" if winner is None else f"seat{winner}",
            winner=winner,
            game_length=steps,
            turns=game.state.turn,
            reveal_mode=reveal_mode,
            went_first=first_player,
            seed=seed,
            decks=list(pair),
        )
    env.close()
    return result


def train(
    learner,
    decks,
    games: int,
    seed: int = 0,
    logger=None,
    progress=None,
) -> list[dict]:
    """Train ``learner`` against RandomPolicy, alternating seats and decks."""
    learner.training = True
    pairs = deck_pairs(sorted(decks))
    history = []
    for g in range(games):
        learner_seat = g % 2
        opponent = RandomPolicy(seed * 100003 + g)
        policies = [None, None]
        policies[learner_seat] = learner
        policies[1 - learner_seat] = opponent
        result = play_game(
            decks,
            pairs[(g // 2) % len(pairs)],
            policies,
            seed=seed * 100003 + g,
            first_player=g // 2 % 2,
            logger=logger,
            game_id=f"train-{seed}-{g}",
        )
        history.append(
            {
                "game": g,
                "won": result.winner == learner_seat,
                "draw": result.draw,
                "steps": result.steps,
            }
        )
        if progress:
            progress(g, result)
    return history


@dataclass
class EvalReport:
    games: int = 0
    wins: int = 0
    draws: int = 0
    steps: list[int] = field(default_factory=list)
    turns: list[int] = field(default_factory=list)
    by_order: dict = field(default_factory=dict)
    by_opponent_seed: dict = field(default_factory=dict)
    seconds: float = 0.0

    def summary(self) -> dict:
        rate, low, high = wilson(self.wins, self.games)
        out = {
            "games": self.games,
            "wins": self.wins,
            "draws": self.draws,
            "losses": self.games - self.wins - self.draws,
            "win_rate": rate,
            "ci95": [low, high],
            "avg_game_length_decisions": (
                float(np.mean(self.steps)) if self.steps else 0
            ),
            "avg_game_turns": float(np.mean(self.turns)) if self.turns else 0,
            "games_per_min": self.games / self.seconds * 60 if self.seconds else None,
            "pass_gate": low > 0.5,
        }
        for key, label in (
            ("by_order", "seat_split"),
            ("by_opponent_seed", "by_opponent_seed"),
        ):
            split = {}
            for name, (wins, n) in getattr(self, key).items():
                r, lo, hi = wilson(wins, n)
                split[str(name)] = {
                    "games": n,
                    "wins": wins,
                    "win_rate": r,
                    "ci95": [lo, hi],
                }
            out[label] = split
        return out


def evaluate(
    learner,
    decks,
    games_per_order: int,
    opponent_seeds=(0,),
    seed: int = 10_000,
    logger=None,
    sub_decisions=None,
) -> EvalReport:
    """Learner vs RandomPolicy: ``games_per_order`` going first and second,
    per opponent seed. Draws count as non-wins."""
    learner.training = False
    pairs = deck_pairs(sorted(decks))
    report = EvalReport()
    start = time.perf_counter()
    for opp_seed in opponent_seeds:
        for order in ("first", "second"):
            for g in range(games_per_order):
                game_seed = seed + opp_seed * 1_000_003 + g
                first = 0
                learner_seat = 0 if order == "first" else 1
                policies = [None, None]
                policies[learner_seat] = learner
                policies[1 - learner_seat] = RandomPolicy(game_seed * 31 + opp_seed)
                result = play_game(
                    decks,
                    pairs[g % len(pairs)],
                    policies,
                    seed=game_seed,
                    first_player=first,
                    logger=logger,
                    game_id=f"eval-{opp_seed}-{order}-{g}",
                    sub_decisions=sub_decisions,
                )
                won = result.winner == learner_seat
                report.games += 1
                report.wins += won
                report.draws += result.draw
                report.steps.append(result.steps)
                report.turns.append(result.turns)
                w, n = report.by_order.get(order, (0, 0))
                report.by_order[order] = (w + won, n + 1)
                w, n = report.by_opponent_seed.get(opp_seed, (0, 0))
                report.by_opponent_seed[opp_seed] = (w + won, n + 1)
    report.seconds = time.perf_counter() - start
    learner.training = True
    return report


def benchmark(decks, games: int = 200, seed: int = 0) -> dict:
    """RandomPolicy vs RandomPolicy headless throughput."""
    pairs = deck_pairs(sorted(decks))
    steps = []
    start = time.perf_counter()
    for g in range(games):
        result = play_game(
            decks,
            pairs[g % len(pairs)],
            [RandomPolicy(seed + 2 * g), RandomPolicy(seed + 2 * g + 1)],
            seed=seed + g,
            first_player=g % 2,
        )
        steps.append(result.steps)
    seconds = time.perf_counter() - start
    return {
        "games": games,
        "seconds": seconds,
        "games_per_min": games / seconds * 60,
        "avg_decisions_per_game": float(np.mean(steps)),
    }
