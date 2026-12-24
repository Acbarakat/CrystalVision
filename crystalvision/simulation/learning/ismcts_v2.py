"""SO-ISMCTS v2 (issue #121): informed rollouts and truncated rollouts with a
leaf evaluator, on top of :class:`ismcts.ISMCTSPolicy`.

Everything else is the #94 search (clone, determinize, availability-count
UCB1 with c = 0.7, action keys, most-visited move, exact early stop, the
live-game ``verify`` check). Two opt-in changes to the rollout:

* ``rollout="snapshot"`` (arm A2): both seats roll out with the committed
  snapshot's greedy linear policy (:class:`EpsilonGreedyLinearPolicy`,
  Phase 1 features, ``weights_avg``) and pick a uniformly random legal action
  with probability ``epsilon`` instead. The features are computed on the
  simulation's own (determinized) state, from the moving seat's view.
* ``horizon=T`` with a ``leaf_evaluator`` (arm A3): the rollout stops after
  ``T`` rollout steps (the tree descent and expansion are not counted) and
  backs up the evaluator's P(win) instead of playing to the end. A rollout
  that ends the game within ``T`` steps backs up the result as before.

Sub-decisions inside the simulations (targets, EX Burst, "you may", effect
discards, payments) come from ``sim_sub_decisions`` (``"heuristic"`` in arms
A1-A3, #119 Stage A), for both seats.

The leaf evaluator (:class:`LeafEvaluator`) is a logistic model over public
state features (:func:`leaf_features`): damage, Forward / Backup / Hand counts,
who went first, whose turn and the turn number. It never reads a hidden card:
the counts are public, and inside a simulation the state is a determinized
copy in any case. It is symmetrised over the two seats, so the two seats'
values always sum to 1. It is fitted by :mod:`leaf_value` on a disjoint seed
space and committed as a JSON file with its fit report.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np

from ..envs.pettingzoo import first_player_of
from .ismcts import ISMCTSPolicy
from .phase1_features import Phase1Featurizer
from .policies import RandomPolicy

WEIGHTS = Path(__file__).parent / "weights"
LEAF_VALUE_FILE = "ismcts_v2_leaf_value.json"
ROLLOUTS = ("random", "snapshot")

# Public, seat-relative state features of the leaf evaluator. ``base``: the
# seat-safe linear state block named in issue #121 (the Phase 0 state block
# without its bias, plus the turn number). ``extended`` adds squared damage,
# the Forward power difference and both Deck sizes; :mod:`leaf_value` picks
# one of the two on its validation split.
LEAF_FEATURES = {
    "base": (
        "my_damage",
        "opp_damage",
        "forward_diff",
        "backup_diff",
        "hand_diff",
        "went_first",
        "is_my_turn",
        "turn",
    ),
    "extended": (
        "my_damage",
        "opp_damage",
        "forward_diff",
        "backup_diff",
        "hand_diff",
        "went_first",
        "is_my_turn",
        "turn",
        "my_damage_sq",
        "opp_damage_sq",
        "power_diff",
        "my_deck",
        "opp_deck",
    ),
}
ALL_LEAF_FEATURES = LEAF_FEATURES["extended"]


def _forward_power(game, player) -> int:
    return sum(game.power_of(f) for f in player.forwards if f.is_forward)


def leaf_features(game, seat: int) -> dict[str, float]:
    """Every candidate leaf feature of ``game`` from ``seat``'s view.

    All of them are public: damage, the number of cards in each zone, Forward
    power, who went first, whose turn it is and the turn number.
    """
    state = game.state
    mine = state.players[seat]
    theirs = state.players[1 - seat]
    lose = float(game.rules.damage_to_lose)
    my_damage = mine.damage / lose
    opp_damage = theirs.damage / lose
    return {
        "my_damage": my_damage,
        "opp_damage": opp_damage,
        "forward_diff": (len(mine.forwards) - len(theirs.forwards)) / 5.0,
        "backup_diff": (len(mine.backups) - len(theirs.backups)) / 5.0,
        "hand_diff": (len(mine.hand) - len(theirs.hand)) / 10.0,
        "went_first": float(first_player_of(game) == seat),
        "is_my_turn": float(state.turn_player == seat),
        "turn": min(state.turn, 40) / 20.0,
        "my_damage_sq": my_damage * my_damage,
        "opp_damage_sq": opp_damage * opp_damage,
        "power_diff": (_forward_power(game, mine) - _forward_power(game, theirs))
        / 20000.0,
        "my_deck": len(mine.deck) / 50.0,
        "opp_deck": len(theirs.deck) / 50.0,
    }


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class LeafEvaluator:
    """Symmetrised logistic P(win) over :func:`leaf_features`.

    ``value(game)`` is P(seat 0 wins) = (p(seat 0) + 1 - p(seat 1)) / 2,
    where p(s) = sigmoid(bias + w . x(s)) and x(s) is the feature vector from
    seat ``s``'s view.
    """

    def __init__(self, features, weights, bias: float, meta: dict | None = None):
        features = tuple(features)
        unknown = [f for f in features if f not in ALL_LEAF_FEATURES]
        if unknown:
            raise ValueError(f"unknown leaf features {unknown}")
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (len(features),) or not np.all(np.isfinite(weights)):
            raise ValueError("leaf evaluator weights must be finite, one per feature")
        if not math.isfinite(bias):
            raise ValueError("leaf evaluator bias must be finite")
        self.features = features
        self.weights = weights
        self.bias = float(bias)
        self.meta = dict(meta or {})

    def seat_probability(self, game, seat: int) -> float:
        x = leaf_features(game, seat)
        z = self.bias + sum(
            float(w) * x[name] for name, w in zip(self.features, self.weights)
        )
        return _sigmoid(z)

    def value(self, game) -> float:
        """P(seat 0 wins), symmetrised over the two seats."""
        return 0.5 * (
            self.seat_probability(game, 0) + 1.0 - self.seat_probability(game, 1)
        )

    def to_json(self) -> dict:
        return {
            "kind": "logistic_leaf_value",
            "features": list(self.features),
            "weights": [float(w) for w in self.weights],
            "bias": self.bias,
            **self.meta,
        }

    @classmethod
    def from_json(cls, data: dict) -> "LeafEvaluator":
        if data.get("kind") != "logistic_leaf_value":
            raise ValueError("not a logistic leaf-value file")
        meta = {
            k: v
            for k, v in data.items()
            if k not in ("kind", "features", "weights", "bias")
        }
        return cls(data["features"], data["weights"], data["bias"], meta)


def leaf_value_sha256(path: Path | str | None = None) -> str:
    path = Path(path) if path is not None else WEIGHTS / LEAF_VALUE_FILE
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_leaf_evaluator(path: Path | str | None = None, sha256: str | None = None):
    """Load the committed leaf evaluator; refuse a file whose SHA-256 is not
    ``sha256`` (when given)."""
    path = Path(path) if path is not None else WEIGHTS / LEAF_VALUE_FILE
    digest = leaf_value_sha256(path)
    if sha256 is not None and digest != sha256:
        raise ValueError(
            f"{path.name}: SHA-256 {digest} is not the registered {sha256}"
        )
    return LeafEvaluator.from_json(json.loads(path.read_text()))


class EpsilonGreedyLinearPolicy:
    """The committed snapshot's greedy linear policy with epsilon exploration.

    Scores every legal action with the Phase 1 features (``cards`` arm, the
    moving seat's view, ``reveal=forget`` as the env says) and plays the best
    (ties broken by the RNG); with probability ``epsilon`` it plays a
    uniformly random legal action instead. A single legal action is returned
    without drawing from the RNG. Used only inside simulations (arm A2).
    """

    name = "snapshot_epsilon"

    def __init__(self, weights, epsilon: float, seed: int | None = None) -> None:
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.weights = np.asarray(weights, dtype=np.float64)
        self.epsilon = float(epsilon)
        self.rng = random.Random(seed)

    @property
    def training(self) -> bool:
        return False

    def choose_index(self, env, seat: int) -> int:
        actions = env.legal_actions
        if len(actions) == 1:
            return 0
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(len(actions))
        feats = Phase1Featurizer(env.game, seat, env.reveal_modes[seat])
        q = np.stack([feats.phi(a) for a in actions]) @ self.weights
        best = np.flatnonzero(q >= q.max() - 1e-12)
        return int(best[self.rng.randrange(len(best))])

    def observe_outcome(self, *_args, **_kwargs) -> None:
        return None


class ISMCTSv2Policy(ISMCTSPolicy):
    """SO-ISMCTS with an informed rollout policy and/or a truncated rollout
    scored by a leaf evaluator (see the module docstring)."""

    name = "ismcts_v2"

    def __init__(
        self,
        *args,
        rollout: str = "random",
        rollout_weights=None,
        rollout_epsilon: float = 0.1,
        horizon: int | None = None,
        leaf_evaluator: LeafEvaluator | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        if rollout not in ROLLOUTS:
            raise ValueError(f"rollout must be one of {ROLLOUTS}")
        if rollout == "snapshot" and rollout_weights is None:
            raise ValueError("a snapshot rollout needs the snapshot weights")
        if (horizon is None) != (leaf_evaluator is None):
            raise ValueError("a rollout horizon needs a leaf evaluator, and back")
        if horizon is not None and horizon < 0:
            raise ValueError("horizon must be >= 0")
        self.rollout = rollout
        self.rollout_weights = (
            None
            if rollout_weights is None
            else np.asarray(rollout_weights, dtype=np.float64)
        )
        self.rollout_epsilon = float(rollout_epsilon)
        self.horizon = None if horizon is None else int(horizon)
        self.leaf_evaluator = leaf_evaluator
        self.stats["leaf_evaluations"] = 0
        self.stats["rollout_steps"] = 0

    def _rollout_policies(self, rng: random.Random):
        if self.rollout == "snapshot":
            return (
                EpsilonGreedyLinearPolicy(
                    self.rollout_weights, self.rollout_epsilon, rng.getrandbits(64)
                ),
                EpsilonGreedyLinearPolicy(
                    self.rollout_weights, self.rollout_epsilon, rng.getrandbits(64)
                ),
            )
        return (
            RandomPolicy(rng.getrandbits(64)),
            RandomPolicy(rng.getrandbits(64)),
        )

    def _rollout(self, sim, rng: random.Random, steps: int) -> tuple[int, float]:
        game = sim.game
        rollout = self._rollout_policies(rng)
        start = steps
        horizon = self.horizon
        while not game.over and steps < self.max_sim_steps:
            if horizon is not None and steps - start >= horizon:
                break
            seat = sim.possible_agents.index(sim.agent_selection)
            sim.step(rollout[seat].choose_index(sim, seat))
            steps += 1
        self.stats["rollout_steps"] += steps - start
        if game.over:
            winner = game.state.winner
            return steps, 0.5 if winner is None else float(winner == 0)
        if horizon is not None and steps - start >= horizon:
            self.stats["leaf_evaluations"] += 1
            return steps, self.leaf_evaluator.value(game)
        self.stats["rollout_truncations"] += 1
        return steps, 0.5
