"""Linear Q(s, a) = w . phi(s, a) with an every-visit Monte Carlo update.

The learner scores the env's base actions (payment is delegated to the
env's seeded RandomAgent payment choice). Decisions with a single legal
action are not learned from. After a game, each recorded decision's
target is ``gamma ** (steps to end) * reward`` with reward +1 win, -1 loss,
0 draw; weights move by a normalised LMS step toward it.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES, FEATURE_SIZE, action_features, state_features


class LinearQAgent:
    name = "linear_q"

    def __init__(
        self,
        seed: int | None = None,
        alpha: float = 0.05,
        gamma: float = 0.995,
        epsilon: float = 0.1,
        weights: np.ndarray | None = None,
        init: str = "zero",
    ) -> None:
        self.rng = random.Random(seed)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.training = True
        if weights is not None:
            self.w = np.asarray(weights, dtype=np.float64).copy()
        elif init == "random":
            self.w = np.random.default_rng(seed).normal(0, 0.01, FEATURE_SIZE)
        else:
            self.w = np.zeros(FEATURE_SIZE, dtype=np.float64)
        self._episode: list[np.ndarray] = []
        self.last_features: np.ndarray | None = None
        self.last_q: float | None = None

    # ------------------------------------------------------------------
    def q_values(self, env, seat: int) -> tuple[np.ndarray, np.ndarray]:
        base = state_features(env.game, seat)
        phis = np.stack(
            [action_features(env.game, seat, a, base) for a in env.legal_actions]
        )
        return phis, phis @ self.w

    def choose_index(self, env, seat: int) -> int:
        actions = env.legal_actions
        if len(actions) == 1:
            self.last_features = action_features(env.game, seat, actions[0])
            self.last_q = float(self.last_features @ self.w)
            return 0
        phis, q = self.q_values(env, seat)
        if not np.all(np.isfinite(q)):
            raise FloatingPointError(f"Non-finite Q-values: {q}")
        if self.training and self.rng.random() < self.epsilon:
            index = self.rng.randrange(len(actions))
        else:
            best = np.flatnonzero(q >= q.max() - 1e-12)
            index = int(best[self.rng.randrange(len(best))])
        self.last_features = phis[index]
        self.last_q = float(q[index])
        if self.training:
            self._episode.append(phis[index])
        return index

    def observe_outcome(self, reward: float) -> float:
        """Monte Carlo update at game end; returns the mean |TD error|."""
        if not self.training or not self._episode:
            self._episode = []
            return 0.0
        errors = []
        steps = len(self._episode)
        for k, phi in enumerate(self._episode):
            target = (self.gamma ** (steps - 1 - k)) * reward
            error = target - float(phi @ self.w)
            self.w += self.alpha * error * phi / max(1.0, float(phi @ phi))
            errors.append(abs(error))
        self._episode = []
        if not np.all(np.isfinite(self.w)):
            raise FloatingPointError("Non-finite weights after update")
        return float(np.mean(errors))

    # ------------------------------------------------------------------
    def weights_dict(self) -> dict[str, float]:
        return {name: float(v) for name, v in zip(FEATURE_NAMES, self.w)}

    def save(self, path: Path | str) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "features": list(FEATURE_NAMES),
                    "weights": self.weights_dict(),
                    "alpha": self.alpha,
                    "gamma": self.gamma,
                    "epsilon": self.epsilon,
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, path: Path | str, **kwargs) -> "LinearQAgent":
        data = json.loads(Path(path).read_text())
        if tuple(data["features"]) != FEATURE_NAMES:
            raise ValueError("Saved weights use a different feature schema")
        weights = np.array([data["weights"][n] for n in FEATURE_NAMES])
        return cls(weights=weights, **kwargs)
