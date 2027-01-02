"""Linear Q(s, a) = w . phi(s, a) with an every-visit Monte Carlo update.

The learner scores the env's base actions (payment is delegated to the
env's seeded RandomAgent payment choice). Decisions with a single legal
action are not learned from. After a game, each recorded decision's
target is ``gamma ** (steps to end) * reward`` with reward +1 win, -1 loss,
0 draw; weights move by a normalised LMS step toward it.

TD(LAMBDA): with ``td_lambda`` set (the separate new-learner track's
``learning.phase_td`` runner, lambda 0.8 there), the Monte Carlo target
is replaced by the offline lambda-return over the same recorded
decision sequence: targets are computed once at game end from the
pre-update weights, then the same normalised LMS steps (and weight
averaging) are applied in the same order. ``td_lambda=1`` reproduces
the Monte Carlo targets exactly and ``td_lambda=0`` is the one-step
TD target. The default ``td_lambda=None`` is the Monte Carlo learner.

STABILIZATION (all opt-in; the defaults reproduce the original learner):
- Weight averaging: maintain running average of weights for evaluation
- Alpha decay: learning rate decreases over time (measured harmful in
  Phase 0; leave it ``None``)
- Epsilon schedule: exploration falls linearly from ``epsilon`` to
  ``epsilon_final`` over the first ``epsilon_decay_games`` training games
- Every-visit MC update with gamma-discounted returns
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from .lazy import np

from .features import FEATURE_NAMES, FEATURE_SIZE, decision_features, feature_rows


def best_indices(values: list[float]) -> list[int]:
    """The positions of the highest values, equal ones up to rounding: for a few
    numbers faster than ``np.flatnonzero(values >= values.max() - 1e-12)``."""
    least, found = max(values) - 1e-12, []
    for index, value in enumerate(values):
        if value >= least:
            found.append(index)
    return found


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
        alpha_decay: float | None = None,
        weight_average: bool = False,
        avg_beta: float = 0.001,
        epsilon_final: float | None = None,
        epsilon_decay_games: int = 0,
        td_lambda: float | None = None,
    ) -> None:
        if td_lambda is not None and not 0.0 <= td_lambda <= 1.0:
            raise ValueError("td_lambda must be None or within [0, 1]")
        self.rng = random.Random(seed)
        self.td_lambda = td_lambda
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.training = True
        self.alpha_decay = alpha_decay
        self.weight_average = weight_average
        self.avg_beta = avg_beta  # EMA beta for weight averaging
        self.epsilon_final = epsilon_final
        self.epsilon_decay_games = epsilon_decay_games
        # Weight averaging: maintain running average of weights
        if weight_average:
            self.w_avg = np.zeros(FEATURE_SIZE, dtype=np.float64)
        else:
            self.w_avg = None
        if weights is not None:
            self.w = np.asarray(weights, dtype=np.float64).copy()
            if self.w_avg is not None:
                self.w_avg = self.w.copy()
        elif init == "random":
            self.w = np.random.default_rng(seed).normal(0, 0.01, FEATURE_SIZE)
            if self.w_avg is not None:
                self.w_avg = self.w.copy()
        else:
            self.w = np.zeros(FEATURE_SIZE, dtype=np.float64)
            if self.w_avg is not None:
                self.w_avg = self.w.copy()
        # Training games with at least one recorded decision (one MC update
        # each); drives alpha decay and the epsilon schedule.
        self.update_count = 0
        self._episode: list[np.ndarray] = []
        self.last_features: np.ndarray | None = None
        self.last_q: float | None = None

    #: ``decision_features`` without numpy
    rows = staticmethod(feature_rows)

    # ------------------------------------------------------------------
    def decision_features(self, env, seat: int) -> np.ndarray:
        """phi(s, a) of every current action, one per row."""
        return decision_features(env, seat)

    def q_values(
        self, env, seat: int, avg_weights: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Q-values using either actual or averaged weights."""
        phis = self.decision_features(env, seat)
        weights = avg_weights if avg_weights is not None else self.w
        return phis, phis @ weights

    def _average_weights(self) -> None:
        """Update exponential moving average of weights after each MC update."""
        if self.w_avg is not None:
            self.w_avg = self.avg_beta * self.w + (1.0 - self.avg_beta) * self.w_avg

    def current_epsilon(self) -> float:
        """Exploration rate for the next training decision.

        Without a schedule this is ``epsilon``.  With one it falls linearly
        from ``epsilon`` to ``epsilon_final`` over the first
        ``epsilon_decay_games`` learned-from games, then stays there.
        """
        if self.epsilon_final is None or self.epsilon_decay_games <= 0:
            return self.epsilon
        frac = min(1.0, self.update_count / self.epsilon_decay_games)
        return self.epsilon + frac * (self.epsilon_final - self.epsilon)

    # ------------------------------------------------------------------
    def choose_index(self, env, seat: int) -> int:
        count = env.count_actions()
        if count == 1:
            self.last_features = self.decision_features(env, seat)[0]
            self.last_q = float(self.last_features @ self.w)
            return 0
        phis, q = self.q_values(env, seat)
        values = q.tolist()
        if not all(map(math.isfinite, values)):
            raise FloatingPointError(f"Non-finite Q-values: {q}")
        if self.training and self.rng.random() < self.current_epsilon():
            index = self.rng.randrange(count)
        else:
            # Use averaged weights for evaluation if enabled
            if self.weight_average and self.w_avg is not None:
                # Same features (the state has not changed), averaged weights.
                best = best_indices((phis @ self.w_avg).tolist())
            else:
                best = best_indices(values)
            index = best[self.rng.randrange(len(best))]
        self.last_features = phis[index]
        self.last_q = values[index]
        if self.training:
            self._episode.append(phis[index])
            # Apply weight averaging after each decision when training
            if self.weight_average:
                self._average_weights()
        return index

    @staticmethod
    def _lambda_return_targets(q_values, reward: float, gamma: float, lam: float):
        """Offline TD(lambda) targets for one recorded episode.

        ``q_values[k]`` is Q of the k-th recorded decision under the
        pre-update weights. Intermediate rewards are 0 and the terminal
        reward arrives after the last decision, so the n-step return
        from decision ``k`` (``m = steps - k`` decisions remain) is
        ``gamma ** n * q_values[k + n]`` for ``n < m`` and
        ``gamma ** (m - 1) * reward`` for ``n == m``. The lambda-return
        weights these by ``(1 - lam) * lam ** (n - 1)`` and
        ``lam ** (m - 1)`` respectively (weights sum to 1).
        """
        steps = len(q_values)
        targets = []
        for k in range(steps):
            m = steps - k
            boot = sum(
                (lam ** (n - 1)) * (gamma**n) * q_values[k + n] for n in range(1, m)
            )
            targets.append(
                (1.0 - lam) * boot + (lam ** (m - 1)) * (gamma ** (m - 1)) * reward
            )
        return targets

    def observe_outcome(self, reward: float) -> float:
        """Monte Carlo update at game end; returns the mean |TD error|.

        With ``td_lambda`` set the per-decision target is the offline
        lambda-return (:meth:`_lambda_return_targets`) instead of the
        Monte Carlo return; the update itself is unchanged.
        """
        if not self.training or not self._episode:
            self._episode = []
            return 0.0
        self.update_count += 1
        # Apply alpha decay based on total update count
        current_alpha = self.alpha
        if self.alpha_decay is not None:
            # Decay: alpha / (1 + beta * update_count)
            current_alpha = self.alpha / (1.0 + self.avg_beta * self.update_count)
        steps = len(self._episode)
        if self.td_lambda is None:
            targets = [(self.gamma ** (steps - 1 - k)) * reward for k in range(steps)]
        else:
            q0 = [float(phi @ self.w) for phi in self._episode]
            targets = self._lambda_return_targets(
                q0, reward, self.gamma, self.td_lambda
            )
        errors = []
        for phi, target in zip(self._episode, targets):
            error = target - float(phi @ self.w)
            self.w += current_alpha * error * phi / max(1.0, float(phi @ phi))
            # Update weight averaging after each weight update
            if self.weight_average:
                self._average_weights()
            errors.append(abs(error))
        self._episode = []
        if not np.all(np.isfinite(self.w)):
            raise FloatingPointError("Non-finite weights after update")
        return float(np.mean(errors))

    # ------------------------------------------------------------------
    @classmethod
    def feature_names(cls) -> tuple[str, ...]:
        """Names of phi's entries; a learner with other features overrides
        this, and save / load follow it."""
        return FEATURE_NAMES

    def weights_dict(self) -> dict[str, float]:
        return {name: float(v) for name, v in zip(self.feature_names(), self.w)}

    def weights_avg_dict(self) -> dict[str, float] | None:
        """EMA weights by feature name, or None when averaging is off."""
        if self.w_avg is None:
            return None
        return {name: float(v) for name, v in zip(self.feature_names(), self.w_avg)}

    def save(self, path: Path | str) -> None:
        """Write raw ``weights`` and the evaluation ``weights_avg``.

        With ``weight_average`` on, evaluation uses ``w_avg``, so a
        checkpoint that kept only the raw ``w`` cannot reproduce its win
        rate.  ``weights_avg`` is ``null`` when averaging is off.
        """
        Path(path).write_text(
            json.dumps(
                {
                    "features": list(self.feature_names()),
                    "weights": self.weights_dict(),
                    "weights_avg": self.weights_avg_dict(),
                    "alpha": self.alpha,
                    "gamma": self.gamma,
                    "epsilon": self.epsilon,
                    "alpha_decay": self.alpha_decay,
                    "weight_average": self.weight_average,
                    "avg_beta": self.avg_beta,
                    "epsilon_final": self.epsilon_final,
                    "epsilon_decay_games": self.epsilon_decay_games,
                    "td_lambda": self.td_lambda,
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, path: Path | str, **kwargs) -> "LinearQAgent":
        data = json.loads(Path(path).read_text())
        names = cls.feature_names()
        if tuple(data["features"]) != names:
            raise ValueError("Saved weights use a different feature schema")
        weights = np.array([data["weights"][n] for n in names])
        # Restore the saved hyperparameters unless the caller overrides them
        # (files from before a field existed get the old default).
        kwargs.setdefault("alpha", data.get("alpha", 0.05))
        kwargs.setdefault("gamma", data.get("gamma", 0.995))
        kwargs.setdefault("epsilon", data.get("epsilon", 0.1))
        kwargs.setdefault("alpha_decay", data.get("alpha_decay"))
        kwargs.setdefault("weight_average", data.get("weight_average", False))
        kwargs.setdefault("avg_beta", data.get("avg_beta", 0.001))
        kwargs.setdefault("epsilon_final", data.get("epsilon_final"))
        kwargs.setdefault("epsilon_decay_games", data.get("epsilon_decay_games", 0))
        kwargs.setdefault("td_lambda", data.get("td_lambda"))
        agent = cls(weights=weights, **kwargs)
        # Restore the saved EMA.  Without one (a file from before
        # ``weights_avg`` existed, or ``null`` because averaging was off)
        # ``w_avg`` stays as built: None, or the raw ``w`` if the caller
        # turns ``weight_average`` on.
        saved_avg = data.get("weights_avg")
        if agent.weight_average and saved_avg is not None:
            agent.w_avg = np.array([saved_avg[n] for n in names], dtype=np.float64)
        return agent
