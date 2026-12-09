"""Policies over the base-action env (``action_mode="base"``)."""

from __future__ import annotations

import random

from ..engine.agents import RandomAgent


class RandomPolicy:
    """RandomAgent's choice rule on the env's base actions.

    Same distribution as ``RandomAgent.choose``: uniform over the legal
    actions after the lethal-block guard; payment is chosen by the env's
    payment agent (also a seeded RandomAgent). Sequential hand-limit
    discards picked uniformly give a uniform discard subset, as before.
    """

    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)

    def choose_index(self, env, seat: int) -> int:
        actions = env.legal_actions
        narrowed = RandomAgent._avoid_lethal_pass(env.game, list(actions))
        choice = self.rng.choice(narrowed)
        return next(i for i, action in enumerate(actions) if action is choice)

    def observe_outcome(self, *_args, **_kwargs) -> None:
        return None
