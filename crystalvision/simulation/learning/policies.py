"""Policies over the base-action env (``action_mode="base"``)."""

from __future__ import annotations

import random

from ..engine.agents import RandomAgent
from ..engine.draws import pick
from ..envs.pettingzoo import PartyAdd, PartyDeclare, PartyStart


def play_out(env, policies, steps: int, limit: int) -> int:
    """Let ``policies`` play until the game is over or ``limit`` steps were made,
    ``steps`` of them before. Returns the steps so far. A policy of None makes no
    moves: it ends when that seat has to decide.

    ``env.advance`` plays the moves, so of PettingZoo's bookkeeping a policy may only
    read ``agent_selection``, and nobody any of it afterwards."""
    first, second = [
        policy.rng if type(policy) is RandomPolicy else None for policy in policies
    ]
    randomly = first is not None or second is not None
    while not env.over and steps < limit:
        if randomly:
            steps = env.random_moves(first, second, steps, limit)
            if env.over or steps >= limit:
                break
        if not env.count_actions():
            break
        seat = env.decision_player
        if policies[seat] is None:
            break
        env.agent_selection = env.possible_agents[seat]
        env.advance(policies[seat].choose_index(env, seat))
        steps += 1
    return steps


class RandomPolicy:
    """RandomAgent's choice rule on the env's base actions.

    Same distribution as ``RandomAgent.choose``: uniform over the legal
    actions after the lethal-block guard; payment is chosen by the env's
    payment agent (also a seeded RandomAgent). Sequential hand-limit
    discards picked uniformly give a uniform discard subset, as before.
    Sequential parties: PartyStart is weighted by the number of legal
    parties and then one party is picked uniformly and built member by
    member, so a party attack is as likely as under RandomAgent.
    """

    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self._party_plan: tuple[int, ...] | None = None

    def choose_index(self, env, seat: int) -> int:
        actions = env.legal_actions
        if self._party_plan is not None and env.party_picked is not None:
            return self._follow_party_plan(env, actions)
        narrowed = RandomAgent._avoid_lethal_pass(env.game, actions)
        parties = len(env.party_options)
        if narrowed is actions and not parties:
            # The usual case: the same draw as ``choice(actions)``, which
            # picks a position, without looking the action up again.
            return pick(self.rng, len(actions))
        if parties and any(isinstance(a, PartyStart) for a in narrowed):
            # The env bundles the engine's one-PartyAttack-per-party list
            # into one PartyStart; weight it by the parties it stands for
            # and pick one uniformly, so the choice is distributed exactly
            # like RandomAgent over the engine's full action list.
            weights = [parties if isinstance(a, PartyStart) else 1 for a in narrowed]
            choice = self.rng.choices(narrowed, weights)[0]
            if isinstance(choice, PartyStart):
                self._party_plan = self.rng.choice(env.party_options)
        else:
            choice = self.rng.choice(narrowed)
        return next(i for i, action in enumerate(actions) if action is choice)

    def _follow_party_plan(self, env, actions) -> int:
        picked = set(env.party_picked)
        remaining = [i for i in self._party_plan if i not in picked]
        for index, action in enumerate(actions):
            if remaining and isinstance(action, PartyAdd):
                if action.forward_index == remaining[0]:
                    return index
            elif not remaining and isinstance(action, PartyDeclare):
                self._party_plan = None
                return index
        raise RuntimeError(f"Party plan {self._party_plan} is not reachable")

    def observe_outcome(self, *_args, **_kwargs) -> None:
        return None
