"""Compact (state, action) features for the linear Q baseline.

Every feature reads only what the acting seat may know (its own hand and
public zones), scaled to roughly [-1, 1] so weights are comparable.
``went_first`` and ``is_my_turn`` are separate features: the first is fixed
for a game, the second flips every turn.
"""

# ruff: noqa: F405
from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from .lazy import np
from .scores import zeros

from ..engine.abilities import ActivateAbility
from ..engine.actions import (
    Attack,
    Block,
    DiscardToHandLimit,
    EndTurn,
    PartyAttack,
    Pass,
    PlayCard,
)
from ..engine.flat.arrays import pointer
from ..engine.flat.layout import *  # noqa: F403
from ..envs.pettingzoo import (
    DiscardOne,
    PartyAdd,
    PartyDeclare,
    PartyStart,
    first_player_of,
)

if TYPE_CHECKING:
    from ..engine.rules import Game
    from ..engine.state import PlayerState

FEATURE_NAMES = (
    # state (same for every action in one decision; they carry the value)
    "bias",
    "my_damage",
    "opp_damage",
    "forward_diff",
    "backup_diff",
    "hand_diff",
    "went_first",
    "is_my_turn",
    # action type
    "play_forward",
    "play_backup",
    "play_summon",
    "attack",
    "party_attack",
    "block",
    "ability",
    "pass",
    "end_turn_with_attack",
    "discard",
    # action detail
    "card_cost",
    "power_margin",
    "attack_x_opp_damage",
)
FEATURE_SIZE = len(FEATURE_NAMES)


def state_values(game: Game, seat: int) -> list[float]:
    """The state block of the feature vector (first 8 entries)."""
    state = game.state
    mine = state.players[seat]
    theirs = state.players[1 - seat]
    lose = float(game.rules.damage_to_lose)
    return [
        1.0,
        mine.damage / lose,
        theirs.damage / lose,
        (len(mine.forwards) - len(theirs.forwards)) / 5.0,
        (len(mine.backups) - len(theirs.backups)) / 5.0,
        (len(mine.hand) - len(theirs.hand)) / 10.0,
        float(first_player_of(game) == seat),
        float(state.turn_player == seat),
    ]


def state_features(game: Game, seat: int) -> np.ndarray:
    """:func:`state_values` as an array."""
    return np.array(state_values(game, seat), dtype=np.float64)


def _max_active_power(game: Game, player: PlayerState) -> int:
    best = None
    for f in player.forwards:
        if not f.dull and f.is_forward:
            power = game.power_of(f)
            if best is None or power > best:
                best = power
    return 0 if best is None else best


def action_rows(game: Game, seat: int, actions, base=None) -> list[list[float]]:
    """phi(s, a) of every action of one decision, as plain lists.

    ``base`` reuses precomputed :func:`state_values`.
    """
    base = state_values(game, seat) if base is None else [float(v) for v in base]
    blank = base + [0.0] * (FEATURE_SIZE - 8)
    state = game.state
    mine = state.players[seat]
    theirs = state.players[1 - seat]
    opp_damage = base[2]
    opp_power = None  # their strongest active Forward, once an action needs it
    rows = []
    for action in actions:
        phi = blank.copy()
        rows.append(phi)
        if isinstance(action, PlayCard):
            card = mine.hand[action.hand_index]
            kind = card.card_type
            phi[8 + (0 if kind == "Forward" else 1 if kind == "Backup" else 2)] = 1.0
            phi[18] = card.cost / 7.0
            if kind == "Forward":
                if opp_power is None:
                    opp_power = _max_active_power(game, theirs)
                phi[19] = (card.power - opp_power) / 10000.0
        elif isinstance(action, Attack):
            phi[11] = 1.0
            attacker = mine.forwards[action.forward_index]
            if opp_power is None:
                opp_power = _max_active_power(game, theirs)
            phi[19] = (game.power_of(attacker) - opp_power) / 10000.0
            phi[20] = opp_damage
        elif isinstance(action, (PartyAttack, PartyStart, PartyAdd, PartyDeclare)):
            # Sequential party actions score the party they lead to: the whole
            # candidate pool for PartyStart, the party so far for PartyAdd.
            phi[12] = 1.0
            total = sum(
                [game.power_of(mine.forwards[i]) for i in action.forward_indices]
            )
            if opp_power is None:
                opp_power = _max_active_power(game, theirs)
            phi[19] = (total - opp_power) / 10000.0
            phi[20] = opp_damage
        elif isinstance(action, Block):
            phi[13] = 1.0
            blocker = mine.forwards[action.forward_index]
            attacker = state.attacker
            if attacker is not None:
                phi[19] = (game.power_of(blocker) - game.power_of(attacker)) / 10000.0
        elif isinstance(action, ActivateAbility):
            phi[14] = 1.0
        elif isinstance(action, Pass):
            phi[15] = 1.0
        elif isinstance(action, EndTurn):
            phi[15] = 1.0
            if game._attack_actions():
                phi[16] = 1.0
        elif isinstance(action, (DiscardOne, DiscardToHandLimit)):
            phi[17] = 1.0
            if isinstance(action, DiscardOne):
                phi[18] = mine.hand[action.hand_index].cost / 7.0
    return rows


def fill_rows(out, facts: array) -> None:
    """:func:`action_rows` of what ``env.facts`` says, written into ``out``, which is
    all 0."""
    X = pointer(facts)
    w, lose = X_SIZE, float(X[X_DAMAGE_LIMIT])
    for row in range(X[X_NCHOICES]):
        out[row, 0] = 1.0
        out[row, 1] = X[X_MY_DAMAGE] / lose
        out[row, 2] = X[X_THEIR_DAMAGE] / lose
        out[row, 3] = X[X_FORWARDS] / 5.0
        out[row, 4] = X[X_BACKUPS] / 5.0
        out[row, 5] = X[X_HAND] / 10.0
        out[row, 6] = X[X_WENT_FIRST]
        out[row, 7] = X[X_MY_TURN]
        kind = X[w + W_KIND]
        out[row, 18] = X[w + W_COST] / 7.0
        out[row, 19] = X[w + W_MARGIN] / 10000.0
        if kind == DO_PLAY:
            out[row, 8 + min(X[w + W_TYPE], 2)] = 1.0
        elif kind == DO_ATTACK or kind == DO_PARTY:
            out[row, 11 if kind == DO_ATTACK else 12] = 1.0
            out[row, 20] = out[row, 2]
        elif kind == DO_BLOCK:
            out[row, 13] = 1.0
        elif kind == DO_ABILITY:
            out[row, 14] = 1.0
        elif kind == DO_DISCARD:
            out[row, 17] = 1.0
        else:
            out[row, 15] = 1.0
            if kind == DO_END_TURN:
                out[row, 16] = X[w + W_TYPE]
        w += W_SIZE


def decision_features(env, seat: int) -> np.ndarray:
    """phi(s, a) of every current action of ``env``, one per row."""
    return np.asarray(feature_rows(env, seat))


def feature_rows(env, seat: int) -> memoryview:
    """:func:`decision_features` without numpy."""
    facts = env.facts(seat)
    if facts is None:
        found = action_rows(env.game, seat, env.legal_actions)
        out = zeros(len(found), FEATURE_SIZE)
        for row, values in enumerate(found):
            for column, value in enumerate(values):
                out[row, column] = value
        return out
    out = zeros(facts[X_NCHOICES], FEATURE_SIZE)
    fill_rows(out, facts)
    return out


def action_features(game: Game, seat: int, action, base=None) -> np.ndarray:
    """phi(s, a) of one action. ``base``: see :func:`action_rows`."""
    return np.array(action_rows(game, seat, (action,), base)[0], dtype=np.float64)
