"""Compact (state, action) features for the linear Q baseline.

Every feature reads only what the acting seat may know (its own hand and
public zones), scaled to roughly [-1, 1] so weights are comparable.
``went_first`` and ``is_my_turn`` are separate features: the first is fixed
for a game, the second flips every turn.
"""

from __future__ import annotations

import numpy as np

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
from ..envs.pettingzoo import (
    DiscardOne,
    PartyAdd,
    PartyDeclare,
    PartyStart,
    first_player_of,
)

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


def state_features(game, seat: int) -> np.ndarray:
    """The state block of the feature vector (first 8 entries)."""
    state = game.state
    mine = state.players[seat]
    theirs = state.players[1 - seat]
    lose = float(game.rules.damage_to_lose)
    return np.array(
        [
            1.0,
            mine.damage / lose,
            theirs.damage / lose,
            (len(mine.forwards) - len(theirs.forwards)) / 5.0,
            (len(mine.backups) - len(theirs.backups)) / 5.0,
            (len(mine.hand) - len(theirs.hand)) / 10.0,
            float(first_player_of(game) == seat),
            float(state.turn_player == seat),
        ],
        dtype=np.float64,
    )


def _max_active_power(game, player) -> int:
    return max(
        (game.power_of(f) for f in player.forwards if not f.dull and f.is_forward),
        default=0,
    )


def action_features(game, seat: int, action, base=None) -> np.ndarray:
    """phi(s, a). ``base`` reuses a precomputed :func:`state_features`."""
    phi = np.zeros(FEATURE_SIZE, dtype=np.float64)
    phi[:8] = state_features(game, seat) if base is None else base
    state = game.state
    mine = state.players[seat]
    theirs = state.players[1 - seat]
    opp_damage = phi[2]

    if isinstance(action, PlayCard):
        card = mine.hand[action.hand_index]
        kind = card.card_type
        phi[8 + (0 if kind == "Forward" else 1 if kind == "Backup" else 2)] = 1.0
        phi[18] = card.cost / 7.0
        if kind == "Forward":
            phi[19] = (card.power - _max_active_power(game, theirs)) / 10000.0
    elif isinstance(action, Attack):
        phi[11] = 1.0
        attacker = mine.forwards[action.forward_index]
        phi[19] = (game.power_of(attacker) - _max_active_power(game, theirs)) / 10000.0
        phi[20] = opp_damage
    elif isinstance(action, (PartyAttack, PartyStart, PartyAdd, PartyDeclare)):
        # Sequential party actions score the party they lead to: the whole
        # candidate pool for PartyStart, the party so far for PartyAdd.
        phi[12] = 1.0
        total = sum(game.power_of(mine.forwards[i]) for i in action.forward_indices)
        phi[19] = (total - _max_active_power(game, theirs)) / 10000.0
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
    return phi
