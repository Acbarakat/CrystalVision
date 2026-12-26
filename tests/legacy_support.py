"""Shared helpers for the Legacy Collection (Re-*) real-engine tests (#66).

``lc("12-002H")`` is the ``Re-*`` printing of that original card, so every test
puts the Legacy Collection code through the real engine. Scripts are filed
under the original code; the printing reaches them through the alias map.
"""

from __future__ import annotations

from .opus4_support import *  # noqa: F401,F403
from .opus4_support import CARDS, card, cast, enter, put, settle

# original code -> Re-* printing code
LEGACY = {
    made.canonical_code or made.rules_code: made.code
    for made in CARDS
    if made.code.startswith("Re-")
}


def lc(original):
    """The Legacy Collection printing of ``original``."""
    return card(LEGACY[original])


def play_in(game, original, player=0, **kwargs):
    """Put the Re-* printing onto the field without its entry triggers."""
    return put(game, lc(original), player, **kwargs)


def arrive(game, original, player=0):
    """The Re-* printing enters the field and its triggers resolve."""
    permanent = enter(game, lc(original), player)
    settle(game)
    return permanent


def summon(game, original, player=0):
    """Cast the Re-* printing of a Summon."""
    return cast(game, lc(original), player)


def hand(game, player=0):
    return [made.name for made in game.state.players[player].hand]


def zone(game, player=0):
    return [made.name for made in game.state.players[player].break_zone]


def field(game, player=0):
    side = game.state.players[player]
    return [p.card.name for p in (*side.forwards, *side.backups, *side.monsters)]
