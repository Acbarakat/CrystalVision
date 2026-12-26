"""EX Bursts of the Opus IV cards whose burst is a search (issue #37).

The EX Bursts that target or discard are tested beside their cards.
"""

from __future__ import annotations

import pytest

from .opus4_support import (
    card,
    codes,
    deck,
    ex_burst,
    new_game,
    no,
    vanilla,
)

SEARCHES = {
    "4-004H": "4-021L",  # Sabin
    "4-022R": "4-020R",  # Marche
    "4-025H": "4-124C",  # a Monster
    "4-044R": "4-047R",  # Cid Randell / Remedi
    "4-068H": "4-052C",  # Alexander
    "4-075H": "4-075H",  # Vincent
    "4-099C": vanilla("Soldier", name="Deepground Soldier"),
    "4-110R": vanilla("Dragoon", job="Dragoon"),
    "4-120R": "4-098H",  # Job (Tsviets)
    "4-131R": "4-132R",  # Tonberries
    "4-134C": vanilla("Unit", job="Standard Unit"),
    "4-147H": "4-124C",  # a Monster
}


@pytest.mark.parametrize("code", sorted(SEARCHES))
def test_ex_burst_searches(code):
    assert card(code).ex_burst
    game = new_game()
    [wanted] = deck(game, SEARCHES[code])
    assert ex_burst(game, code)
    assert game.state.players[0].hand == [wanted]


@pytest.mark.parametrize("code", sorted(set(SEARCHES) - {"4-147H"}))
def test_ex_burst_search_is_optional(code):
    game = new_game()
    deck(game, SEARCHES[code])
    no(game)
    ex_burst(game, code)
    assert not codes(game.state.players[0].hand)
