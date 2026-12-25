"""Legal-action reuse: the list ``Game.apply`` settles on, and the filtered
list it validates against, match a full ``legal_actions()`` rebuild."""

import random

import pytest

pytest.importorskip("pettingzoo")

from crystalvision.simulation.engine.actions import (
    Attack,
    Block,
    DiscardToHandLimit,
    EndTurn,
    Pass,
    PlayCard,
)
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, IllegalAction
from crystalvision.simulation.learning.decks import random_opus1_deck, starter_decks
from crystalvision.simulation.learning.harness import play_game
from crystalvision.simulation.learning.policies import RandomPolicy

# Probes of each simple kind, offered or not, checked at every decision.
PROBES = (
    PlayCard(0),
    PlayCard(3),
    Attack(0),
    Block(0),
    Pass(),
    EndTurn(),
    DiscardToHandLimit((0,)),
)


def _same_kind(candidate, want) -> bool:
    if type(candidate) is not type(want):
        return False
    return not isinstance(want, PlayCard) or candidate.hand_index == want.hand_index


def _checked_games(monkeypatch, games):
    original = Game.take_settled_actions
    stats = {"decisions": 0, "settled": 0}

    def checking(self):
        settled = original(self)
        full = self.legal_actions()
        stats["decisions"] += 1
        if settled is not None:
            stats["settled"] += 1
            assert settled == full
        assert original(self) is None  # handed over once
        for want in (*PROBES, *full):
            expected = [c for c in full if _same_kind(c, want)]
            assert self._legal_actions(want) == expected, want
        return settled

    monkeypatch.setattr(Game, "take_settled_actions", checking)
    for decks, seed in games:
        play_game(decks, ("a", "b"), [RandomPolicy(seed), RandomPolicy(seed + 1)], seed)
    return stats


@pytest.mark.python_engine
def test_settled_and_filtered_actions_match_a_full_rebuild(monkeypatch):
    starters = starter_decks()
    database = load_card_database()
    rng = random.Random(7)
    games = [
        ({"a": starters["2016_FFVII"], "b": starters["2016_FFX"]}, 1),
        ({"a": starters["2016_FFXIII"], "b": starters["2016_FFVII"]}, 2),
    ]
    for seed in (3, 4):
        decks = {
            "a": random_opus1_deck(rng, database)[1],
            "b": random_opus1_deck(rng, database)[1],
        }
        games.append((decks, seed))
    stats = _checked_games(monkeypatch, games)
    assert stats["decisions"] > 100
    # Most decisions reuse the settled list instead of rebuilding it.
    assert stats["settled"] > stats["decisions"] // 2


def test_apply_still_rejects_actions_that_are_not_offered():
    starters = starter_decks()
    game = Game([starters["2016_FFVII"], starters["2016_FFX"]], seed=5)
    offered = game.legal_actions()
    assert Block(0) not in offered
    with pytest.raises(IllegalAction):
        game.apply(Block(0))
    hand = len(game.state.players[game.decision_player].hand)
    assert not any(isinstance(a, PlayCard) and a.hand_index == hand for a in offered)
    with pytest.raises(IllegalAction):
        game.apply(PlayCard(hand))
    assert game.legal_actions() == offered
