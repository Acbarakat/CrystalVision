"""Smoke tests for the FFTCG simulation scaffolding."""

import pytest

from crystalvision.simulation.decks import DECKS_DIR, load_deck
from crystalvision.simulation.game import Game

DECK_NAMES = sorted(path.stem for path in DECKS_DIR.glob("*.csv"))


@pytest.mark.parametrize("deck_name", DECK_NAMES)
def test_load_deck(deck_name):
    deck = load_deck(deck_name)

    assert len(deck) == 50
    assert deck.attrs["name"] == deck_name
    assert "code" in deck.columns
    assert deck["code"].notna().all()


def test_load_deck_rejects_wrong_size(tmp_path):
    (tmp_path / "bad.csv").write_text("amount,code\n49,1-001C\n")

    with pytest.raises(ValueError, match="Expected 50 cards"):
        load_deck("bad", decks_dir=tmp_path)


def test_game_deals_opening_hands():
    game = Game(
        num_players=2,
        decks=[load_deck("2016_FFVII"), load_deck("2016_FFX")],
    )

    state, player_id = game.init_game()

    assert player_id == 0
    assert [len(player.hand) for player in game.players] == [5, 5]
    assert state["num_players"] == 2
    assert "hand" in state and "deck" in state
