"""Deck loading and dealing."""

import pytest

from crystalvision.simulation.decks import DECKS_DIR, load_deck, load_deck_codes

DECK_NAMES = sorted(path.stem for path in DECKS_DIR.glob("*.csv"))


@pytest.mark.parametrize("deck_name", DECK_NAMES)
def test_load_deck(deck_name):
    deck = load_deck(deck_name)

    assert len(deck) == 50
    assert deck.attrs["name"] == deck_name
    assert "code" in deck.columns
    assert deck["code"].notna().all()


def test_official_opus_i_starters_load_and_play():
    """All three official Opus I starter decks are 50 cards and playable."""
    from crystalvision.simulation.engine.agents import RandomAgent
    from crystalvision.simulation.engine.cards import deck_cards, load_card_database
    from crystalvision.simulation.engine.rules import Game, GameRules

    database = load_card_database()
    for name in ("2016_FFVII", "2016_FFX", "2016_FFXIII"):
        deck = load_deck(name)
        assert len(deck) == 50, name
        cards = deck_cards(deck["code"].tolist(), database)
        assert len(cards) == 50, name

        game = Game([cards, cards], seed=1, rules=GameRules(max_turns=50))
        game.play_out(RandomAgent(1))
        assert game.over, name


def test_load_deck_rejects_wrong_size(tmp_path):
    (tmp_path / "bad.csv").write_text("amount,code\n49,1-001C\n")

    with pytest.raises(ValueError, match="Expected 50 cards"):
        load_deck("bad", decks_dir=tmp_path)


def test_game_deals_opening_hands():
    from crystalvision.simulation.engine.cards import deck_cards
    from crystalvision.simulation.engine.rules import Game

    names = ("2016_FFVII", "2016_FFX")
    decks = [deck_cards(load_deck_codes(name)) for name in names]
    game = Game(decks, seed=1, auto_start=False)

    assert [len(player.hand) for player in game.state.players] == [5, 5]
    assert [len(player.deck) for player in game.state.players] == [45, 45]
