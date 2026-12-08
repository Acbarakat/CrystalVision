"""Explicit, player-selected CP payment rules."""

import pytest

from crystalvision.simulation.engine.actions import Payment, PlayCard
from crystalvision.simulation.engine.cards import Card
from crystalvision.simulation.engine.rules import Game, GameRules, IllegalAction
from crystalvision.simulation.engine.state import Permanent


def make_card(code, element="Fire", cost=0, card_type="Forward"):
    return Card(code, code, (element,), cost, 1000, card_type)


def make_game():
    filler = make_card("FILLER")
    return Game(
        [[filler] * 30, [filler] * 30],
        seed=2,
        rules=GameRules(starting_hand=0),
    )


def test_play_requires_payment_declaration_and_invalid_payment_is_atomic():
    game = make_game()
    player = game.active_player()
    player.hand = [make_card("PLAY", cost=1)]
    player.backups = [Permanent(make_card("BACKUP", cost=0, card_type="Backup"))]
    before_hand = list(player.hand)
    before_backups = [(backup.card, backup.dull) for backup in player.backups]
    before_field = list(player.forwards)

    with pytest.raises(IllegalAction, match="Payment must be selected"):
        game.apply(PlayCard(0))

    invalid = Payment(
        backups=(0,), backup_elements=("Fire",), spent_cp=("Fire", "Fire")
    )
    with pytest.raises(IllegalAction, match="Cannot pay"):
        game.apply(PlayCard(0, invalid))

    assert player.hand == before_hand
    assert [(backup.card, backup.dull) for backup in player.backups] == before_backups
    assert player.forwards == before_field


def test_discard_generates_two_cp_and_unspent_cp_expires():
    game = make_game()
    player = game.active_player()
    playable = make_card("PLAY", element="Fire", cost=1)
    discard = make_card("DISCARD", element="Ice")
    player.hand = [playable, discard]
    player.backups = [
        Permanent(make_card("BACKUP", element="Fire", card_type="Backup"))
    ]
    payment = Payment(
        backups=(0,),
        discards=(1,),
        backup_elements=("Fire",),
        discard_elements=("Ice",),
        spent_cp=("Fire",),
    )

    assert game.can_pay(playable, payment, hand_index=0)
    assert game._cp_from_payment(player, payment) == ["Fire", "Ice", "Ice"]
    game.apply(PlayCard(0, payment))

    assert player.hand == []
    assert player.backups[0].dull
    assert "DISCARD" in [card.code for card in player.break_zone]
    assert [forward.card.code for forward in player.forwards] == ["PLAY"]


def test_four_cp_fire_play_from_fire_and_earth_discards_in_showdown():
    from crystalvision.simulate import _deal_showdown_damage
    from crystalvision.simulation.engine.cards import load_card_database

    filler = make_card("FILLER")
    game = Game(
        [[filler] * 30, [filler] * 30],
        seed=2,
        rules=GameRules(starting_hand=0),
        auto_start=False,
    )
    player = game.active_player()
    playable = load_card_database().get("1-020R")  # Fang, 4 CP Fire Forward
    player.hand = [
        playable,
        make_card("FIRE-DISCARD", element="Fire"),
        make_card("EARTH-DISCARD", element="Earth"),
    ]
    _deal_showdown_damage(game)
    game.start()
    payment = Payment(
        discards=(1, 2),
        discard_elements=("Fire", "Earth"),
        spent_cp=("Fire", "Fire", "Earth", "Earth"),
    )

    assert [state.damage for state in game.state.players] == [6, 6]
    assert game.can_pay(playable, payment, hand_index=0)
    assert game._cp_from_payment(player, payment) == [
        "Fire",
        "Fire",
        "Earth",
        "Earth",
    ]
    game.apply(PlayCard(0, payment))

    assert "1-020R" in [forward.card.code for forward in player.forwards]
    assert {card.code for card in player.break_zone} >= {
        "FIRE-DISCARD",
        "EARTH-DISCARD",
    }
    assert player.damage == 6


def test_payment_requires_exact_spend_and_element_coverage():
    game = make_game()
    player = game.active_player()
    multi = Card("MULTI", "Multi", ("Fire", "Earth"), 2, 5000, "Forward")
    player.hand = [multi]
    player.backups = [
        Permanent(make_card("FIRE-BK", "Fire", card_type="Backup")),
        Permanent(make_card("EARTH-BK", "Earth", card_type="Backup")),
    ]

    assert not game.can_pay(
        multi,
        Payment(
            backups=(0, 1),
            backup_elements=("Fire", "Earth"),
            spent_cp=("Fire",),
        ),
        hand_index=0,
    )
    assert game.can_pay(
        multi,
        Payment(
            backups=(0, 1),
            backup_elements=("Fire", "Earth"),
            spent_cp=("Fire", "Earth"),
        ),
        hand_index=0,
    )


def test_light_dark_cards_cannot_be_cp_discard_sources():
    game = make_game()
    player = game.active_player()
    playable = make_card("PLAY", cost=2)
    player.hand = [playable, make_card("DARK", element="Dark")]
    payment = Payment(
        discards=(1,), discard_elements=("Dark",), spent_cp=("Dark", "Dark")
    )

    assert not game.can_pay(playable, payment, hand_index=0)


def test_random_agent_returns_concrete_payment_for_play():
    from crystalvision.simulation.engine.agents import RandomAgent

    game = make_game()
    player = game.active_player()
    player.hand = [make_card("PLAY", cost=1)]
    player.backups = [Permanent(make_card("BACKUP", card_type="Backup"))]

    action = RandomAgent(seed=4).choose(game, game.legal_actions())

    assert isinstance(action, PlayCard)
    assert action.payment is not None
    assert game.can_pay_action(action, action.payment)
