"""Focused ability framework tests using cards from the committed FFTCG CSV."""

from crystalvision.simulation.engine.abilities import (
    AbilityDefinition,
    ActivateAbility,
    CardAttacked,
    TRIGGERED_ABILITIES,
)
from crystalvision.simulation.engine.actions import Attack, PlayCard
from crystalvision.simulation.engine.cards import Card, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.state import Permanent


def _game():
    cards = load_card_database()
    filler = cards.get("1-014C")
    return Game(
        [[filler] * 30, [filler] * 30],
        seed=3,
        rules=GameRules(starting_hand=0),
    )


def test_geomancer_enters_and_grants_brave_to_selected_forward():
    cards = load_card_database()
    assert "choose 1 Forward" in cards.get("1-115C").text
    game = _game()
    active, opponent = game.state.players
    active.hand = [cards.get("1-115C")]
    active.backups = [
        Permanent(cards.get("1-105C")),
        Permanent(cards.get("1-111C")),
    ]
    active.forwards = [Permanent(cards.get("1-014C"), entered_turn=0)]
    opponent.forwards = [Permanent(cards.get("1-029C"), entered_turn=0)]
    game.ability_resolver.target_selector = lambda _g, _p, _s, targets: targets[-1]

    payment = next(
        payment for payment in game.payment_options(0) if len(payment.backups) == 2
    )
    game.apply(PlayCard(0, payment))

    target = opponent.forwards[0]
    assert target.temporary_keywords["Brave"] == game.state.turn


def test_red_mage_activated_ability_pays_cp_and_dulls_source():
    cards = load_card_database()
    assert "《雷》《ダル》" in cards.get("1-121C").text
    game = _game()
    active, opponent = game.state.players
    active.backups = [
        Permanent(cards.get("1-121C")),
        Permanent(cards.get("1-130C")),
    ]
    opponent.forwards = [Permanent(cards.get("1-014C"), entered_turn=0)]

    action = next(
        action for action in game.legal_actions() if isinstance(action, ActivateAbility)
    )
    assert action.payment is None
    payment = next(
        payment
        for payment in game.payment_options_for_action(action)
        if payment.backups == (1,)
    )
    from dataclasses import replace

    game.apply(replace(action, payment=payment))

    assert active.backups[0].dull
    assert active.backups[1].dull
    assert opponent.forwards[0].temporary_keywords["Haste"] == game.state.turn


def test_samurai_brave_static_keyword_keeps_it_active_when_attacking():
    cards = load_card_database()
    assert "Brave" in cards.get("1-014C").text
    game = _game()
    samurai = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [samurai]

    game.apply(Attack(0))

    assert not samurai.dull


def test_activated_actions_supports_non_targeting_ability(monkeypatch):
    from crystalvision.simulation.engine import abilities

    game = _game()
    source = Permanent(load_card_database().get("1-121C"))
    game.state.players[0].backups = [source]
    definition = AbilityDefinition(
        id="TEST:noop",
        card_code=source.card.code,
        effect=lambda *_args: None,
    )
    monkeypatch.setitem(abilities.ACTIVATED_ABILITIES, definition.id, definition)

    actions = [
        action
        for action in abilities.activated_actions(game)
        if action.ability_id == definition.id
    ]

    assert actions
    assert all(action.target is None for action in actions)


def test_trigger_collection_is_apnap_and_stack_resolution_is_lifo(monkeypatch):
    game = _game()
    order = []
    first_card = Card("TEST-TP", "Turn player trigger", ("Fire",), 1, 1000, "Forward")
    second_card = Card(
        "TEST-NTP", "Non-turn player trigger", ("Ice",), 1, 1000, "Forward"
    )
    game.state.players[0].forwards = [Permanent(first_card)]
    game.state.players[1].forwards = [Permanent(second_card)]

    def log_controller(_game, controller, _source, _target):
        order.append(controller)

    for card in (first_card, second_card):
        definition = AbilityDefinition(
            id=f"{card.code}:test",
            card_code=card.code,
            trigger=CardAttacked,
            trigger_source_only=False,
            effect=log_controller,
        )
        monkeypatch.setitem(TRIGGERED_ABILITIES, definition.id, definition)

    game.ability_resolver.collect(
        game, CardAttacked(1, game.state.players[1].forwards[0])
    )
    game.ability_resolver.resolve_all(game)

    # Turn-player triggers are added first, then non-turn-player triggers;
    # stack resolution therefore runs non-turn-player triggers first.
    assert order == [1, 0]
