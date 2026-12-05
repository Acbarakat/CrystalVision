"""Tests for the effect-duration and simple-card engine additions."""

from crystalvision.simulation.engine.abilities import has_keyword
from crystalvision.simulation.engine.actions import PlayCard
from crystalvision.simulation.engine.cards import load_card_database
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


def _end_turn(game):
    while game.state.phase.value != "end" and not game.over:
        actions = game.legal_actions()
        if not actions:
            break
        game.apply(actions[-1])


def test_grant_keyword_durations():
    game = _game()
    permanent = Permanent(load_card_database().get("1-014C"))
    from crystalvision.simulation.engine.abilities import LuaTarget

    lua_target = LuaTarget(game, permanent)
    turn = game.state.turn

    lua_target.grant_keyword("Haste")
    assert permanent.temporary_keywords["Haste"] == turn
    assert has_keyword(permanent, "Haste", turn)

    permanent.temporary_keywords.clear()
    lua_target.grant_keyword("Brave", "end_of_next_turn")
    assert has_keyword(permanent, "Brave", turn + 1)

    permanent.temporary_keywords.clear()
    lua_target.grant_keyword("First Strike", "permanent")
    assert has_keyword(permanent, "First Strike", turn + 99)

    permanent.temporary_keywords.clear()
    lua_target.grant_keyword("Freeze", "until_turn", until_turn=turn + 3)
    assert has_keyword(permanent, "Freeze", turn + 3)


def test_atomos_damage_equals_highest_own_forward():
    cards = load_card_database()
    game = _game()
    player = game.active_player()
    atomos = cards.get("3-074R")
    own = Permanent(cards.get("1-014C"), entered_turn=0)  # 6000 power
    target = Permanent(cards.get("1-014C"), entered_turn=0)
    player.hand = [atomos]
    player.backups = [Permanent(cards.get("1-100C")) for _ in range(4)]
    player.forwards = [own]
    game.state.players[1].forwards = [target]

    payment = game.canonical_payment(0)
    assert payment is not None
    # "Choose 1 Forward": pick the opponent's Forward (the default selector
    # prefers the controller's own, so select explicitly here).
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: next(
        (ref for ref in refs if ref.player == 1), refs[0] if refs else None
    )
    game.apply(PlayCard(0, payment))

    assert target.damage == 6000
    assert atomos in player.break_zone


def test_green_dragon_becomes_forward_until_end_of_turn():
    cards = load_card_database()
    game = _game()
    player = game.active_player()
    dragon = Permanent(cards.get("4-124C"))
    player.monsters = [dragon]
    player.backups = [Permanent(cards.get("1-153C"))]

    action = next(
        action
        for action in game.legal_actions()
        if getattr(action, "ability_id", "").endswith("lua-activated")
    )
    game.apply(action)

    assert dragon in player.forwards
    assert dragon not in player.monsters
    assert dragon.is_forward
    assert dragon.power == 7000

    # once per turn
    assert not [
        action
        for action in game.legal_actions()
        if getattr(action, "ability_id", "").endswith("lua-activated")
    ]

    _end_turn(game)

    assert dragon in player.monsters
    assert not dragon.is_forward
