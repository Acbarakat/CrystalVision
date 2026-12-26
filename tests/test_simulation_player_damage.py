"""1-055C Dark Knight and the shared player-damage Lua API."""

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import (
    CardEnteredField,
    LuaTarget,
    PlayerReceivedDamage,
    run_lua_effect,
)
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent

CARDS = load_card_database()
DK = "1-055C"


def make_game(deck_size=20, **kwargs):
    filler = CARDS.get("1-014C")
    return Game(
        [[filler] * deck_size, [filler] * deck_size],
        rules=GameRules(starting_hand=0),
        auto_start=False,
        **kwargs,
    )


def add_dk(game, player_index=0):
    permanent = Permanent(CARDS.get(DK), entered_turn=0)
    game.state.players[player_index].forwards.append(permanent)
    return permanent


def dmg(game):
    return [p.damage for p in game.state.players]


def test_printed_clause_registered():
    assert "put from the field into the Break Zone" in CARDS.get(DK).text
    assert get_registry().handler(DK, "leave_field") is not None


def test_broken_deals_one_to_controller_only_once():
    game = make_game()
    dk = add_dk(game, 0)
    game.break_permanent(game.state.players[0], dk)
    assert dmg(game) == [1, 0]
    assert game.state.players[0].break_zone[-1].code == DK
    assert len(game.state.players[0].deck) == 19


def test_controller_is_owner_not_active_or_breaker():
    game = make_game()
    game.state.turn_player = 0
    dk = add_dk(game, 1)  # opponent of the turn player owns/controls it
    game.break_permanent(game.state.players[1], dk)  # broken during p0's turn
    assert dmg(game) == [0, 1]


def test_rule_process_break_by_damage_hurts_controller():
    game = make_game()
    dk = add_dk(game, 1)
    game.deal_damage(dk, 9000)
    game._apply_rule_processes()
    assert dmg(game) == [0, 1]


def test_discard_non_broken_to_break_zone_still_triggers_once():
    game = make_game()
    dk = add_dk(game, 0)
    LuaTarget(game, dk, 0).put_in_break_zone()
    assert dmg(game) == [1, 0]


def test_discard_source_triggers_once():
    game = make_game()
    dk = add_dk(game, 0)
    LuaTarget(game, dk, 0).discard_source()
    assert dmg(game) == [1, 0]


def test_other_destinations_do_not_trigger():
    game = make_game()
    player = game.state.players[0]
    dk = add_dk(game, 0)
    LuaTarget(game, dk, 0).remove_from_game()
    assert dmg(game) == [0, 0]
    dk2 = add_dk(game, 0)
    player.forwards.remove(dk2)
    game._queue_leave_field(player, dk2, "hand", False, was_forward=True)
    game._queue_leave_field(player, dk2, "deck", False, was_forward=True)
    assert dmg(game) == [0, 0]


def test_replacement_removal_instead_of_break_zone_no_damage():
    game = make_game(optional_selector=lambda *_: True)
    player = game.state.players[0]
    dk = add_dk(game, 0)
    remover = None
    for code in ("1-014C",):
        pass
    registry = get_registry()
    for card in CARDS.values() if hasattr(CARDS, "values") else []:
        script = registry.get(card.code)
        if script is not None and script.replace_break_zone_with_removal:
            remover = card
            break
    if remover is None:
        return
    player.forwards.append(Permanent(remover, entered_turn=0))
    game.break_permanent(player, dk)
    assert dmg(game) == [0, 0]
    assert dk.card in player.removed_from_game


def test_entering_does_not_damage():
    game = make_game()
    dk = add_dk(game, 0)
    game.ability_resolver.collect(game, CardEnteredField(0, dk))
    game.ability_resolver.resolve_all(game)
    assert dmg(game) == [0, 0]


def test_other_cards_breaking_do_not_trigger_dark_knight():
    game = make_game()
    add_dk(game, 0)
    other = Permanent(CARDS.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards.append(other)
    game.break_permanent(game.state.players[0], other)
    opp = Permanent(CARDS.get("1-014C"), entered_turn=0)
    game.state.players[1].forwards.append(opp)
    game.break_permanent(game.state.players[1], opp)
    assert dmg(game) == [0, 0]


def test_two_dark_knights_each_trigger_separately():
    game = make_game()
    a, b = add_dk(game, 0), add_dk(game, 0)
    game.break_permanent(game.state.players[0], a)
    game.break_permanent(game.state.players[0], b)
    assert dmg(game) == [2, 0]


def test_already_broken_dark_knight_cannot_break_twice():
    game = make_game()
    dk = add_dk(game, 0)
    game.break_permanent(game.state.players[0], dk)
    game.break_permanent(game.state.players[0], dk)  # no longer on the field
    assert dmg(game) == [1, 0]


def test_prevented_break_does_not_damage():
    game = make_game()
    dk = add_dk(game, 0)
    dk.cannot_break_turn = game.state.turn
    game.break_permanent(game.state.players[0], dk)
    assert dmg(game) == [0, 0]
    assert dk in game.state.players[0].forwards


@pytest.mark.python_engine
def test_emits_player_received_damage_event_for_controller():
    game = make_game()
    seen = []
    original = game.ability_resolver.collect

    def spy(g, event):
        if isinstance(event, PlayerReceivedDamage):
            seen.append(event.player)
        return original(g, event)

    game.ability_resolver.collect = spy
    game.break_permanent(game.state.players[1], add_dk(game, 1))
    assert seen == [1]


def test_damage_reveals_top_of_deck_into_damage_zone_in_order():
    game = make_game()
    top = replace(CARDS.get("1-014C"), code="TOP")
    game.state.players[0].deck.insert(0, top)
    game.break_permanent(game.state.players[0], add_dk(game, 0))
    assert game.state.players[0].damage_zone == [top]
    assert game.state.players[0].deck[0].code != "TOP"


def test_ex_burst_resolves_on_dark_knight_damage_for_controller_only():
    game = make_game()
    burst = replace(CARDS.get("1-014C"), code="BURST", ex_burst=True)
    asked = []

    def selector(g, player, card):
        asked.append((player, card.code))
        return False

    game.ex_burst_selector = selector
    game.state.players[0].deck.insert(0, burst)
    game.break_permanent(game.state.players[0], add_dk(game, 0))
    assert asked == [(0, "BURST")]


def test_no_ex_burst_for_non_ex_damage_card():
    game = make_game()
    asked = []
    game.ex_burst_selector = lambda g, p, c: asked.append(c) or False
    game.break_permanent(game.state.players[0], add_dk(game, 0))
    assert asked == []


def test_empty_deck_controller_loses():
    game = make_game()
    game.state.players[0].deck.clear()
    game.break_permanent(game.state.players[0], add_dk(game, 0))
    assert game.state.winner == 1


def test_lethal_damage_ends_game_for_controller():
    game = make_game()
    player = game.state.players[0]
    player.damage_zone.extend([CARDS.get("1-014C")] * 6)
    game.break_permanent(player, add_dk(game, 0))
    assert player.damage == 7
    assert game.state.winner == 1


def test_no_damage_after_game_over():
    game = make_game()
    game.state.winner = 1
    game.break_permanent(game.state.players[0], add_dk(game, 0))
    assert dmg(game) == [0, 0]


def test_lua_damage_controller_uses_effect_controller_and_zero_is_noop():
    game = make_game()
    dk = add_dk(game, 0)
    ctxs = []
    run_lua_effect(
        game, lambda ctx: ctxs.append(ctx) or ctx.damage_controller(0), 0, dk
    )
    assert dmg(game) == [0, 0]
    run_lua_effect(game, lambda ctx: ctx.damage_controller(2), 1, dk)
    assert dmg(game) == [0, 2]


def test_selfplay_smoke_with_dark_knights():
    from crystalvision.simulation.engine.agents import RandomAgent

    deck = [CARDS.get(DK)] * 4 + [CARDS.get("1-014C")] * 36
    for seed in range(5):
        game = Game([list(deck), list(deck)], seed=seed)
        game.play_out(RandomAgent(seed=seed), max_steps=2000)
        assert all(p.damage <= 7 for p in game.state.players)
