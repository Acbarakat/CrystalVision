"""Opus III Light/Dark cards (3-145L .. 3-148H) and the 3-153S/3-154S starters.

Real engine, real Lua scripts: abilities are activated with real payments,
triggers come from engine events. Rulings: Game Research (see the PR).
"""

from __future__ import annotations

from crystalvision.simulation.engine.abilities import has_keyword
from crystalvision.simulation.engine.actions import EndTurn

from .opus3_support import (
    attack,
    block,
    break_now,
    card,
    choose,
    cp,
    enter,
    hold_priority,
    new_game,
    pass_until,
    play,
    put,
    settle,
    to_hand,
    vanilla,
)


def foe(game, tag="Foe", power=9000, cost=3, player=1, **kw):
    return put(game, vanilla(tag, power, cost, **kw), player)


def cost_of(game, code, player=0):
    return game.card_payment_spec(card(code), None, player).required_total


def cadet(tag, **kw):
    return vanilla(tag, job="Class Zero Cadet", **kw)


# ------------------------------------------------------------- 3-145L
def test_ultima_cost_reduced_with_a_light_forward():
    game = new_game()
    assert cost_of(game, "3-145L") == 7
    put(game, vanilla("Dim", element="Dark"))
    assert cost_of(game, "3-145L") == 7
    put(game, vanilla("Bright", element="Light"))
    assert cost_of(game, "3-145L") == 5


def test_ultima_removes_non_light_dark_forwards_then_mills_twice_that():
    game = new_game()
    cp(game, "Fire", 7)
    light = put(game, vanilla("Bright", element="Light"))
    mine = put(game, vanilla("Mine"))
    theirs = [foe(game, "A"), foe(game, "B")]
    dark = foe(game, "Dim", element="Dark")
    deck_before = len(game.state.players[0].deck)
    play(game, "3-145L")
    me, them = game.state.players
    assert me.forwards == [light] and them.forwards == [dark]
    assert mine.card in me.removed_from_game
    assert all(f.card in them.removed_from_game for f in theirs)
    assert len(me.deck) == deck_before - 6  # 3 Forwards removed
    assert len(me.removed_from_game) == 1 + 6


def test_ultima_with_nothing_to_remove_mills_nothing():
    game = new_game()
    cp(game, "Fire", 7)
    deck_before = len(game.state.players[0].deck)
    play(game, "3-145L")
    assert len(game.state.players[0].deck) == deck_before


# ------------------------------------------------------------- 3-146H
def minerva_turn(mode, respond=False):
    """Minerva on the field; play passes to player 0's next turn."""
    game = new_game()
    minerva = put(game, "3-146H")
    game.option_selector = lambda *_a: mode
    if respond:
        hold_priority(game)
    game.apply(EndTurn())
    pass_until(game, lambda: game.state.turn_player == 1)
    game.apply(EndTurn(), player_index=1)
    pass_until(game, lambda: game.state.turn_player == 0)
    return game, minerva


def test_minerva_mode_1_boosts_forwards_present_at_trigger_time():
    game, minerva = minerva_turn(0, respond=True)
    assert game.state.turn_player == 0
    assert game.state.stack  # the trigger waits for responses
    late = put(game, vanilla("Late"))
    settle(game)
    assert game.power_of(minerva) == 13000
    assert game.power_of(late) == 5000  # not there when it triggered


def test_minerva_mode_2_strips_opponent_abilities():
    game = new_game()
    minerva = put(game, "3-146H")
    xezat = put(game, "3-038H", player=1)
    game.option_selector = lambda *_a: 1
    game.apply(EndTurn())
    game.apply(EndTurn(), player_index=1)
    settle(game)
    assert game.state.turn_player == 0
    assert not has_keyword(xezat, "First Strike", game.state.turn, game)
    assert game.power_of(minerva) == 10000


def test_minerva_mode_3_draws_and_only_on_my_main_phase():
    game = new_game()
    put(game, "3-146H")
    game.option_selector = lambda *_a: 2
    game.apply(EndTurn())  # player 1's turn: no trigger for me
    assert not game.state.stack
    hand = len(game.state.players[0].hand)
    game.apply(EndTurn(), player_index=1)
    settle(game)
    assert len(game.state.players[0].hand) == hand + 2 + 1  # draw step + 1


# ------------------------------------------------------------- 3-147L
def test_zodiark_cost_reduced_with_a_dark_forward():
    game = new_game()
    assert cost_of(game, "3-147L") == 7
    put(game, vanilla("Dim", element="Dark"))
    assert cost_of(game, "3-147L") == 4


def test_zodiark_breaks_opponent_forwards_and_damages_me_per_break():
    game = new_game()
    cp(game, "Fire", 7)
    mine = put(game, vanilla("Mine"))
    a, b = foe(game, "A"), foe(game, "B")
    sturdy = foe(game, "Sturdy")
    sturdy.cannot_break_turn = game.state.turn
    play(game, "3-147L")
    them = game.state.players[1]
    assert a.card in them.break_zone and b.card in them.break_zone
    assert them.forwards == [sturdy]
    assert mine in game.state.players[0].forwards
    assert len(game.state.players[0].damage_zone) == 2  # only actual breaks


def test_zodiark_with_no_forwards_deals_no_damage():
    game = new_game()
    cp(game, "Fire", 7)
    play(game, "3-147L")
    assert not game.state.players[0].damage_zone


# ------------------------------------------------------------- 3-148H
def test_feral_chaos_keywords_and_name():
    game = new_game()
    chaos = put(game, "3-148H")
    turn = game.state.turn
    for keyword in ("Haste", "First Strike", "Brave"):
        assert has_keyword(chaos, keyword, turn, game)
    from crystalvision.simulation.engine.abilities import _card_name_matches

    assert _card_name_matches(chaos.card, "Chaos")


def test_feral_chaos_attack_puts_one_of_my_characters_away():
    game = new_game(attack_turn=True)
    chaos = put(game, "3-148H")
    fodder = cp(game, "Fire", 1)[0]
    theirs = foe(game)
    choose(game, fodder.card.name)
    attack(game, 0)
    assert fodder.card in game.state.players[0].break_zone
    assert theirs in game.state.players[1].forwards
    assert chaos in game.state.players[0].forwards


def test_feral_chaos_alone_must_select_itself_on_block():
    game = new_game()
    game.state.turn_player = 1
    game.state.turn = 2
    chaos = put(game, "3-148H")
    put(game, vanilla("Atk", 3000), player=1)
    attack(game, 0)
    block(game, 0)
    assert chaos.card in game.state.players[0].break_zone


# ------------------------------------------------------------- 3-153S
def test_ace_starter_plays_a_cadet_forward_from_hand():
    game = new_game()
    to_hand(game, cadet("BigCadet", cost=9))
    to_hand(game, vanilla("NotCadet"))
    enter(game, "3-153S")
    names = {p.card.name for p in game.state.players[0].forwards}
    assert names == {"Ace", "BigCadet"}


def test_ace_starter_break_returns_another_cadet_forward():
    game = new_game()
    ace = put(game, "3-153S")
    bz = game.state.players[0].break_zone
    other_ace = card("3-003R")
    returned = cadet("Cadet")
    bz.extend([other_ace, cadet("CadetBk", card_type="Backup"), returned])
    break_now(game, ace)
    assert game.state.players[0].hand == [returned]
    assert other_ace in bz and ace.card in bz


# ------------------------------------------------------------- 3-154S
def test_zidane_starter_cost_and_three_modes():
    game = new_game()
    assert cost_of(game, "3-154S") == 3
    put(game, vanilla("IX", categories=("IX",)))
    assert cost_of(game, "3-154S") == 2
    game = new_game()
    game.option_selector = lambda *_a: 0
    enter(game, "3-154S")
    assert len(game.state.players[0].hand) == 1
    game = new_game()
    to_hand(game, vanilla("X"), player=1)
    game.option_selector = lambda *_a: 1
    enter(game, "3-154S")
    assert not game.state.players[1].hand
    game = new_game()
    ix = put(game, vanilla("IX", categories=("IX",)), dull=True)
    other = put(game, vanilla("Other"), dull=True)
    game.option_selector = lambda *_a: 2
    enter(game, "3-154S")
    assert not ix.dull and other.dull


def test_zodiark_is_cast_for_4_while_i_control_a_dark_forward():
    game = new_game()
    cp(game, "Fire", 4)
    dark = put(game, vanilla("Dim", element="Dark"))
    target = foe(game)
    play(game, "3-147L")
    assert target.card in game.state.players[1].break_zone
    assert dark in game.state.players[0].forwards
    assert all(b.dull for b in game.state.players[0].backups)
