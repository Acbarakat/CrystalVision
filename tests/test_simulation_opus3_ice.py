"""Opus III Ice cards (3-025C .. 3-048C): one test group per card.

Real engine, real Lua scripts: abilities are activated with real payments,
triggers come from engine events. Rulings: Game Research (see the PR).
"""

from __future__ import annotations

from crystalvision.simulation.engine.abilities import has_keyword

from .opus3_support import (
    PlayCard,
    ability_action,
    activate,
    attack,
    block,
    break_now,
    card,
    choose,
    cp,
    enter,
    new_game,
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


def their_turn(game):
    """Player 1 becomes the turn player (Main Phase 1)."""
    game.state.turn_player = 1
    game.state.turn = 2


# ------------------------------------------------------------- 3-025C
def test_emina_reduces_kazusa_and_kurasame_but_never_to_zero():
    game = new_game()
    put(game, "3-025C")
    assert cost_of(game, "3-026C") == 1
    assert cost_of(game, "3-031R") == 4
    assert cost_of(game, "3-029R") == 3  # Edward: not named
    put(game, "3-025C")
    assert cost_of(game, "3-026C") == 1  # 2 - 2 would be 0: stays 1
    assert cost_of(game, "3-031R", player=1) == 5  # only its controller


# ------------------------------------------------------------- 3-026C
def test_kazusa_enter_and_ability_make_each_player_discard():
    game = new_game()
    for player in (0, 1):
        to_hand(game, vanilla(f"A{player}"), player)
        to_hand(game, vanilla(f"B{player}"), player)
    kazusa = enter(game, "3-026C")
    assert [len(p.hand) for p in game.state.players] == [1, 1]
    kazusa.entered_turn = 0
    activate(game, kazusa)
    assert [len(p.hand) for p in game.state.players] == [0, 0]
    assert kazusa.card in game.state.players[0].break_zone


def test_kazusa_with_empty_hands_does_nothing():
    game = new_game()
    enter(game, "3-026C")
    assert all(not p.break_zone for p in game.state.players)


# ------------------------------------------------------------- 3-027R
def test_qator_bashtar_freezes_cost_3_or_less_on_attack():
    game = new_game(attack_turn=True)
    put(game, "3-027R")
    big = foe(game, "Big", cost=4)
    small = foe(game, "Small", cost=3)
    choose(game, "Big", "Small")  # Big is not offered
    attack(game, 0)
    assert small.frozen and not big.frozen


def test_qator_bashtar_ex_burst():
    game = new_game()
    small = foe(game, "Small", cost=2)
    game._resolve_ex_burst(0, card("3-027R"))
    assert small.frozen


# ------------------------------------------------------------- 3-028C
def test_gunslinger_deals_5000_to_a_dull_forward_after_hitting_opponent():
    game = new_game(attack_turn=True)
    put(game, "3-028C")
    active = foe(game, "Active", power=20000)
    dull = foe(game, "Dull", power=20000)
    dull.dull = True
    choose(game, "Active", "Dull")  # only dull Forwards are offered
    attack(game, 0)
    block(game)
    assert dull.damage == 5000 and active.damage == 0


def test_gunslinger_may_decline_and_blocked_does_not_trigger():
    game = new_game(attack_turn=True)
    put(game, "3-028C")
    dull = foe(game, "Dull", power=20000)
    dull.dull = True
    game.optional_selector = lambda *_a: False
    attack(game, 0)
    block(game)
    assert dull.damage == 0
    game = new_game(attack_turn=True)
    put(game, "3-028C")
    foe(game, "Blocker", power=1000)
    dull = foe(game, "Dull", power=20000)
    dull.dull = True
    attack(game, 0)
    block(game, 0)
    assert dull.damage == 0  # no damage to the opponent


# ------------------------------------------------------------- 3-029R
def test_edward_makes_opponent_discard_on_your_turn_only():
    game = new_game()
    edward = put(game, "3-029R")
    cp(game, "Ice", 2)
    to_hand(game, vanilla("X"), player=1)
    activate(game, edward)
    assert not game.state.players[1].hand
    other = new_game()
    theirs = put(other, "3-029R", player=1)
    cp(other, "Ice", 2, player=1)
    assert ability_action(other, theirs) is None


def test_edward_escape_blocks_opponent_choices_only():
    game = new_game()
    edward = put(game, "3-029R")
    to_hand(game, "3-029R")
    activate(game, edward, 2)
    shiva = card("3-032R")
    assert game.is_protected_from(edward, "choose", shiva, 1)
    assert game.is_protected_from(edward, "choose", put(game, "3-035R", 1), 1)
    assert not game.is_protected_from(edward, "choose", shiva, 0)


# ------------------------------------------------------------- 3-030L
def test_kuja_two_attack_triggers_pay_1_dull_and_pay_ice_freeze():
    game = new_game(attack_turn=True)
    put(game, "3-030L")
    cp(game, "Ice", 1)
    cp(game, "Fire", 1)
    target = foe(game, "Target")
    choose(game, "Target")
    attack(game, 0)
    assert target.dull and target.frozen
    assert all(b.dull for b in game.state.players[0].backups)


def test_kuja_declining_or_unable_to_pay_does_nothing():
    game = new_game(attack_turn=True)
    put(game, "3-030L")
    cp(game, "Fire", 1)  # can pay 《1》 but not 《氷》
    target = foe(game, "Target")
    choose(game, "Target")
    game.optional_selector = lambda *_a: False  # declines 《1》
    attack(game, 0)
    assert not target.dull and not target.frozen
    assert not game.state.players[0].backups[0].dull


# ------------------------------------------------------------- 3-031R
def test_kurasame_freezes_up_to_two_opponent_forwards():
    game = new_game()
    a, b, c = foe(game, "A"), foe(game, "B"), foe(game, "C")
    mine = put(game, vanilla("Mine"))
    choose(game, "A", "C")
    enter(game, "3-031R")
    assert a.frozen and c.frozen and not b.frozen and not mine.frozen


# ------------------------------------------------------------- 3-032R
def test_shiva_dulls_up_to_two_and_may_choose_none():
    game = new_game()
    cp(game, "Ice", 2)
    a, b = foe(game, "A"), foe(game, "B")
    play(game, "3-032R")
    assert a.dull and b.dull
    game = new_game()
    cp(game, "Ice", 2)
    a = foe(game, "A")
    game.ability_resolver.multi_target_selector = lambda *_a: ()
    play(game, "3-032R")
    assert not a.dull


# ------------------------------------------------------------- 3-033L
def test_genesis_enter_dulls_and_freezes_and_hit_makes_discard():
    game = new_game(attack_turn=True)
    target = foe(game, "Target")
    enter(game, "3-033L")
    assert target.dull and target.frozen
    to_hand(game, vanilla("X"), player=1)
    game.state.players[0].forwards[0].entered_turn = 0
    attack(game, 0)
    block(game)
    assert not game.state.players[1].hand


# ------------------------------------------------------------- 3-034H
def test_genesis_avatar_halves_rounding_up_and_is_named_genesis():
    game = new_game()
    a = foe(game, "A", power=7000)
    b = foe(game, "B", power=9000)
    mine = put(game, vanilla("Mine", 7000))
    avatar = enter(game, "3-034H")
    assert a.damage == 4000 and b.damage == 5000 and mine.damage == 0
    from crystalvision.simulation.engine.abilities import _card_name_matches

    assert _card_name_matches(avatar.card, "Genesis")
    assert _card_name_matches(avatar.card, "Genesis Avatar")


# ------------------------------------------------------------- 3-035R
def test_shelke_activates_when_opponent_is_dealt_damage():
    game = new_game()
    shelke = put(game, "3-035R", dull=True)
    game.damage_player(1, 1)
    game.ability_resolver.resolve_all(game)
    assert not shelke.dull
    game.damage_player(0, 1)
    shelke.dull = True
    game.ability_resolver.resolve_all(game)
    assert shelke.dull  # my own damage does not trigger it


def test_shelke_ability_dulls_a_forward():
    game = new_game()
    shelke = put(game, "3-035R")
    cp(game, "Ice", 4)
    target = foe(game)
    activate(game, shelke)
    assert target.dull


# ------------------------------------------------------------- 3-036H
def test_cid_aulstyne_breaks_only_if_opponent_hand_is_empty():
    game = new_game()
    to_hand(game, vanilla("X"), player=1)
    target = foe(game)
    enter(game, "3-036H")
    assert target in game.state.players[1].forwards
    game.state.players[1].hand.clear()
    game._resolve_ex_burst(0, card("3-036H"))
    assert target not in game.state.players[1].forwards


# ------------------------------------------------------------- 3-037H
def test_zalera_breaks_dull_prime_cost_opponent_forwards():
    game = new_game()
    cp(game, "Ice", 4)
    doomed = [foe(game, f"P{c}", cost=c) for c in (2, 3, 5, 7)]
    spared = [foe(game, f"N{c}", cost=c) for c in (1, 4, 6)]
    active = foe(game, "Active", cost=3)
    mine = put(game, vanilla("Mine", cost=3), dull=True)
    for forward in doomed + spared:
        forward.dull = True
    play(game, "3-037H")
    them = game.state.players[1].forwards
    assert all(f not in them for f in doomed)
    assert all(f in them for f in spared) and active in them
    assert mine in game.state.players[0].forwards


# ------------------------------------------------------------- 3-038H
def test_xezat_first_strike_and_named_partner_bonus():
    game = new_game()
    xezat = put(game, "3-038H")
    turn = game.state.turn
    assert has_keyword(xezat, "First Strike", turn, game)
    assert game.power_of(xezat) == 8000
    assert not has_keyword(xezat, "Brave", turn, game)
    put(game, "3-063H")  # Dorgann
    assert game.power_of(xezat) == 9000
    assert has_keyword(xezat, "Brave", turn, game)


def test_xezat_partner_must_be_mine():
    game = new_game()
    xezat = put(game, "3-038H")
    put(game, "3-063H", player=1)
    assert game.power_of(xezat) == 8000


# ------------------------------------------------------------- 3-039R
def dark_sephiroth():
    return next(
        c
        for c in __import__("tests.opus3_support", fromlist=["CARDS"]).CARDS
        if c.name == "Sephiroth" and "Dark" in c.elements
    )


def test_sephiroth_break_searches_dark_sephiroth():
    game = new_game()
    seph = put(game, "3-039R")
    dark = dark_sephiroth()
    game.state.players[0].deck.insert(4, card("3-039R"))  # Ice: not offered
    game.state.players[0].deck.insert(9, dark)
    break_now(game, seph)
    assert [c.code for c in game.state.players[0].hand] == [dark.code]


def test_sephiroth_ex_burst_searches_dark_sephiroth():
    game = new_game()
    game.state.players[0].deck.insert(2, dark_sephiroth())
    game._resolve_ex_burst(0, card("3-039R"))
    assert len(game.state.players[0].hand) == 1


# ------------------------------------------------------------- 3-040C
def test_dgs_trooper_boosts_ice_standard_unit_forwards():
    game = new_game()
    put(game, "3-040C")
    ice = put(game, vanilla("Ice", element="Ice", job="Standard Unit"))
    fire = put(game, vanilla("Fire", element="Fire", job="Standard Unit"))
    theirs = foe(game, "TheirIce", element="Ice", job="Standard Unit")
    assert game.power_of(ice) == 7000
    assert game.power_of(fire) == 5000 and game.power_of(theirs) == 9000


# ------------------------------------------------------------- 3-041C / 042C
def test_deepground_soldiers_search():
    game = new_game()
    game.state.players[0].deck.insert(3, card("3-040C"))
    enter(game, "3-041C")
    assert [c.code for c in game.state.players[0].hand] == ["3-040C"]
    game = new_game()
    deck = game.state.players[0].deck
    deck.insert(1, card("3-042C"))  # cost 2: not offered
    deck.insert(5, card("3-041C"))
    enter(game, "3-042C")
    assert [c.code for c in game.state.players[0].hand] == ["3-041C"]


# ------------------------------------------------------------- 3-043C
def test_time_mage_blinks_my_forward_back_dull_and_fresh():
    game = new_game()
    mage = put(game, "3-043C")
    cp(game, "Ice", 3)
    mine = put(game, vanilla("Mine", 7000))
    mine.damage = 4000
    mine.power_bonus = 2000
    activate(game, mage)
    forwards = game.state.players[0].forwards
    assert len(forwards) == 1 and forwards[0] is not mine
    back = forwards[0]
    assert back.card is mine.card and back.dull
    assert back.damage == 0 and game.power_of(back) == 7000
    assert mage.card in game.state.players[0].break_zone


def test_time_mage_only_on_your_turn_and_only_your_forwards():
    game = new_game()
    mage = put(game, "3-043C")
    cp(game, "Ice", 3)
    theirs = foe(game)
    activate(game, mage)
    assert theirs in game.state.players[1].forwards
    other = new_game()
    their_mage = put(other, "3-043C", player=1)
    cp(other, "Ice", 3, player=1)
    assert ability_action(other, their_mage) is None


# ------------------------------------------------------------- 3-044C
def test_harley_reduces_edward_by_2_but_not_to_zero():
    game = new_game()
    put(game, "3-044C")
    assert cost_of(game, "3-029R") == 1
    put(game, "3-044C")
    assert cost_of(game, "3-029R") == 1
    assert cost_of(game, "3-026C") == 2


# ------------------------------------------------------------- 3-045R
def shiva_on_quinmi(pay):
    game = new_game()
    their_turn(game)
    quinmi = put(game, "3-045R")
    cp(game, "Ice", 2, player=1)
    cp(game, "Fire", 3, player=1)
    # The opponent (player 1) decides whether to pay; the first payment.
    game.optional_selector = lambda _g, player, _s: pay or player != 1
    choose(game, "White Tiger l'Cie Qun'mi")
    game.ability_resolver.multi_target_selector = lambda _g, _c, _s, refs, lo, hi: (
        tuple(refs[:1])
    )
    to_hand(game, "3-032R", player=1)
    action = PlayCard(len(game.state.players[1].hand) - 1)
    options = game.payment_options_for_action(action, player_index=1)
    ice = next(
        o
        for o in options
        if all(
            game.state.players[1].backups[i].card.elements == ("Ice",)
            for i in o.backups
        )
    )
    from dataclasses import replace

    game.apply(replace(action, payment=ice), player_index=1)
    settle(game)
    return game, quinmi


def test_quinmi_cancels_opponent_summon_unless_they_pay_3():
    game, quinmi = shiva_on_quinmi(pay=False)
    assert not quinmi.dull
    game, quinmi = shiva_on_quinmi(pay=True)
    assert quinmi.dull
    assert sum(b.dull for b in game.state.players[1].backups) == 5


def test_quinmi_first_strike_and_ignores_abilities():
    game = new_game()
    quinmi = put(game, "3-045R")
    assert has_keyword(quinmi, "First Strike", game.state.turn, game)
    their_turn(game)
    shelke = put(game, "3-035R", player=1)
    cp(game, "Ice", 4, player=1)
    activate(game, shelke)
    assert quinmi.dull  # an ability, not a Summon: no cancel


# ------------------------------------------------------------- 3-046H
def test_nimbus_only_ice_backup_cp_and_brave():
    game = new_game()
    cp(game, "Ice", 3)
    cp(game, "Fire", 3)
    to_hand(game, "3-046H")
    options = game.payment_options_for_action(PlayCard(0), player_index=0)
    assert options
    backups = game.state.players[0].backups
    for option in options:
        assert not option.discards
        assert all(backups[i].card.elements == ("Ice",) for i in option.backups)
    game2 = new_game()
    cp(game2, "Ice", 2)
    to_hand(game2, "3-046H")
    to_hand(game2, vanilla("Discard", element="Ice"))
    assert not game2.payment_options_for_action(PlayCard(0), player_index=0)
    nimbus = put(game, "3-046H")
    assert has_keyword(nimbus, "Brave", game.state.turn, game)


# ------------------------------------------------------------- 3-047C
def test_cannoneer_dulls_and_freezes_up_to_two():
    game = new_game()
    a, b = foe(game, "A"), foe(game, "B")
    enter(game, "3-047C")
    assert a.dull and a.frozen and b.dull and b.frozen


# ------------------------------------------------------------- 3-048C
def test_mystic_knight_reduces_effect_damage_only():
    game = new_game()
    knight = put(game, "3-048C")
    source = put(game, "3-018C", player=1)
    assert game.deal_damage(knight, 7000, source=source, kind="ability") == 2000
    assert game.deal_damage(knight, 3000, source=source, kind="ability") == 0
    assert knight in game.state.players[0].forwards
    assert game.deal_damage(knight, 3000) == 3000  # battle damage
