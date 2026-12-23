"""Opus III Earth cards (3-075C .. 3-096R): one test group per card.

3-074R Atomos was scripted before this change (tests/test_simulation_effects.py).
Real engine, real Lua scripts: abilities are activated with real payments,
triggers come from engine events. Rulings: Game Research (see the PR).
"""

from __future__ import annotations

from crystalvision.simulation.engine.abilities import has_keyword

from .opus3_support import (
    CARDS,
    PartyAttack,
    ability_action,
    activate,
    break_now,
    card,
    choose,
    choose_in_order,
    cp,
    enter,
    new_game,
    pick_card,
    play,
    put,
    to_hand,
    vanilla,
)


def foe(game, tag="Foe", power=9000, cost=3, player=1, **kw):
    return put(game, vanilla(tag, power, cost, **kw), player)


def named(name):
    return next(c for c in CARDS if c.name == name)


def their_turn(game):
    game.state.turn_player = 1
    game.state.turn = 2


# ------------------------------------------------------------- 3-075C
def test_horror_of_antiquity_may_replay_another_from_hand():
    game = new_game()
    horror = put(game, "3-075C")
    to_hand(game, "3-075C")
    break_now(game, horror)
    forwards = game.state.players[0].forwards
    assert [p.card.code for p in forwards] == ["3-075C"] and forwards[0] is not horror
    assert not game.state.players[0].hand


def test_horror_of_antiquity_decline_and_no_trigger_off_break_zone_path():
    game = new_game()
    horror = put(game, "3-075C")
    to_hand(game, "3-075C")
    game.optional_selector = lambda *_a: False
    game.search_choice_selector = lambda *_a: None
    break_now(game, horror)
    assert not game.state.players[0].forwards
    assert len(game.state.players[0].hand) == 1


# ------------------------------------------------------------- 3-076R
def test_masked_woman_breaks_a_dull_cost_4_or_less_forward():
    game = new_game()
    active = foe(game, "Active", cost=2)
    big = foe(game, "Big", cost=5)
    big.dull = True
    small = foe(game, "Small", cost=4)
    small.dull = True
    enter(game, "3-076R")
    them = game.state.players[1].forwards
    assert small not in them and active in them and big in them


# ------------------------------------------------------------- 3-077H
def test_galuf_hand_size_thresholds():
    game = new_game()
    galuf = put(game, "3-077H")
    turn = game.state.turn
    for i in range(3):
        to_hand(game, vanilla(f"H{i}"))
    assert game.power_of(galuf) == 9000
    to_hand(game, vanilla("H3"))
    assert game.power_of(galuf) == 11000
    assert not has_keyword(galuf, "Brave", turn, game)
    to_hand(game, vanilla("H4"))
    assert has_keyword(galuf, "Brave", turn, game)
    for i in range(4):
        to_hand(game, vanilla(f"T{i}"), player=1)
    game.state.players[0].hand.clear()
    assert game.power_of(galuf) == 9000  # the opponent's hand does not count


# ------------------------------------------------------------- 3-078H
def test_krile_fira_and_thundara():
    game = new_game()
    krile = put(game, "3-078H")
    to_hand(game, "3-078H")
    to_hand(game, "3-078H")
    cp(game, "Fire", 1)
    cp(game, "Lightning", 1)
    a = foe(game, "A", power=6000)
    b = foe(game, "B", power=20000)
    mine = put(game, vanilla("Mine", 20000))
    activate(game, krile)
    assert a not in game.state.players[1].forwards
    assert b.damage == 6000 and mine.damage == 0
    mine.damage = 1000
    clean = foe(game, "Clean")
    choose(game, "B", "Mine", "Clean")
    activate(game, krile, 2)
    assert b not in game.state.players[1].forwards
    assert mine not in game.state.players[0].forwards
    assert clean in game.state.players[1].forwards  # undamaged: not offered


# ------------------------------------------------------------- 3-079H
def test_kefka_counts_distinct_backup_elements():
    game = new_game()
    kefka = put(game, "3-079H")
    turn = game.state.turn
    cp(game, "Fire", 2)
    cp(game, "Ice", 1)
    assert game.power_of(kefka) == 5000
    cp(game, "Wind", 1)
    assert game.power_of(kefka) == 8000
    assert not has_keyword(kefka, "Brave", turn, game)
    cp(game, "Earth", 1)
    cp(game, "Water", 1)
    assert has_keyword(kefka, "Brave", turn, game)
    cp(game, "Lightning", 3, player=1)
    assert game.power_of(kefka) == 8000


# ------------------------------------------------------------- 3-080R
def test_gilgamesh_brave_strips_first_strike_and_pumps():
    game = new_game()
    gil = put(game, "3-080R")
    assert has_keyword(gil, "Brave", game.state.turn, game)
    target = put(game, "3-038H", player=1)  # Xezat: First Strike
    choose(game, "Xezat")
    activate(game, gil)
    assert not has_keyword(target, "First Strike", game.state.turn, game)
    gil.dull = False
    activate(game, gil, 2)
    assert game.power_of(gil) == 10000


# ------------------------------------------------------------- 3-081C
def test_summoner_casts_a_summon_of_cost_6_or_less_free():
    game = new_game()
    summoner = put(game, "3-081C")
    cp(game, "Earth", 2)
    to_hand(game, "3-087H")  # cost 7: not offered
    to_hand(game, "3-032R")
    target = foe(game)
    activate(game, summoner)
    assert target.dull
    assert [c.code for c in game.state.players[0].hand] == ["3-087H"]


def test_summoner_with_no_summon_does_nothing():
    game = new_game()
    summoner = put(game, "3-081C")
    cp(game, "Earth", 2)
    to_hand(game, "3-087H")
    activate(game, summoner)
    assert [c.code for c in game.state.players[0].hand] == ["3-087H"]


# ------------------------------------------------------------- 3-082R
def test_scarmiglione_living_dead_returns_it_and_triggers_its_enter():
    game = new_game()
    scar = put(game, "3-082R")
    to_hand(game, "3-082R")
    target = foe(game, power=20000)
    activate(game, scar)
    vivi = put(game, "3-149S")
    cp(game, "Fire", 2)
    # Vivi breaks Scarmiglione; Living Dead returns it (+2000) and only then
    # its "enters from the Break Zone" trigger resolves: half of 8000.
    choose_in_order(game, "Scarmiglione", "Foe")
    activate(game, vivi, 2)
    forwards = game.state.players[0].forwards
    assert [p.card.code for p in forwards] == ["3-082R"]
    back = forwards[0]
    assert back is not scar and game.power_of(back) == 8000
    assert target.damage == 4000
    assert not back.granted_triggers  # a new object: Living Dead is gone


def test_scarmiglione_living_dead_lasts_only_this_turn():
    game = new_game()
    scar = put(game, "3-082R")
    to_hand(game, "3-082R")
    activate(game, scar)
    game.state.turn += 1
    break_now(game, scar)
    assert not game.state.players[0].forwards


def test_scarmiglione_from_hand_does_not_trigger():
    game = new_game()
    target = foe(game, power=20000)
    enter(game, "3-082R")
    assert target.damage == 0


# ------------------------------------------------------------- 3-083C
def test_segwarides_brandelis_first_strike_on_my_turn_and_strip():
    game = new_game()
    seg = put(game, "3-083C")
    brandelis = put(game, "3-093H")
    assert has_keyword(brandelis, "First Strike", game.state.turn, game)
    their_turn(game)
    assert not has_keyword(brandelis, "First Strike", game.state.turn, game)
    game = new_game()
    seg = put(game, "3-083C")
    target = put(game, "3-038H", player=1)
    activate(game, seg)
    assert not has_keyword(target, "First Strike", game.state.turn, game)


# ------------------------------------------------------------- 3-084C
def test_wro_member_forward_needs_two_members():
    game = new_game()
    member = put(game, "3-084C")
    turn = game.state.turn
    assert game.power_of(member) == 6000
    put(game, "3-085C")  # the Backup WRO Member counts
    assert game.power_of(member) == 7000
    assert has_keyword(member, "Brave", turn, game)


# ------------------------------------------------------------- 3-085C
def test_wro_member_backup_protects_wro_commander():
    game = new_game()
    member = put(game, "3-085C")
    commander = put(game, "3-086C")
    activate(game, member)
    assert member.card in game.state.players[0].break_zone
    assert game.deal_damage(commander, 20000) == 20000
    game._apply_rule_processes()
    assert commander in game.state.players[0].forwards


# ------------------------------------------------------------- 3-086C
def test_wro_commander_bonuses():
    game = new_game()
    commander = put(game, "3-086C")
    member = put(game, "3-084C")
    theirs = put(game, "3-084C", player=1)
    assert game.power_of(member) == 8000 and game.power_of(theirs) == 6000
    assert game.power_of(commander) == 7000
    put(game, named("Vincent"))
    assert game.power_of(commander) == 8000


# ------------------------------------------------------------- 3-087H
def test_zeromus_scales_with_controller_damage():
    game = new_game()
    cp(game, "Earth", 7)
    me = game.state.players[0]
    me.damage_zone.extend([vanilla(f"D{i}", card_type="Backup") for i in range(3)])
    me.break_zone.extend([vanilla("Big", cost=4), vanilla("Fits", cost=3)])
    mine = put(game, vanilla("MineSmall", cost=2))
    big = foe(game, "TheirBig", cost=4)
    small = foe(game, "TheirSmall", cost=3)
    choose(game, "TheirBig", "MineSmall", "TheirSmall")  # opponent selects
    game.search_choice_selector = pick_card("Big", "Fits")
    play(game, "3-087H")
    assert [c.name for c in me.hand] == ["Fits"]
    assert mine.card in me.break_zone  # the opponent may select any Forward
    assert big in game.state.players[1].forwards
    assert small in game.state.players[1].forwards


def test_zeromus_with_no_damage_does_nothing():
    game = new_game()
    game.state.players[0].break_zone.append(vanilla("Cheap", cost=1))
    foe(game, cost=1)
    assert game._resolve_ex_burst(0, card("3-087H"))
    assert not game.state.players[0].hand and game.state.players[1].forwards


# ------------------------------------------------------------- 3-088L
def test_delita_breaks_the_opponent_character_whose_ability_chose_it():
    game = new_game()
    their_turn(game)
    delita = put(game, "3-088L")
    shelke = put(game, "3-035R", player=1)
    cp(game, "Ice", 4, player=1)
    activate(game, shelke)
    assert delita.dull
    assert shelke not in game.state.players[1].backups


def test_delita_chosen_by_opponent_summon_deals_1_damage():
    game = new_game()
    their_turn(game)
    delita = put(game, "3-088L")
    cp(game, "Ice", 2, player=1)
    play(game, "3-032R", player=1)
    assert delita.dull
    assert len(game.state.players[1].damage_zone) == 1


def test_delita_ignores_my_own_choices():
    game = new_game()
    delita = put(game, "3-088L")
    shelke = put(game, "3-035R")
    cp(game, "Ice", 4)
    activate(game, shelke)
    assert delita.dull and shelke in game.state.players[0].backups
    assert not game.state.players[1].damage_zone


# ------------------------------------------------------------- 3-089R
def test_girl_who_forgot_her_name_searches_a_woff_forward():
    game = new_game()
    deck = game.state.players[0].deck
    deck.insert(1, vanilla("WoffBk", card_type="Backup", categories=("WOFF",)))
    deck.insert(4, vanilla("WoffFw", categories=("WOFF",)))
    enter(game, "3-089R")
    assert [c.name for c in game.state.players[0].hand] == ["WoffFw"]


# ------------------------------------------------------------- 3-090C
def test_ninja_breaks_a_dull_cost_2_or_less_opponent_forward():
    game = new_game()
    cheap = foe(game, "Cheap", cost=2)
    cheap.dull = True
    pricey = foe(game, "Pricey", cost=3)
    pricey.dull = True
    enter(game, "3-090C")
    them = game.state.players[1].forwards
    assert cheap not in them and pricey in them


# ------------------------------------------------------------- 3-091C
def test_berserker_cannot_party_and_must_attack():
    game = new_game(attack_turn=True)
    put(game, "3-091C")
    put(game, vanilla("Mate"))
    put(game, vanilla("Mate2"))
    from crystalvision.simulation.engine.actions import EndTurn

    game.apply(EndTurn())
    parties = [a for a in game.legal_actions() if isinstance(a, PartyAttack)]
    assert parties and all(0 not in a.forward_indices for a in parties)
    from crystalvision.simulation.engine.actions import Pass

    assert not any(isinstance(a, Pass) for a in game.legal_actions())


# ------------------------------------------------------------- 3-092L
def test_prishe_brave_replay_and_dropkick():
    game = new_game()
    prishe = put(game, "3-092L")
    assert has_keyword(prishe, "Brave", game.state.turn, game)
    to_hand(game, "3-092L")
    to_hand(game, "3-092L")
    cp(game, "Earth", 4)
    active = foe(game, "Active")
    dull = foe(game, "Dull")
    dull.dull = True
    choose(game, "Active", "Dull")
    activate(game, prishe)
    assert dull not in game.state.players[1].forwards
    assert active in game.state.players[1].forwards
    break_now(game, prishe)
    assert [p.card.code for p in game.state.players[0].forwards] == ["3-092L"]


# ------------------------------------------------------------- 3-093H
def test_brandelis_search_and_knight_count():
    game = new_game()
    deck = game.state.players[0].deck
    deck.insert(2, card("3-094C"))
    brandelis = enter(game, "3-093H")
    assert [c.code for c in game.state.players[0].hand] == ["3-094C"]
    assert game.power_of(brandelis) == 6000
    put(game, "3-083C")
    put(game, "3-094C")
    assert game.power_of(brandelis) == 8000
    assert has_keyword(brandelis, "Brave", game.state.turn, game)  # Pellinore


# ------------------------------------------------------------- 3-094C
def test_pellinore_hits_all_forwards():
    game = new_game()
    pellinore = put(game, "3-094C")
    cp(game, "Earth", 2)
    mine = put(game, vanilla("Mine"))
    theirs = foe(game)
    activate(game, pellinore)
    assert mine.damage == 1000 and theirs.damage == 1000


# ------------------------------------------------------------- 3-095R
def test_yang_plays_ursula_gains_bonus_and_kicks():
    game = new_game()
    to_hand(game, "3-073C")
    yang = enter(game, "3-095R")
    codes = [p.card.code for p in game.state.players[0].forwards]
    assert "3-073C" in codes
    assert game.power_of(yang) == 9000
    assert has_keyword(yang, "Brave", game.state.turn, game)
    yang.entered_turn = 0
    to_hand(game, "3-095R")
    cp(game, "Earth", 2)
    a = foe(game, "A", power=20000)
    activate(game, yang)
    assert a.damage == 5000  # half of 9000 rounded up


def test_yang_kick_without_ursula():
    game = new_game()
    yang = put(game, "3-095R")
    to_hand(game, "3-095R")
    cp(game, "Earth", 2)
    a = foe(game, "A", power=20000)
    activate(game, yang)
    assert a.damage == 4000


# ------------------------------------------------------------- 3-096R
def test_rydia_searches_a_summon():
    game = new_game()
    game.state.players[0].deck.insert(7, card("3-032R"))
    enter(game, "3-096R")
    assert [c.code for c in game.state.players[0].hand] == ["3-032R"]


def test_rydia_can_be_declined():
    game = new_game()
    game.state.players[0].deck.insert(0, card("3-032R"))
    game.optional_selector = lambda *_a: False
    enter(game, "3-096R")
    assert not game.state.players[0].hand
    assert ability_action(game, game.state.players[0].backups[0]) is None
