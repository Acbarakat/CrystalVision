"""Opus III Water cards (3-121C .. 3-144L, 3-152S): one test group per card.

Real engine, real Lua scripts: abilities are activated with real payments,
triggers come from engine events. Rulings: Game Research (see the PR).
"""

from __future__ import annotations

from crystalvision.simulation.engine.abilities import has_keyword

from .opus3_support import (
    CARDS,
    ability_action,
    activate,
    attack,
    card,
    choose,
    cp,
    enter,
    new_game,
    play,
    put,
    to_hand,
    vanilla,
)


def foe(game, tag="Foe", power=9000, cost=3, player=1, **kw):
    return put(game, vanilla(tag, power, cost, **kw), player)


def summon(tag, cost=2, element="Water"):
    return vanilla(tag, cost=cost, element=element, card_type="Summon")


def their_turn(game):
    game.state.turn_player = 1
    game.state.turn = 2


# ------------------------------------------------------------- 3-121C
def test_blue_mage_bounces_a_cost_5_or_more_forward():
    game = new_game()
    mage = put(game, "3-121C")
    cp(game, "Water", 3)
    small = foe(game, "Small", cost=4)
    big = foe(game, "Big", cost=5)
    choose(game, "Small", "Big")
    activate(game, mage)
    assert big.card in game.state.players[1].hand
    assert small in game.state.players[1].forwards
    assert mage.card in game.state.players[0].break_zone


# ------------------------------------------------------------- 3-122C
def test_artemicion_cycles_any_number_of_cards():
    game = new_game()
    a, b, c = vanilla("A"), vanilla("B"), vanilla("C")
    for x in (a, b, c):
        to_hand(game, x)
    picks = iter([a, c, None])
    game.search_choice_selector = lambda *_args: next(picks)
    enter(game, "3-122C")
    me = game.state.players[0]
    assert len(me.hand) == 3 and b in me.hand
    assert me.deck[-2:] == [a, c]


def test_artemicion_may_place_nothing():
    game = new_game()
    a = to_hand(game, vanilla("A"))
    game.search_choice_selector = lambda *_args: None
    deck_size = len(game.state.players[0].deck)
    enter(game, "3-122C")
    assert game.state.players[0].hand == [a]
    assert len(game.state.players[0].deck) == deck_size


# ------------------------------------------------------------- 3-123R
def test_famfrit_each_player_puts_a_forward_they_control_into_break_zone():
    game = new_game()
    cp(game, "Water", 3)
    mine_keep = put(game, vanilla("MineKeep"))
    mine_lose = put(game, vanilla("MineLose"))
    theirs = foe(game, "Theirs")
    choose(game, "MineLose", "Theirs")
    play(game, "3-123R")
    assert mine_keep in game.state.players[0].forwards
    assert mine_lose.card in game.state.players[0].break_zone
    assert theirs.card in game.state.players[1].break_zone


def test_famfrit_with_one_side_empty_and_ex_burst():
    game = new_game()
    theirs = foe(game)
    assert game._resolve_ex_burst(0, card("3-123R"))
    assert theirs.card in game.state.players[1].break_zone


# ------------------------------------------------------------- 3-124R
def test_izayoi_plays_a_ninja_of_cost_3_or_less():
    game = new_game()
    to_hand(game, vanilla("BigNinja", cost=4, job="Ninja"))
    to_hand(game, vanilla("Ninja", cost=2))
    enter(game, "3-124R")
    names = {p.card.name for p in game.state.players[0].forwards}
    assert "Ninja" in names and "BigNinja" not in names


def test_izayoi_illusions_stop_attack_and_block():
    game = new_game(attack_turn=True)
    izayoi = put(game, "3-124R")
    to_hand(game, "3-124R")
    cp(game, "Water", 2)
    a = foe(game, "A")
    attacker = put(game, vanilla("Atk"))
    choose(game, "A", "Atk")
    activate(game, izayoi)
    turn = game.state.turn
    assert has_keyword(a, "Cannot Block", turn, game)
    assert has_keyword(attacker, "Cannot Attack", turn, game)
    assert has_keyword(a, "Cannot Attack", turn, game)


# ------------------------------------------------------------- 3-125C
def test_ephemeral_summoner_puts_a_water_summon_on_top():
    game = new_game()
    deck = game.state.players[0].deck
    deck.insert(1, summon("FireSum", element="Fire"))
    deck.insert(2, summon("BigSum", cost=5))
    target = summon("Fits", cost=4)
    deck.insert(6, target)
    enter(game, "3-125C")
    assert deck[0] is target and not game.state.players[0].hand


# ------------------------------------------------------------- 3-126H
def eiko_game(summons):
    game = new_game()
    eiko = put(game, "3-126H")
    cp(game, "Water", 2)
    game.state.players[0].break_zone.extend(summons)
    return game, eiko


def test_eiko_adds_one_of_four_summons_and_removes_the_rest():
    summons = [summon(f"S{i}") for i in range(5)]
    game, eiko = eiko_game(summons)
    picks = iter(["S0", "S1", "S2", "S3"])
    game.search_choice_selector = lambda _g, _p, _s, cards, _r, _q: next(
        c for c in cards if c.name == next(picks)
    )
    game.option_selector = lambda _g, _p, _s, labels: 2  # keep the third
    activate(game, eiko)
    me = game.state.players[0]
    assert [c.name for c in me.hand] == ["S2"]
    assert {c.name for c in me.removed_from_game} == {"S0", "S1", "S3"}
    assert summons[4] in me.break_zone


def test_eiko_needs_four_summons_in_break_zone():
    game, eiko = eiko_game([summon(f"S{i}") for i in range(3)])
    assert ability_action(game, eiko) is None


# ------------------------------------------------------------- 3-127R
def test_eiko_backup_searches_a_category_ix_forward():
    game = new_game()
    deck = game.state.players[0].deck
    deck.insert(1, vanilla("IXBk", card_type="Backup", categories=("IX",)))
    deck.insert(3, card("3-017L"))
    enter(game, "3-127R")
    assert [c.code for c in game.state.players[0].hand] == ["3-017L"]


# ------------------------------------------------------------- 3-128C
def test_water_dancer_strips_an_opponent_forwards_abilities():
    game = new_game()
    dancer = put(game, "3-128C")
    target = put(game, "3-038H", player=1)  # Xezat: First Strike
    activate(game, dancer)
    assert not has_keyword(target, "First Strike", game.state.turn, game)


# ------------------------------------------------------------- 3-129L
def test_garnet_protection_summon_trigger_and_free_cast():
    game = new_game()
    garnet = put(game, "3-129L")
    assert game.is_protected_from(garnet, "choose", card("3-032R"), 1)
    assert not game.is_protected_from(garnet, "choose", card("3-032R"), 0)
    mine = put(game, vanilla("Mine"))
    cp(game, "Water", 2)
    to_hand(game, "3-032R")  # Shiva, cost 2
    to_hand(game, "3-135H")  # Syldra, cost 6: not offered
    target = foe(game)
    activate(game, garnet)
    assert target.dull
    assert game.power_of(mine) == 6000 and game.power_of(garnet) == 8000
    assert [c.code for c in game.state.players[0].hand] == ["3-135H"]


def test_garnet_ignores_opponent_summons():
    game = new_game()
    their_turn(game)
    garnet = put(game, "3-129L")
    cp(game, "Ice", 2, player=1)
    play(game, "3-032R", player=1)
    assert game.power_of(garnet) == 7000


# ------------------------------------------------------------- 3-130R
def test_cagnazzo_shrinks_per_two_water_characters():
    game = new_game()
    cp(game, "Water", 2)  # 2 + Cagnazzo = 3 Water Characters: 1 pair
    target = foe(game)
    enter(game, "3-130R")
    assert game.power_of(target) == 8000
    game = new_game()
    cp(game, "Water", 3)  # 4 Water Characters: 2 pairs
    target = foe(game)
    enter(game, "3-130R")
    assert game.power_of(target) == 7000


def test_cagnazzo_reduction_only_on_opponent_turn():
    game = new_game()
    cagnazzo = put(game, "3-130R")
    assert game.deal_damage(cagnazzo, 3000) == 3000
    their_turn(game)
    assert game.deal_damage(cagnazzo, 5000) == 1000


# ------------------------------------------------------------- 3-131H
def test_ghido_self_activate_and_top_of_deck():
    game = new_game()
    ghido = put(game, "3-131H", dull=True)
    cp(game, "Water", 3)
    activate(game, ghido, 1)
    assert not ghido.dull
    big = foe(game, "Big", cost=5)
    foe(game, "Small", cost=4)
    activate(game, ghido, 2)
    assert game.state.players[1].deck[0] is big.card


# ------------------------------------------------------------- 3-132R
def test_quacho_queen_pumps_per_forward_i_control():
    game = new_game()
    queen = put(game, "3-132R")
    cp(game, "Water", 2)
    a = put(game, vanilla("A"))
    put(game, vanilla("B"))
    foe(game)
    choose(game, "A")
    activate(game, queen)
    assert game.power_of(a) == 7000


# ------------------------------------------------------------- 3-133C
def test_quina_hand_power_and_eat():
    game = new_game()
    quina = put(game, "3-133C")
    to_hand(game, "3-133C")
    to_hand(game, vanilla("H"))
    assert game.power_of(quina) == 7000
    hurt = put(game, "3-110R", player=1)  # Zangetsu: action abilities
    hurt.damage = 1000
    plain = foe(game, "Plain")
    plain.damage = 1000
    choose(game, "Zangetsu")
    activate(game, quina)
    assert hurt not in game.state.players[1].forwards


def test_quina_eat_spares_a_forward_without_action_abilities():
    game = new_game()
    quina = put(game, "3-133C")
    to_hand(game, "3-133C")
    plain = foe(game, "Plain")
    plain.damage = 1000
    activate(game, quina)
    assert plain in game.state.players[1].forwards


# ------------------------------------------------------------- 3-134C
def test_summoner_returns_a_summon_from_break_zone():
    game = new_game()
    shiva = card("3-032R")
    game.state.players[0].break_zone.extend([vanilla("Fw"), shiva])
    enter(game, "3-134C")
    assert game.state.players[0].hand == [shiva]


# ------------------------------------------------------------- 3-135H
def test_syldra_bounces_up_to_two():
    game = new_game()
    cp(game, "Water", 6)
    foe(game, "A")
    b = foe(game, "B")
    foe(game, "C")
    choose(game, "A", "C")
    play(game, "3-135H")
    them = game.state.players[1]
    assert {x.name for x in them.hand} == {"A", "C"} and them.forwards == [b]


# ------------------------------------------------------------- 3-136C
def test_white_mage_reduces_its_party_damage():
    game = new_game(attack_turn=True)
    mage = put(game, "3-136C")
    mate = put(game, vanilla("Mate", 10000, element="Water"))
    other = put(game, vanilla("Other", 10000))
    assert game.deal_damage(mage, 4000) == 1000
    assert game.deal_damage(mate, 4000) == 4000  # not in a party
    attack(game, 0, 1)
    assert game.deal_damage(mate, 4000) == 1000
    assert game.deal_damage(other, 4000) == 4000


# ------------------------------------------------------------- 3-137R
def test_steiner_search_and_ix_bonus():
    game = new_game()
    game.state.players[0].deck.insert(2, card("3-127R"))
    steiner = enter(game, "3-137R")
    assert [c.code for c in game.state.players[0].hand] == ["3-127R"]
    assert game.power_of(steiner) == 6000
    put(game, "3-127R")  # a Category IX Character (Backup)
    assert game.power_of(steiner) == 7000


# ------------------------------------------------------------- 3-138H
def test_ceodore_triggers_on_my_other_water_characters():
    for mode, check in (
        (0, lambda g, t: g.power_of(t) == 9000),
        (1, lambda g, t: has_keyword(t, "First Strike", g.state.turn, g)),
        (2, lambda g, t: has_keyword(t, "Brave", g.state.turn, g)),
    ):
        game = new_game()
        ceodore = put(game, "3-138H")
        game.option_selector = lambda *_a, mode=mode: mode
        enter(game, vanilla("WaterBk", card_type="Backup", element="Water"))
        assert check(game, ceodore)


def test_ceodore_ignores_non_water_opponents_and_itself():
    game = new_game()
    ceodore = enter(game, "3-138H")
    assert game.power_of(ceodore) == 8000
    enter(game, vanilla("FireBk", card_type="Backup", element="Fire"))
    enter(game, vanilla("TheirWater", card_type="Backup", element="Water"), 1)
    assert game.power_of(ceodore) == 8000


# ------------------------------------------------------------- 3-139C
def test_knight_counts_my_backups():
    game = new_game()
    knight = put(game, "3-139C")
    cp(game, "Water", 3)
    cp(game, "Fire", 2, player=1)
    assert game.power_of(knight) == 6000


# ------------------------------------------------------------- 3-140R
def test_porom_activates_my_forwards_and_curaga():
    game = new_game()
    mine = put(game, vanilla("Mine"), dull=True)
    theirs = foe(game)
    theirs.dull = True
    porom = enter(game, "3-140R")
    assert not mine.dull and theirs.dull
    to_hand(game, "3-140R")
    choose(game, "Mine")
    activate(game, porom)
    assert game.deal_damage(mine, 4000) == 0
    assert game.deal_damage(mine, 1000) == 1000


# ------------------------------------------------------------- 3-141C
def test_mog_draws_with_eiko_and_bounces():
    game = new_game()
    enter(game, "3-141C")
    assert not game.state.players[0].hand
    put(game, "3-127R")
    mog = enter(game, "3-141C")
    assert len(game.state.players[0].hand) == 1
    mog.entered_turn = 0
    cp(game, "Water", 3)
    target = foe(game)
    activate(game, mog)
    assert target.card in game.state.players[1].hand


# ------------------------------------------------------------- 3-142H
def test_gogo_power_hit_needs_damage_this_turn():
    game = new_game()
    gogo = put(game, "3-142H")
    to_hand(game, "3-142H")
    target = foe(game)
    assert ability_action(game, gogo) is None
    gogo.damage = 1000
    choose(game, "Foe")
    activate(game, gogo)
    assert target.card in game.state.players[1].break_zone
    # No opponent Forward left: its state trigger puts Gogo away.
    assert gogo.card in game.state.players[0].break_zone


# ------------------------------------------------------------- 3-143C
def test_leonora_searches_palom_or_porom():
    game = new_game()
    game.state.players[0].deck.insert(3, card("3-140R"))
    enter(game, "3-143C")
    assert [c.code for c in game.state.players[0].hand] == ["3-140R"]
    game = new_game()
    game.state.players[0].deck.insert(0, card("3-016H"))
    game._resolve_ex_burst(0, card("3-143C"))
    assert [c.code for c in game.state.players[0].hand] == ["3-016H"]


# ------------------------------------------------------------- 3-144L
def test_lenna_enter_plays_a_cheap_water_forward_from_break_zone():
    game = new_game()
    bz = game.state.players[0].break_zone
    fire = vanilla("FireCheap", cost=1, element="Fire")
    water = vanilla("WaterCheap", cost=2, element="Water")
    bz.extend([fire, water, vanilla("WaterBig", cost=3, element="Water")])
    enter(game, "3-144L")
    names = {p.card.name for p in game.state.players[0].forwards}
    assert names == {"Lenna", "WaterCheap"}


def test_lenna_arise_excludes_light_and_dark_and_is_turn_only():
    game = new_game()
    lenna = put(game, "3-144L")
    to_hand(game, "3-144L")
    cp(game, "Water", 4)
    light = next(c for c in CARDS if c.card_type == "Forward" and "Light" in c.elements)
    bz = game.state.players[0].break_zone
    bz.append(light)
    assert ability_action(game, lenna) is None
    big = vanilla("Big", 9000, cost=7)
    bz.append(big)
    activate(game, lenna)
    assert any(p.card is big for p in game.state.players[0].forwards)
    other = new_game()
    their_lenna = put(other, "3-144L", player=1)
    to_hand(other, "3-144L", player=1)
    cp(other, "Water", 4, player=1)
    other.state.players[1].break_zone.append(vanilla("Big"))
    assert ability_action(other, their_lenna) is None


# ------------------------------------------------------------- 3-152S
def test_garnet_starter_casts_a_cheap_water_summon_free():
    game = new_game()
    deck = game.state.players[0].deck
    deck.insert(1, card("3-032R"))  # Ice: not offered
    deck.insert(2, card("3-135H"))  # Water, cost 6: not offered
    deck.insert(5, card("1-170C"))  # Fairy: activate a Forward, draw 1
    mine = put(game, vanilla("Mine"), dull=True)
    choose(game, "Mine")
    enter(game, "3-152S")
    me = game.state.players[0]
    assert not mine.dull and len(me.hand) == 1
    assert any(c.code == "1-170C" for c in me.break_zone)
    assert not any(b.dull for b in me.backups)  # no cost paid


def test_garnet_starter_puts_an_uncast_summon_into_break_zone():
    game = new_game()
    water = summon("Tide", cost=2)
    game.state.players[0].deck.insert(2, water)
    answers = iter([True, False])  # search: yes; cast: no
    game.optional_selector = lambda *_a: next(answers)
    enter(game, "3-152S")
    assert water in game.state.players[0].break_zone
    assert water not in game.state.players[0].deck
