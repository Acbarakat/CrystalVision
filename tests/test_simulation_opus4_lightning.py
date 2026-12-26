"""Opus IV Lightning cards (4-097H .. 4-120R) on the real engine (issue #37)."""

from __future__ import annotations

from dataclasses import replace

from .opus4_support import (
    activate,
    backup,
    break_now,
    break_zone,
    card,
    cast,
    choose,
    codes,
    cp,
    deck,
    enter,
    ex_burst,
    forwards,
    fwd,
    has,
    hold_priority,
    mode,
    monster,
    monster_card,
    new_game,
    on_field,
    put,
    searcher,
    settle,
    to_hand,
    usable,
    vanilla,
)


# -- 4-097H Ark Angel EV ------------------------------------------------------
def test_ark_angel_ev_reduces_character_damage_but_not_summons():
    game = new_game()
    ark = put(game, "4-097H", player=1)
    brute = fwd(game, "Brute", power=20000)
    assert game.deal_damage(ark, 5000, source=brute, kind="battle") == 3000
    attacker = backup(game, "B")
    assert game.deal_damage(ark, 3000, source=attacker, kind="ability") == 1000
    ark.damage = 0
    choose(game, "Ark Angel EV")
    cast(game, "4-003C")
    assert ark.damage == 4000


# -- 4-098H Azul ------------------------------------------------------------------
def test_azul_revives_a_cheap_lightning_monster_and_may_decline():
    for accept in (True, False):
        game = new_game()
        azul = put(game, "4-098H")
        good = monster_card("Good", cost=3, element="Lightning")
        dear = monster_card("Dear", cost=4, element="Lightning")
        wet = monster_card("Wet", cost=2, element="Water")
        break_zone(game, dear, wet, good)
        if not accept:
            searcher(game)
        break_now(game, azul)
        assert [m.card for m in game.state.players[0].monsters] == (
            [good] if accept else []
        )


# -- 4-099C Usher ----------------------------------------------------------------------
def test_usher_search():
    game = new_game()
    wanted = vanilla("DGS", name="DGS Trooper 1st Class")
    deck(game, wanted)
    enter(game, "4-099C")
    assert game.state.players[0].hand == [wanted]
    deck(game, "4-099C")
    searcher(game, "Usher")
    assert ex_burst(game, "4-099C")
    assert len(game.state.players[0].hand) == 1  # Usher is not named by it


# -- 4-100C Esthar Soldier -----------------------------------------------------------
def test_esthar_soldier_dulls_a_cheap_opposing_forward():
    game = new_game()
    mine = fwd(game, "Mine", cost=2)
    dear = fwd(game, "Dear", player=1, cost=5)
    cheap = fwd(game, "Cheap", player=1, cost=4)
    enter(game, "4-100C")
    assert (cheap.dull, dear.dull, mine.dull) == (True, False, False)


# -- 4-101H Orlandeau -----------------------------------------------------------------
def test_orlandeau_breaks_a_damaged_forward_and_shadowblade():
    game = new_game()
    fresh = fwd(game, "Fresh", player=1)
    hurt = fwd(game, "Hurt", player=1)
    hurt.damage = 1000
    orlandeau = enter(game, "4-101H")
    assert on_field(game, fresh) and not on_field(game, hurt)
    orlandeau.dull = True
    cp(game, "Lightning", 2)
    to_hand(game, "4-101H")
    target = fwd(game, "T", player=1, power=10000)
    choose(game, "T")
    activate(game, orlandeau)
    assert game.power_of(target) == 3000 and not orlandeau.dull


# -- 4-102R Black Waltz 3 ----------------------------------------------------------
def test_black_waltz_3_weakens_on_enter_and_leave():
    game = new_game()
    target = fwd(game, "T", player=1, power=9000)
    choose(game, "T")
    waltz = enter(game, "4-102R")
    assert game.power_of(target) == 7000
    break_now(game, waltz)
    assert game.power_of(target) == 5000
    game._finish_end_turn()
    assert game.power_of(target) == 9000


# -- 4-104R Lancer ---------------------------------------------------------------------
def test_lancer_grants_first_strike():
    game = new_game()
    lancer = put(game, "4-104R")
    target = fwd(game, "T")
    activate(game, lancer)
    assert has(game, target, "First Strike") and not on_field(game, lancer)


# -- 4-105R Dycedarg --------------------------------------------------------------------
def test_dycedarg_damages_an_active_opposing_forward():
    game = new_game()
    dycedarg = put(game, "4-105R")
    dull = fwd(game, "Dull", player=1)
    dull.dull = True
    active = fwd(game, "Active", player=1)
    mine = fwd(game, "Mine")
    break_now(game, dycedarg)
    assert (active.damage, dull.damage, mine.damage) == (7000, 0, 0)


# -- 4-106C Dragon -------------------------------------------------------------------------
def test_dragon_breaks_cost_four_or_less():
    for number, make, cps in ((1, monster, 1), (2, fwd, 2)):
        game = new_game()
        dragon = put(game, "4-106C")
        cp(game, "Lightning", cps)
        big = make(game, "Big", player=1, cost=5)
        small = make(game, "Small", player=1, cost=4)
        choose(game, "Small")
        activate(game, dragon, number)
        assert on_field(game, big) and not on_field(game, small)
        assert not on_field(game, dragon)


# -- 4-107R Nashu ------------------------------------------------------------------------------
def test_nashu_grants_hildibrand_haste_and_power():
    game = new_game(attack_turn=True)
    hildibrand = put(game, "4-109H", entered_turn=2)
    theirs = put(game, "4-109H", player=1, entered_turn=2)
    assert not has(game, hildibrand, "Haste")
    nashu = put(game, "4-107R")
    assert has(game, hildibrand, "Haste")
    assert not has(game, theirs, "Haste")
    activate(game, nashu)
    assert game.power_of(hildibrand) == 9000 and game.power_of(theirs) == 7000


# -- 4-109H Hildibrand ---------------------------------------------------------------------
def manderville(game):
    hildibrand = put(game, "4-109H")
    cp(game, "Lightning")
    to_hand(game, "4-109H")
    activate(game, hildibrand)
    return hildibrand


def test_manderville_dance_plays_a_forward_dull_or_discards_other_cards():
    game = new_game()
    top = vanilla("Top")
    deck(game, top)
    manderville(game)
    played = game.state.players[0].forwards[-1]
    assert played.card is top and played.dull
    game = new_game()
    summon = card("4-003C")
    deck(game, summon)
    manderville(game)
    assert summon in game.state.players[0].break_zone


def test_manderville_dance_name_clash_sends_both_to_the_break_zone():
    # Game Research: CR 7.7.3 / 12.4.6 for a Forward deployed by an effect.
    game = new_game()
    named = replace(vanilla("Twin"), multicard=False)
    twin = put(game, named)
    again = replace(vanilla("Twin2", name="Twin"), multicard=False)
    deck(game, again)
    manderville(game)
    assert not on_field(game, twin)
    assert {named, again} <= set(game.state.players[0].break_zone)
    assert forwards(game, 0) == ["Hildibrand"]


# -- 4-110R King of Burmecia ------------------------------------------------------------
def test_king_of_burmecia_searches_a_dragoon_forward():
    game = new_game()
    lancer = vanilla("Lancer", card_type="Backup", job="Dragoon")
    rider = vanilla("Rider", job="Dragoon")
    deck(game, lancer, rider)
    enter(game, "4-110R")
    assert game.state.players[0].hand == [rider]


# -- 4-112C Magus -------------------------------------------------------------------------
def test_magus_deals_more_with_five_standard_units():
    for units, expected in ((3, 7000), (4, 9000)):
        game = new_game()
        for index in range(units):
            backup(game, f"U{index}", job="Standard Unit")
        target = fwd(game, "T", player=1, power=20000)
        enter(game, "4-112C")  # a Standard Unit itself
        assert target.damage == expected


# -- 4-113C Magus -----------------------------------------------------------------------------
def test_magus_sacrifice_hits_an_active_forward():
    game = new_game()
    magus = put(game, "4-113C")
    dull = fwd(game, "Dull", player=1)
    dull.dull = True
    assert not usable(game, magus)
    active = fwd(game, "Active", player=1)
    activate(game, magus)
    assert active.damage == 4000 and dull.damage == 0


# -- 4-114L Raiden ---------------------------------------------------------------------------
def test_raiden_chooses_which_to_remove_on_resolution():
    game = new_game()
    a = fwd(game, "A", player=1)
    b = fwd(game, "B", player=1)
    choose(game, "A", "B")
    mode(game, 1)  # remove the second one chosen
    cast(game, "4-114L")
    assert not on_field(game, a) and not on_field(game, b)
    them = game.state.players[1]
    assert codes(them.removed_from_game) == ["T-B"]
    assert codes(them.break_zone) == ["T-A"]


def test_raiden_single_target_is_removed():
    game = new_game()
    fwd(game, "A", player=1)
    cast(game, "4-114L")
    assert codes(game.state.players[1].removed_from_game) == ["T-A"]


def test_raiden_survivor_is_removed_when_the_other_left():
    # FAQ for the same wording (13-127H, 13-121R): the remaining Forward takes
    # the first effect.
    game = new_game()
    a = fwd(game, "A", player=1)
    b = fwd(game, "B", player=1)
    hold_priority(game)
    choose(game, "A", "B")
    cast(game, "4-114L", resolve=False)
    assert game.state.stack
    break_now(game, a)
    settle(game)
    assert not on_field(game, b)
    assert codes(game.state.players[1].removed_from_game) == ["T-B"]


# -- 4-115L Lightning ------------------------------------------------------------------------
def test_lightning_dulls_with_another_xiii_character():
    for helper in (False, True):
        game = new_game()
        if helper:
            backup(game, "B", categories=("XIII",))
        target = fwd(game, "T", player=1)
        enter(game, "4-115L")
        assert target.dull is helper


def test_lightning_discard_reenters_dull_and_retriggers():
    game = new_game()
    backup(game, "B", categories=("XIII",))
    original = put(game, "4-115L")
    original.damage = 5000
    assert not usable(game, original)
    to_hand(game, "4-115L")
    target = fwd(game, "T", player=1)
    activate(game, original)
    [again] = game.state.players[0].forwards
    assert again is not original and again.dull and again.damage == 0
    assert target.dull
    assert not game.state.players[0].hand


# -- 4-116C Ramuh ------------------------------------------------------------------------------
def test_ramuh_modes():
    game = new_game()
    small = fwd(game, "Small", player=1, cost=2)
    big = fwd(game, "Big", player=1, cost=3)
    cast(game, "4-116C")
    assert not on_field(game, small) and on_field(game, big)
    game = new_game()
    pet = monster(game, "Pet", player=1, cost=2)
    cast(game, "4-116C")  # only the Monster action has a choice
    assert not on_field(game, pet)


# -- 4-117R Ramza ----------------------------------------------------------------------------
def test_ramza_reactivates_when_own_forward_is_put_into_break_zone():
    game = new_game()
    ramza = put(game, "4-117R", dull=True)
    theirs = fwd(game, "Theirs", player=1)
    helper = backup(game, "B")
    mine = fwd(game, "Mine")
    break_now(game, theirs)
    break_now(game, helper)
    assert ramza.dull
    break_now(game, mine)
    assert not ramza.dull


def test_ramza_two_dull_abilities():
    game = new_game()
    ramza = put(game, "4-117R")
    target = fwd(game, "T", power=5000)
    choose(game, "T")
    activate(game, ramza, 1)
    assert has(game, target, "Haste") and ramza.dull
    ramza.dull = False
    activate(game, ramza, 2)
    assert game.power_of(target) == 6000


# -- 4-118C Yeoman -----------------------------------------------------------------------
def test_yeoman_first_strike_and_draw():
    game = new_game()
    yeoman = put(game, "4-118C")
    assert not usable(game, yeoman)
    target = fwd(game, "T")
    activate(game, yeoman)
    assert has(game, target, "First Strike")
    assert len(game.state.players[0].hand) == 1


# -- 4-119C Dragoon -----------------------------------------------------------------------
def test_dragoon_pumps_once_per_turn():
    game = new_game()
    dragoon = put(game, "4-119C")
    cp(game, "Lightning", 2)
    activate(game, dragoon)
    assert game.power_of(dragoon) == card("4-119C").power + 2000
    assert not usable(game, dragoon)


# -- 4-120R Restrictor ----------------------------------------------------------------------
def test_restrictor_searches_tsviets():
    game = new_game()
    deck(game, "4-098H")
    enter(game, "4-120R")
    assert codes(game.state.players[0].hand) == ["4-098H"]
