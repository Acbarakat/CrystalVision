"""Opus III Lightning cards (3-097R .. 3-120C, 3-151S): one test group per card.

Real engine, real Lua scripts: abilities are activated with real payments,
triggers come from engine events. Rulings: Game Research (see the PR).
"""

from __future__ import annotations

from crystalvision.simulation.engine.abilities import has_keyword
from crystalvision.simulation.engine.actions import Block

from .opus3_support import (
    CARDS,
    ability_action,
    activate,
    attack,
    block,
    break_now,
    card,
    choose,
    cp,
    enter,
    Phase,
    new_game,
    pass_until,
    play,
    put,
    to_hand,
    vanilla,
)


def foe(game, tag="Foe", power=9000, cost=3, player=1, **kw):
    return put(game, vanilla(tag, power, cost, **kw), player)


def cadet(tag, card_type="Forward", **kw):
    return vanilla(tag, job="Class Zero Cadet", card_type=card_type, **kw)


def named(name):
    return next(c for c in CARDS if c.name == name)


# ------------------------------------------------------------- 3-097R
def test_arecia_searches_a_type_0_forward():
    game = new_game()
    deck = game.state.players[0].deck
    deck.insert(1, vanilla("T0Bk", card_type="Backup", categories=("TYPE-0",)))
    deck.insert(3, card("3-003R"))
    enter(game, "3-097R")
    assert [c.code for c in game.state.players[0].hand] == ["3-003R"]


# ------------------------------------------------------------- 3-098R
def test_angeal_break_searches_zack():
    game = new_game()
    angeal = put(game, "3-098R")
    game.state.players[0].deck.insert(5, card("3-012L"))
    break_now(game, angeal)
    assert [c.code for c in game.state.players[0].hand] == ["3-012L"]


def test_angeal_removed_from_game_does_not_search():
    game = new_game()
    angeal = put(game, "3-098R")
    game.state.players[0].deck.insert(0, card("3-012L"))
    angeal.break_zone_removal_turn = game.state.turn
    break_now(game, angeal)
    assert not game.state.players[0].hand


# ------------------------------------------------------------- 3-099R
def test_angeal_penance_haste_name_and_breaks_a_damaged_forward():
    game = new_game()
    penance = put(game, "3-099R", entered_turn=1)
    assert has_keyword(penance, "Haste", game.state.turn, game)
    from crystalvision.simulation.engine.abilities import _card_name_matches

    assert _card_name_matches(penance.card, "Angeal")
    hurt = foe(game, "Hurt", power=20000)
    hurt.damage = 1000
    clean = foe(game, "Clean")
    choose(game, "Clean", "Hurt")  # Clean is not offered
    attack(game, 0)
    block(game)
    assert hurt not in game.state.players[1].forwards
    assert clean in game.state.players[1].forwards


# ------------------------------------------------------------- 3-100L
def test_exdeath_attack_strips_opponent_jobs_until_end_of_turn():
    game = new_game(attack_turn=True)
    put(game, "3-100L")
    theirs = foe(game, "Cadet", job="Class Zero Cadet")
    mine = put(game, cadet("MyCadet"))
    attack(game, 0)
    assert not game.has_job(theirs, "Class Zero Cadet")
    assert game.has_job(mine, "Class Zero Cadet")
    late = foe(game, "Late", job="Knight")  # entered after: unaffected
    assert game.has_job(late, "Knight")
    game.state.turn += 1
    assert game.has_job(theirs, "Class Zero Cadet")


def test_exdeath_grand_cross_removes_everything_else():
    game = new_game()
    exdeath = put(game, "3-100L")
    to_hand(game, "3-100L")
    cp(game, "Lightning", 7)
    put(game, vanilla("Mine"))
    foe(game)
    for player in game.state.players:
        player.break_zone.append(vanilla("Old"))
    activate(game, exdeath)
    me, them = game.state.players
    assert me.forwards == [exdeath] and not them.forwards
    assert not me.backups and not them.backups  # paid Backups too
    # The Special's discarded Exdeath went to the Break Zone as a cost, so
    # it is removed with the rest.
    assert not me.break_zone and not them.break_zone
    assert len(me.removed_from_game) == 10 and len(them.removed_from_game) == 2


# ------------------------------------------------------------- 3-101R
def test_enuo_may_remove_broken_characters_of_either_player():
    game = new_game()
    put(game, "3-101R")
    mine = put(game, vanilla("Mine"))
    theirs = foe(game)
    break_now(game, theirs)
    assert theirs.card in game.state.players[1].removed_from_game
    game.optional_selector = lambda *_a: False
    break_now(game, mine)
    assert mine.card in game.state.players[0].break_zone


def test_enuo_ability_removes_a_break_zone_card_and_needs_one():
    game = new_game()
    enuo = put(game, "3-101R")
    cp(game, "Lightning", 1)
    assert ability_action(game, enuo) is None
    old = vanilla("Old")
    game.state.players[1].break_zone.append(old)
    activate(game, enuo)
    assert game.state.players[1].removed_from_game == [old]


# ------------------------------------------------------------- 3-102R
def test_odin_breaks_7000_or_less_or_anything_with_a_cadet():
    game = new_game()
    cp(game, "Lightning", 4)
    big = foe(game, "Big", power=8000)
    play(game, "3-102R")
    assert big in game.state.players[1].forwards
    small = foe(game, "Small", power=7000)
    cp(game, "Lightning", 4)
    choose(game, "Small")
    play(game, "3-102R")
    assert small not in game.state.players[1].forwards
    put(game, cadet("Cadet"))
    cp(game, "Lightning", 4)
    choose(game, "Big")
    play(game, "3-102R")
    assert big not in game.state.players[1].forwards


# ------------------------------------------------------------- 3-103H
def test_gilgamesh_four_element_abilities():
    game = new_game()
    gil = put(game, "3-103H", entered_turn=1)
    for element in ("Fire", "Wind", "Earth", "Lightning"):
        cp(game, element, 1)
    target = foe(game, power=20000)
    choose(game, "Foe")
    activate(game, gil, 1)
    assert target.damage == 2000
    activate(game, gil, 2)
    assert game.is_protected_from(gil, "choose", card("3-032R"), 1)
    assert not game.is_protected_from(gil, "choose", put(game, "3-035R", 1), 1)
    activate(game, gil, 3)
    assert game.power_of(gil) == 9000
    activate(game, gil, 4)
    assert has_keyword(gil, "Haste", game.state.turn, game)


# ------------------------------------------------------------- 3-104C
def test_queen_first_strike_with_another_cadet_character():
    game = new_game()
    queen = put(game, "3-104C")
    turn = game.state.turn
    assert not has_keyword(queen, "First Strike", turn, game)
    put(game, cadet("CB", card_type="Backup"))  # any Character
    assert has_keyword(queen, "First Strike", turn, game)


def test_queen_speedrush_haste_and_unblockable():
    game = new_game(attack_turn=True)
    queen = put(game, "3-104C", entered_turn=2)  # entered this turn
    to_hand(game, "3-104C")
    foe(game, "Blocker")
    activate(game, queen)
    assert has_keyword(queen, "Haste", game.state.turn, game)
    attack(game, 0)
    assert not [a for a in game.legal_actions() if isinstance(a, Block)]


# ------------------------------------------------------------- 3-105C
def test_black_waltz_3_shrinks_by_my_hand_size():
    game = new_game()
    for i in range(3):
        to_hand(game, vanilla(f"H{i}"))
    target = foe(game)
    enter(game, "3-105C")
    assert game.power_of(target) == 6000
    game.state.players[0].hand.clear()
    other = foe(game, "Other")
    choose(game, "Other")
    game._resolve_ex_burst(0, card("3-105C"))
    assert game.power_of(other) == 9000


# ------------------------------------------------------------- 3-106C
def test_black_mage_shrinks_8000_with_four_black_mages():
    game = new_game()
    for code in ("3-106C", "3-107C", "3-106C"):
        put(game, code)
    target = foe(game, power=20000)
    enter(game, "3-106C")
    assert game.power_of(target) == 12000
    game = new_game()
    put(game, "3-106C")
    target = foe(game, power=20000)
    enter(game, "3-106C")
    assert game.power_of(target) == 20000


# ------------------------------------------------------------- 3-107C
def test_black_mage_breaks_an_active_cost_3_or_less_forward():
    game = new_game()
    mage = put(game, "3-107C")
    cp(game, "Lightning", 4)
    dull = foe(game, "Dull", cost=2)
    dull.dull = True
    big = foe(game, "Big", cost=4)
    small = foe(game, "Small", cost=3)
    choose(game, "Dull", "Big", "Small")
    activate(game, mage)
    them = game.state.players[1].forwards
    assert small not in them and dull in them and big in them


# ------------------------------------------------------------- 3-108H
def test_kelger_haste_plays_a_dawn_warrior_and_lupine_attack():
    game = new_game()
    to_hand(game, "3-038H")  # Xezat: Dawn Warrior
    kelger = enter(game, "3-108H")
    assert has_keyword(kelger, "Haste", game.state.turn, game)
    assert any(p.card.code == "3-038H" for p in game.state.players[0].forwards)
    to_hand(game, "3-108H")
    activate(game, kelger)
    assert game.power_of(kelger) == 14000


def test_kelger_does_not_offer_other_jobs():
    game = new_game()
    to_hand(game, vanilla("Knight", job="Knight"))
    enter(game, "3-108H")
    assert len(game.state.players[0].hand) == 1


# ------------------------------------------------------------- 3-109C
def test_sice_attack_shrinks_per_cadet_character():
    game = new_game(attack_turn=True)
    put(game, "3-109C")
    put(game, cadet("CB", card_type="Backup"))
    target = foe(game, power=9000)
    attack(game, 0)
    assert game.power_of(target) == 7000  # Sice + the Backup
    block(game)


def test_sice_black_hole():
    game = new_game()
    sice = put(game, "3-109C")
    target = foe(game, power=9000)
    to_hand(game, "3-109C")
    cp(game, "Lightning", 1)
    choose(game, "Foe")
    activate(game, sice)
    assert game.power_of(target) == 5000


# ------------------------------------------------------------- 3-110R
def test_zangetsu_edge_gated_7000_and_lightning_4000():
    game = new_game()
    zangetsu = put(game, "3-110R")
    cp(game, "Lightning", 1)
    assert ability_action(game, zangetsu, 1) is None
    target = foe(game, power=20000)
    choose(game, "Foe")
    activate(game, zangetsu, 2)
    assert target.damage == 4000
    zangetsu.dull = False
    put(game, named("Edge"))
    cp(game, "Fire", 1)
    activate(game, zangetsu, 1)
    assert target.damage == 11000


# ------------------------------------------------------------- 3-111H
def test_jack_cannot_block_and_skips_next_activation():
    game = new_game(attack_turn=True)
    jack = put(game, "3-111H")
    assert game._is_block_legal(put(game, vanilla("A"), 1), jack) is False
    attack(game, 0)
    assert jack.skip_next_activation


def test_jack_reflex_activates_and_loses_abilities():
    game = new_game(attack_turn=True)
    jack = put(game, "3-111H")
    to_hand(game, "3-111H")
    cp(game, "Lightning", 1)
    attack(game, 0)
    block(game)
    pass_until(game, lambda: game.state.phase is Phase.MAIN_2)
    assert jack.dull
    activate(game, jack)
    assert not jack.dull
    # Loses "cannot block" and the attack trigger this turn.
    attacker = put(game, vanilla("A"), 1)
    assert game._is_block_legal(attacker, jack)
    assert jack.skip_next_activation  # already set: not undone


# ------------------------------------------------------------- 3-112H
def test_exodus_breaks_both_selected_costs():
    game = new_game()
    cp(game, "Lightning", 4)
    two = put(game, vanilla("Two", cost=2))
    three = foe(game, "Three", cost=3)
    four = foe(game, "Four", cost=4)
    picks = iter([2, 3])
    game.option_selector = lambda *_a: next(picks)
    play(game, "3-112H")
    assert two not in game.state.players[0].forwards
    assert three not in game.state.players[1].forwards
    assert four in game.state.players[1].forwards


def test_exodus_unused_number_breaks_nothing():
    game = new_game()
    cp(game, "Lightning", 4)
    keep = foe(game, "Keep", cost=3)
    game.option_selector = lambda _g, _p, _s, numbers: len(numbers) - 1
    play(game, "3-112H")
    assert keep in game.state.players[1].forwards


# ------------------------------------------------------------- 3-113R
def test_nine_attack_pumps_a_forward_per_cadet_forward():
    game = new_game(attack_turn=True)
    nine = put(game, "3-113R")
    put(game, cadet("C"))
    put(game, cadet("CB", card_type="Backup"))  # Backups do not count
    choose(game, "Nine")
    attack(game, 0)
    assert game.power_of(nine) == 10000


def test_nine_primal_roar_stops_all_blocks():
    game = new_game(attack_turn=True)
    nine = put(game, "3-113R")
    to_hand(game, "3-113R")
    cp(game, "Lightning", 4)
    foe(game)
    activate(game, nine)
    attack(game, 0)
    assert not [a for a in game.legal_actions() if isinstance(a, Block)]


# ------------------------------------------------------------- 3-114C
def test_freya_cherry_blossom_counts_dragoon_forwards():
    game = new_game()
    freya = put(game, "3-114C")
    turn = game.state.turn
    assert has_keyword(freya, "Haste", turn, game)
    assert has_keyword(freya, "First Strike", turn, game)
    to_hand(game, "3-114C")
    cp(game, "Lightning", 2)
    put(game, "3-120C")  # Card Name Dragoon
    put(game, vanilla("DragoonBk", card_type="Backup", job="Dragoon"))
    target = foe(game, power=20000)
    activate(game, freya)
    assert target.damage == 4000  # one event: Freya + Dragoon


# ------------------------------------------------------------- 3-115C
def test_cannoneer_puts_itself_and_another_backup_in_break_zone():
    game = new_game()
    cannoneer = put(game, "3-115C")
    cp(game, "Lightning", 2)
    extra = put(game, vanilla("Extra", card_type="Backup", element="Lightning"))
    target = foe(game, power=20000)
    choose(game, "Foe")
    activate(
        game,
        cannoneer,
        payment=lambda options: next(
            o
            for o in options
            if o.sacrifice_backup is not None
            and game.state.players[0].backups[o.sacrifice_backup] is extra
        ),
    )
    assert target.damage == 7000
    bz = game.state.players[0].break_zone
    assert cannoneer.card in bz and extra.card in bz


def test_cannoneer_cannot_sacrifice_itself_as_the_other_backup():
    game = new_game()
    cannoneer = put(game, "3-115C")
    cp(game, "Lightning", 2)
    # Both other Backups pay the CP: none is left to put in the Break Zone.
    assert ability_action(game, cannoneer) is None
    cp(game, "Earth", 1)
    action = ability_action(game, cannoneer)
    options = game.payment_options_for_action(action, player_index=0)
    backups = game.state.players[0].backups
    assert options
    assert all(backups[o.sacrifice_backup] is not cannoneer for o in options)


# ------------------------------------------------------------- 3-116C
def test_mystic_knight_break_deals_4000():
    game = new_game()
    knight = put(game, "3-116C")
    target = foe(game, power=20000)
    break_now(game, knight)
    assert target.damage == 4000


# ------------------------------------------------------------- 3-117C
def test_simulacrum_of_a_hero_two_pings():
    game = new_game()
    hero = put(game, "3-117C")
    cp(game, "Lightning", 3)
    target = foe(game, power=20000)
    choose(game, "Foe")
    activate(game, hero, 1)
    assert target.damage == 1000
    hero.dull = False
    activate(game, hero, 2)
    assert target.damage == 4000


# ------------------------------------------------------------- 3-118H
def test_lightning_enter_puts_odin_on_top_and_gestalt_drive():
    game = new_game()
    odin = card("3-102R")
    game.state.players[0].break_zone.append(odin)
    lightning = enter(game, "3-118H")
    assert game.state.players[0].deck[0] is odin
    lightning.entered_turn = 0
    to_hand(game, "3-118H")
    to_hand(game, "3-102R")
    to_hand(game, vanilla("NotOdin"))
    cp(game, "Lightning", 2)
    a = foe(game, "A", cost=4)
    b = foe(game, "B", cost=2)
    c = foe(game, "C", cost=5)
    choose(game, "A", "B")
    activate(game, lightning)
    them = game.state.players[1].forwards
    assert a not in them and b not in them and c in them
    assert [x.name for x in game.state.players[0].hand] == ["NotOdin"]


def test_lightning_gestalt_drive_needs_an_odin_in_hand():
    game = new_game()
    lightning = put(game, "3-118H")
    to_hand(game, "3-118H")
    to_hand(game, vanilla("NotOdin"))
    cp(game, "Lightning", 2)
    assert ability_action(game, lightning) is None


def test_lightning_may_leave_odin_in_the_break_zone():
    game = new_game()
    odin = card("3-102R")
    game.state.players[0].break_zone.append(odin)
    game.optional_selector = lambda *_a: False
    game._resolve_ex_burst(0, card("3-118H"))
    assert odin in game.state.players[0].break_zone


# ------------------------------------------------------------- 3-119L
def test_ramza_counts_other_fft_forwards_and_boosts_one():
    game = new_game()
    ramza = put(game, "3-119L", entered_turn=1)
    fft = put(game, vanilla("FFT", categories=("FFT",)), entered_turn=1)
    put(game, vanilla("FFTBk", card_type="Backup", categories=("FFT",)))
    assert game.power_of(ramza) == 8000
    cp(game, "Lightning", 3)
    choose(game, "FFT")
    activate(game, ramza)
    turn = game.state.turn
    assert game.power_of(fft) == 6000
    assert has_keyword(fft, "Haste", turn, game)
    assert has_keyword(fft, "First Strike", turn, game)


# ------------------------------------------------------------- 3-120C
def test_dragoon_gains_haste():
    game = new_game()
    dragoon = put(game, "3-120C", entered_turn=1)
    cp(game, "Lightning", 1)
    assert not has_keyword(dragoon, "Haste", game.state.turn, game)
    activate(game, dragoon)
    assert has_keyword(dragoon, "Haste", game.state.turn, game)


# ------------------------------------------------------------- 3-151S
def test_queen_starter_dulls_with_two_cadets_breaks_with_five():
    game = new_game()
    target = foe(game)
    enter(game, "3-151S")  # Queen alone: 1 Cadet
    assert not target.dull
    game = new_game()
    put(game, cadet("C1"))
    target = foe(game)
    enter(game, "3-151S")
    assert target.dull and target in game.state.players[1].forwards
    game = new_game()
    for i in range(4):
        put(game, cadet(f"C{i}"))
    target = foe(game)
    put(game, "3-151S")  # 5 Cadet Forwards with Queen
    game._resolve_ex_burst(0, card("3-151S"))
    assert target not in game.state.players[1].forwards
