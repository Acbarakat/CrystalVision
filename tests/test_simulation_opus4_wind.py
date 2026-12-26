"""Opus IV Wind cards (4-049C .. 4-072H) on the real engine (issue #37)."""

from __future__ import annotations

from dataclasses import replace

from .opus4_support import (
    activate,
    attack,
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
    fwd,
    has,
    mode,
    monster,
    new_game,
    on_field,
    put,
    searcher,
    to_hand,
    usable,
    vanilla,
)


# -- 4-049C Ahriman -----------------------------------------------------------
def test_ahriman_breaks_cost_five_or_more():
    for number, kind in ((1, "Monster"), (2, "Forward")):
        game = new_game()
        ahriman = put(game, "4-049C")
        cp(game, "Wind")
        make = monster if kind == "Monster" else fwd
        small = make(game, "Small", player=1, cost=4)
        assert not usable(game, ahriman, number)
        big = make(game, "Big", player=1, cost=5)
        activate(game, ahriman, number)
        assert on_field(game, small) and not on_field(game, big)
        assert not on_field(game, ahriman)


# -- 4-050R A-Ruhn-Senna --------------------------------------------------------
def test_a_ruhn_senna_search():
    for wanted in ("4-055H", "4-071R"):
        game = new_game()
        deck(game, wanted)
        searcher(game, wanted)
        enter(game, "4-050R")
        assert codes(game.state.players[0].hand) == [wanted]


# -- 4-052C Alexander -----------------------------------------------------------
def test_alexander_modes():
    game = new_game()
    target = monster(game, "M", player=1)
    mine = backup(game, "B", dull=True)
    mode(game, 0)
    cast(game, "4-052C")
    assert not on_field(game, target)
    game = new_game()
    mine = backup(game, "B", dull=True)
    theirs = backup(game, "Theirs", player=1, dull=True)
    cast(game, "4-052C")  # no Monster: only the second action can be selected
    assert not mine.dull and theirs.dull
    assert len(game.state.players[0].hand) == 1


# -- 4-053R Ezel ----------------------------------------------------------------
def test_ezel_activates_forwards_on_opposing_summon_only():
    game = new_game()
    ezel = put(game, "4-053R", dull=True)
    ally = fwd(game, "Ally")
    ally.dull = True
    fwd(game, "Theirs", player=1)
    choose(game, "Theirs")
    cast(game, "4-003C")  # own Summon
    assert ezel.dull and ally.dull
    choose(game, "Theirs")
    cast(game, "4-003C", player=1)
    assert not ally.dull and not ezel.dull


# -- 4-054L Onion Knight ------------------------------------------------------
def test_onion_knight_enter_damage_and_recovery_of_non_wind_knight():
    game = new_game()
    break_zone(game, "4-054L")  # Wind: excluded
    other = vanilla("OK", name="Onion Knight", element="Fire")
    break_zone(game, other)
    target = fwd(game, "T", player=1)
    choose(game, "T")
    enter(game, "4-054L")
    assert target.damage == 3000
    assert game.state.players[0].hand == [other]


def test_onion_knight_other_copy_entering_does_not_recover():
    game = new_game()
    put(game, "4-054L")
    other = vanilla("OK", name="Onion Knight", element="Fire")
    break_zone(game, other)
    enter(game, vanilla("OK2", name="Onion Knight", element="Water"))
    assert not game.state.players[0].hand


def test_onion_knight_attack_damage():
    game = new_game(attack_turn=True)
    put(game, "4-054L")
    target = fwd(game, "T", player=1)
    choose(game, "T")
    attack(game, 0)
    assert target.damage == 3000


def test_onion_knight_job_change():
    game = new_game()
    knight = put(game, "4-054L")
    fwd(game, "T", player=1)
    sage = vanilla("Sage", name="Onion Knight", element="Water", job="Sage")
    wrong = vanilla("Ninja", name="Onion Knight", element="Water", job="Ninja")
    deck(game, wrong, sage)
    to_hand(game, "4-054L")
    activate(game, knight)
    assert not on_field(game, knight)
    assert [f.card for f in game.state.players[0].forwards] == [sage]
    assert any(c.code == "4-054L" for c in game.state.players[0].deck)


# -- 4-055H Kan-E-Senna --------------------------------------------------------
def test_kan_e_senna_bonus_and_backup_activation():
    for helper in (False, True):
        game = new_game()
        if helper:
            put(game, "4-050R", dull=True)
        tired = backup(game, "B", dull=True)
        kan = enter(game, "4-055H")
        assert tired.dull is (not helper)
        base = card("4-055H").power
        assert game.power_of(kan) == base
        put(game, "4-071R")
        assert game.power_of(kan) == base + 2000


# -- 4-056R Archer -------------------------------------------------------------
def test_archer_volleys():
    game = new_game()
    mine = fwd(game, "Mine")
    theirs = fwd(game, "T", player=1)
    archer = enter(game, "4-056R")
    assert (theirs.damage, mine.damage) == (1000, 0)
    archer.entered_turn = 0
    cp(game, "Wind")
    activate(game, archer)
    assert theirs.damage == 3000 and not on_field(game, archer)


# -- 4-058C Cactuar ----------------------------------------------------------
def test_cactuar_needles():
    game = new_game()
    cactuar = put(game, "4-058C")
    assert not usable(game, cactuar)
    target = fwd(game, "T", player=1)
    activate(game, cactuar)
    assert target.damage == 1000 and cactuar.dull
    cactuar.dull = False
    cp(game, "Wind", 3)
    assert not usable(game, cactuar, 2)  # blocked clause is not offered


# -- 4-059C Thief ------------------------------------------------------------------
def test_thief_mills_on_leaving_by_any_route():
    game = new_game()
    thief = put(game, "4-059C")
    break_now(game, thief)
    assert len(game.state.players[1].break_zone) == 1
    assert not game.state.players[0].break_zone[1:]
    game = new_game()
    put(game, "4-059C")
    fwd(game, "T", player=1)
    choose(game, "Thief", "T")
    cast(game, "4-143R")  # returned to hand: it still left the field
    assert len(game.state.players[1].break_zone) == 1


# -- 4-060R Shara -----------------------------------------------------------------
def test_shara_damage_with_and_without_ritz():
    for ritz, expected in ((False, 3000), (True, 6000)):
        game = new_game()
        if ritz:
            put(game, "4-072H")
        target = fwd(game, "T", player=1)
        enter(game, "4-060R")
        assert target.damage == expected
        assert ex_burst(game, "4-060R")
        assert target.damage == expected * 2 or not on_field(game, target)


# -- 4-061C White Mage ------------------------------------------------------------
def test_white_mage_activates_and_pumps():
    game = new_game()
    mage = put(game, "4-061C")
    cp(game, "Wind")
    target = fwd(game, "T", power=5000)
    target.dull = True
    activate(game, mage)
    assert not target.dull and game.power_of(target) == 6000
    assert not on_field(game, mage)


# -- 4-062C Chocobo ----------------------------------------------------------------
def test_chocobo_party_pump():
    game = new_game(attack_turn=True)
    bird = put(game, "4-062C")
    ally = fwd(game, "Ally", element="Wind", power=5000)
    bystander = fwd(game, "Out", element="Wind", power=5000)
    attack(game, 0, 1)
    assert game.power_of(bird) == card("4-062C").power + 3000
    assert game.power_of(ally) == 8000
    assert game.power_of(bystander) == 5000


def test_chocobo_solo_attack_gets_nothing():
    game = new_game(attack_turn=True)
    bird = put(game, "4-062C")
    attack(game, 0)
    assert game.power_of(bird) == card("4-062C").power


# -- 4-063C Chocobo ----------------------------------------------------------------
def test_chocobo_grants_haste_to_another_forward():
    game = new_game(attack_turn=True)
    late = put(game, vanilla("Late"), entered_turn=2)
    bird = enter(game, "4-063C")
    assert has(game, late, "Haste")
    assert not has(game, bird, "Haste")


# -- 4-064L Fat Chocobo ------------------------------------------------------------
def test_fat_chocobo_searches_and_plays_a_cheap_chocobo():
    game = new_game()
    dear = vanilla("Dear", cost=4, job="Chocobo")
    cheap = vanilla("Cheap", cost=3, job="Chocobo")
    deck(game, dear, cheap)
    enter(game, "4-064L")
    assert [f.card for f in game.state.players[0].forwards] == [cheap]
    assert dear in game.state.players[0].deck


def test_fat_chocobo_cannot_find_a_controlled_name_or_a_sixth_backup():
    game = new_game()
    boko = replace(vanilla("Boko", cost=3, job="Chocobo"), multicard=False)
    put(game, boko)
    deck(game, boko)
    enter(game, "4-064L")
    assert boko in game.state.players[0].deck
    assert len(game.state.players[0].forwards) == 1
    game = new_game()
    for index in range(4):
        backup(game, f"B{index}")
    nest = vanilla("Nest", card_type="Backup", cost=2, job="Chocobo")
    rider = vanilla("Rider", cost=2, job="Chocobo")
    deck(game, nest, rider)
    enter(game, "4-064L")  # Fat Chocobo is the fifth Backup
    assert nest in game.state.players[0].deck
    assert [f.card for f in game.state.players[0].forwards] == [rider]


def test_fat_chocobo_generic_chocobo_is_always_a_legal_find():
    game = new_game()
    generic = vanilla("Chocobo", cost=3, job="Standard Unit")
    put(game, generic)
    deck(game, generic)
    enter(game, "4-064L")
    assert len(game.state.players[0].forwards) == 2


def test_fat_chocobo_dull_pumps_a_chocobo():
    game = new_game()
    fat = put(game, "4-064L")
    plain = fwd(game, "Plain")
    assert usable(game, fat)  # it is itself a [Job (Chocobo)]
    bird = put(game, "4-062C")
    choose(game, "Chocobo")
    activate(game, fat)
    assert game.power_of(bird) == card("4-062C").power + 2000
    assert game.power_of(plain) == 9000


# -- 4-065C Doned --------------------------------------------------------------------
def test_doned_dulls_or_activates_a_monster():
    game = new_game()
    doned = put(game, "4-065C")
    assert not usable(game, doned)
    target = monster(game, "M", player=1)
    mode(game, 0)
    activate(game, doned)
    assert target.dull
    doned.dull = False
    mode(game, 1)
    activate(game, doned)
    assert not target.dull


# -- 4-066R Nono ---------------------------------------------------------------------
def test_nono_activates_a_backup_for_each_attacking_forward():
    # CR 10.1.2.4 / 11.8.6: each party member is an attacking Forward.
    game = new_game(attack_turn=True)
    put(game, "4-066R")
    others = [backup(game, f"B{i}", dull=True) for i in range(2)]
    for index in range(3):
        fwd(game, f"A{index}", element="Wind", power=3000)
    choose_order = iter(["B0", "B1", "B1"])

    def selector(game, _controller, _source, refs):
        wanted = next(choose_order, None)
        return next(
            (r for r in refs if game.resolve_permanent(r).card.name == wanted), refs[0]
        )

    game.ability_resolver.target_selector = selector
    attack(game, 0, 1, 2)
    assert [b.dull for b in others] == [False, False]
    assert sum("4-066R" in line and "chooses" in line for line in game.state.log) == 3


def test_nono_ignores_opposing_attacks():
    game = new_game(attack_turn=True)
    put(game, "4-066R", player=1)
    tired = backup(game, "B", player=1, dull=True)
    fwd(game, "A")
    attack(game, 0)
    assert tired.dull


# -- 4-067C Geomancer ----------------------------------------------------------------
def test_geomancer_activates_another_wind_character():
    game = new_game()
    wind = backup(game, "W", element="Wind", dull=True)
    fire = backup(game, "F", dull=True)
    enter(game, "4-067C")
    assert not wind.dull and fire.dull


# -- 4-068H Hope --------------------------------------------------------------------
def test_hope_searches_alexander_and_activates_a_forward():
    game = new_game()
    deck(game, "4-052C")
    hope = enter(game, "4-068H")
    assert codes(game.state.players[0].hand) == ["4-052C"]
    hope.entered_turn = 0
    tired = fwd(game, "T")
    tired.dull = True
    choose(game, "T")
    activate(game, hope)
    assert not tired.dull and hope.dull


# -- 4-069H Moogle -------------------------------------------------------------------
def test_moogle_draws_on_enter_and_when_put_into_break_zone():
    game = new_game()
    moogle = enter(game, "4-069H")
    assert len(game.state.players[0].hand) == 1
    break_now(game, moogle)
    assert len(game.state.players[0].hand) == 2
    game = new_game()
    put(game, "4-069H")
    fwd(game, "T", player=1)
    choose(game, "Moogle", "T")
    cast(game, "4-143R")
    assert codes(game.state.players[0].hand) == ["4-069H"]  # returned, no draw


# -- 4-071R Raya-O-Senna ------------------------------------------------------------
def test_raya_o_senna_protects_named_allies_from_abilities_only():
    game = new_game()
    put(game, "4-071R", player=1)
    kan = put(game, "4-055H", player=1)
    other = fwd(game, "Other", player=1)
    choose(game, "Kan-E-Senna", "Other")
    enter(game, "4-010C")  # ability damage cannot choose Kan-E-Senna
    assert kan.damage == 0 and other.damage == 5000
    choose(game, "Kan-E-Senna")
    cast(game, "4-003C")  # a Summon can
    assert kan.damage == 4000


# -- 4-072H Ritz ----------------------------------------------------------------------
def test_ritz_bonus_with_shara():
    game = new_game()
    ritz = put(game, "4-072H")
    base = card("4-072H").power
    put(game, "4-060R", player=1)
    assert game.power_of(ritz) == base
    put(game, "4-060R")
    assert game.power_of(ritz) == base + 2000
