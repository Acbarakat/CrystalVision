"""Opus IV Fire cards (4-001H .. 4-025R) on the real engine (issue #37)."""

from __future__ import annotations

from .opus4_support import (
    Attack,
    activate,
    attack,
    backup,
    block,
    break_now,
    break_zone,
    card,
    cast,
    choose,
    codes,
    cp,
    damage,
    deck,
    enter,
    ex_burst,
    fwd,
    has,
    monster,
    new_game,
    no,
    on_field,
    pick_card,
    put,
    searcher,
    settle,
    to_hand,
    usable,
    vanilla,
)


# -- 4-001H Hauyn -----------------------------------------------------------
def test_hauyn_gains_by_other_woff_characters():
    game = new_game()
    hauyn = put(game, "4-001H")
    base = card("4-001H").power
    fwd(game, "W1", categories=("WOFF",))
    backup(game, "W2", categories=("WOFF",))
    fwd(game, "Theirs", player=1, categories=("WOFF",))
    assert game.power_of(hauyn) == base  # two others; opponent's do not count
    third = monster(game, "W3", categories=("WOFF",))
    assert game.power_of(hauyn) == base + 4000
    assert not has(game, hauyn, "Brave")
    fwd(game, "W4", categories=("WOFF",))
    fwd(game, "W5", categories=("WOFF",))
    assert game.power_of(hauyn) == base + 5000
    assert has(game, hauyn, "Brave")
    break_now(game, third)
    assert game.power_of(hauyn) == base + 4000
    assert not has(game, hauyn, "Brave")


# -- 4-003C Ifrit -------------------------------------------------------------
def test_ifrit_deals_4000_or_7000_with_five_fire_characters():
    for fire, expected in ((4, 4000), (5, 7000)):
        game = new_game()
        target = fwd(game, "T", player=1)
        for index in range(fire):
            backup(game, f"F{index}")
        cast(game, "4-003C")
        assert target.damage == expected


def test_ifrit_ex_burst_and_no_target():
    game = new_game()
    assert ex_burst(game, "4-003C")  # nothing to choose: no effect
    target = fwd(game, "T", player=1)
    assert ex_burst(game, "4-003C")
    assert target.damage == 4000


# -- 4-004H Edgar ---------------------------------------------------------------
def test_edgar_searches_sabin_on_enter_and_ex_burst_and_may_decline():
    game = new_game()
    deck(game, "4-021L", "4-021L")
    enter(game, "4-004H")
    assert codes(game.state.players[0].hand) == ["4-021L"]
    ex_burst(game, "4-004H")
    assert codes(game.state.players[0].hand) == ["4-021L", "4-021L"]
    game = new_game()
    deck(game, "4-021L")
    no(game)
    enter(game, "4-004H")
    assert not game.state.players[0].hand


def test_edgar_dull_ability_deals_2000_and_drill_breaks():
    game = new_game()
    edgar = put(game, "4-004H")
    target = fwd(game, "T", player=1)
    choose(game, "T")
    activate(game, edgar, 1)
    assert target.damage == 2000 and edgar.dull
    assert not usable(game, edgar, 1)  # dull
    edgar.dull = False
    cp(game, "Fire", 3)
    assert not usable(game, edgar, 2)  # S needs an Edgar in hand
    to_hand(game, "4-004H")
    choose(game, "T")
    activate(game, edgar, 2)
    assert not on_field(game, target)
    assert codes(game.state.players[0].break_zone) == ["4-004H"]


# -- 4-005R Garland ---------------------------------------------------------
def test_garland_plays_a_cheap_fire_backup_dull():
    game = new_game()
    cheap = vanilla("Cheap", card_type="Backup", element="Fire", cost=3)
    to_hand(game, vanilla("Dear", card_type="Backup", element="Fire", cost=4))
    to_hand(game, vanilla("Wet", card_type="Backup", element="Water", cost=2))
    to_hand(game, vanilla("FireFwd", 5000, 2, "Fire"))
    to_hand(game, cheap)
    enter(game, "4-005R")
    [played] = game.state.players[0].backups
    assert played.card is cheap and played.dull
    assert len(game.state.players[0].hand) == 3


# -- 4-006L Caius -------------------------------------------------------------
def test_caius_searches_bahamut():
    game = new_game()
    deck(game, "4-016R")
    enter(game, "4-006L")
    assert codes(game.state.players[0].hand) == ["4-016R"]


def test_caius_attack_discards_bahamut_for_7000_and_may_decline():
    for discard in (True, False):
        game = new_game(attack_turn=True)
        put(game, "4-006L")
        target = fwd(game, "T", player=1, power=9000)
        to_hand(game, "4-016R")
        game.search_choice_selector = pick_card("4-016R") if discard else pick_card()
        choose(game, "T")
        attack(game, 0)
        assert target.damage == (7000 if discard else 0)
        assert codes(game.state.players[0].hand) == ([] if discard else ["4-016R"])


def test_caius_attack_without_bahamut_does_nothing():
    game = new_game(attack_turn=True)
    put(game, "4-006L")
    target = fwd(game, "T", player=1)
    to_hand(game, "4-003C")
    attack(game, 0)
    assert target.damage == 0 and len(game.state.players[0].hand) == 1


# -- 4-007H Cyan ----------------------------------------------------------------
def test_cyan_grants_brave_to_other_vi_forwards_only():
    game = new_game()
    cyan = put(game, "4-007H")
    ally = fwd(game, "A", categories=("VI",))
    other = fwd(game, "B", categories=("VII",))
    theirs = fwd(game, "C", player=1, categories=("VI",))
    assert has(game, cyan, "Brave")  # printed
    assert has(game, ally, "Brave")
    assert not has(game, other, "Brave")
    assert not has(game, theirs, "Brave")
    break_now(game, cyan)
    assert not has(game, ally, "Brave")


# -- 4-008C Scholar -------------------------------------------------------------
def test_scholar_damages_up_to_two_opposing_forwards():
    game = new_game()
    scholar = put(game, "4-008C")
    cp(game, "Fire")
    mine = fwd(game, "Mine")
    a, b, c = (fwd(game, tag, player=1) for tag in "ABC")
    choose(game, "A", "C")
    activate(game, scholar)
    assert (a.damage, b.damage, c.damage, mine.damage) == (3000, 0, 3000, 0)
    assert not on_field(game, scholar)


# -- 4-009C Ranger ----------------------------------------------------------------
def test_ranger_haste_and_attack_damage():
    game = new_game(attack_turn=True)
    ranger = put(game, "4-009C", entered_turn=2)
    assert has(game, ranger, "Haste")
    mine = fwd(game, "Mine")
    theirs = [fwd(game, tag, player=1) for tag in "AB"]
    attack(game, 0)
    assert [t.damage for t in theirs] == [2000, 2000]
    assert mine.damage == 0


# -- 4-010C Black Mage ------------------------------------------------------------
def test_black_mage_damages_up_to_two_forwards():
    game = new_game()
    a = fwd(game, "A", player=1)
    b = fwd(game, "B")
    c = fwd(game, "C", player=1)
    choose(game, "A", "B")
    enter(game, "4-010C")
    assert (a.damage, b.damage, c.damage) == (5000, 5000, 0)


# -- 4-012C Goblin ----------------------------------------------------------------
def test_goblin_grants_haste_and_draws():
    game = new_game(attack_turn=True)
    goblin = put(game, "4-012C")
    assert not usable(game, goblin)  # no Forward of mine to choose
    fwd(game, "Theirs", player=1)
    assert not usable(game, goblin)
    late = put(game, vanilla("Late"), entered_turn=2)
    activate(game, goblin)
    assert has(game, late, "Haste")
    assert len(game.state.players[0].hand) == 1
    assert not on_field(game, goblin)


# -- 4-013C Zack ------------------------------------------------------------------
def test_zack_returns_cloud_or_soldier_from_break_zone():
    for wanted in ("4-145H", "4-120R"):  # Card Name (Cloud) / Job (SOLDIER)
        game = new_game()
        break_zone(game, vanilla("Other"), wanted)
        enter(game, "4-013C")
        assert codes(game.state.players[0].hand) == [wanted]
    game = new_game()
    break_zone(game, vanilla("Other"))
    ex_burst(game, "4-013C")
    assert not game.state.players[0].hand


# -- 4-014C Samurai --------------------------------------------------------------
def test_samurai_gains_at_five_damage():
    game = new_game()
    samurai = put(game, "4-014C")
    base = card("4-014C").power
    damage(game, 0, 4)
    damage(game, 1, 6)
    assert game.power_of(samurai) == base and not has(game, samurai, "Brave")
    damage(game, 0, 1)
    assert game.power_of(samurai) == base + 1000 and has(game, samurai, "Brave")


# -- 4-016R Bahamut -----------------------------------------------------------
def test_bahamut_damage_removes_instead_of_break_zone():
    game = new_game()
    target = fwd(game, "T", player=1, power=8000)
    cast(game, "4-016R")
    assert not on_field(game, target)
    assert codes(game.state.players[1].removed_from_game) == ["T-T"]
    assert not game.state.players[1].break_zone


def test_bahamut_survivor_is_still_removed_if_broken_later_this_turn():
    game = new_game()
    target = fwd(game, "T", player=1, power=9000)
    cast(game, "4-016R")
    assert target.damage == 8000
    break_now(game, target)
    assert codes(game.state.players[1].removed_from_game) == ["T-T"]


# -- 4-017R Marauder -----------------------------------------------------------
def test_marauder_gains_8000_when_attacking_until_end_of_turn():
    game = new_game(attack_turn=True)
    marauder = put(game, "4-017R")
    base = card("4-017R").power
    attack(game, 0)
    assert game.power_of(marauder) == base + 8000
    block(game)
    game._finish_end_turn()
    assert game.power_of(marauder) == base


# -- 4-018R Bomb ----------------------------------------------------------------
def test_bomb_becomes_forward_once_and_explodes():
    game = new_game()
    bomb = put(game, "4-018R")
    cp(game, "Fire", 2)
    assert not usable(game, bomb, 2)  # not granted before it transforms
    activate(game, bomb, 1)
    assert bomb.is_forward and game.power_of(bomb) == 5000
    assert not usable(game, bomb, 1)  # once per turn
    mine = fwd(game, "Mine")
    theirs = fwd(game, "Theirs", player=1)
    activate(game, bomb, 2)
    assert (mine.damage, theirs.damage) == (4000, 4000)
    assert not on_field(game, bomb)


def test_bomb_transformation_ends_with_the_turn():
    game = new_game()
    bomb = put(game, "4-018R")
    cp(game, "Fire")
    activate(game, bomb, 1)
    game._finish_end_turn()
    assert not bomb.is_forward
    assert not bomb.temporary_forward


# -- 4-019C Bomb ----------------------------------------------------------------
def test_bomb_4_019_sacrifices_for_5000():
    game = new_game()
    bomb = put(game, "4-019C")
    assert not usable(game, bomb)  # no Forward to choose
    target = fwd(game, "T", player=1)
    activate(game, bomb)
    assert target.damage == 5000 and not on_field(game, bomb)


# -- 4-021L Sabin -----------------------------------------------------------------
def test_sabin_protects_on_enter_and_attack():
    game = new_game(attack_turn=True)
    ally = fwd(game, "Ally")
    choose(game, "Ally")
    sabin = enter(game, "4-021L")
    game.break_permanent(game.state.players[0], ally)
    assert on_field(game, ally)
    sabin.entered_turn = 0
    choose(game, "Sabin")
    attack(game, 1)
    game.break_permanent(game.state.players[0], sabin)
    assert on_field(game, sabin)


def test_sabin_pump_and_rising_phoenix_only_while_attacking():
    game = new_game(attack_turn=True)
    sabin = put(game, "4-021L")
    cp(game, "Fire", 6)
    to_hand(game, "4-021L")
    theirs = fwd(game, "T", player=1, power=8000)
    assert not usable(game, sabin, 1) and not usable(game, sabin, 2)
    game.apply(Attack(0))
    settle(game)
    activate(game, sabin, 1)
    assert game.power_of(sabin) == card("4-021L").power + 2000
    activate(game, sabin, 2)
    assert not on_field(game, theirs)
    assert on_field(game, sabin)  # its attack trigger made it unbreakable


# -- 4-022R Montblanc -------------------------------------------------------------
def test_montblanc_searches_marche_and_needs_marche_to_fire():
    game = new_game()
    deck(game, "4-020R")
    montblanc = enter(game, "4-022R")
    assert codes(game.state.players[0].hand) == ["4-020R"]
    montblanc.entered_turn = 0
    cp(game, "Fire")
    target = fwd(game, "T", player=1)
    assert not usable(game, montblanc)
    put(game, "4-020R")
    choose(game, "T")
    activate(game, montblanc)
    assert target.damage == 2000 and montblanc.dull


# -- 4-023H General Leo -------------------------------------------------------------
def test_general_leo_attack_and_shock():
    game = new_game(attack_turn=True)
    leo = put(game, "4-023H")
    mine = fwd(game, "Mine")
    a = fwd(game, "A", player=1)
    b = fwd(game, "B", player=1)
    choose(game, "A")
    attack(game, 0)
    assert (a.damage, b.damage) == (2000, 0)
    block(game)
    game = new_game()
    leo = put(game, "4-023H")
    mine = fwd(game, "Mine")
    a = fwd(game, "A", player=1)
    b = fwd(game, "B", player=1)
    cp(game, "Fire", 3)
    to_hand(game, "4-023H")
    activate(game, leo)
    assert (a.damage, b.damage, mine.damage) == (5000, 5000, 0)


# -- 4-024R Llednar ------------------------------------------------------------
def test_llednar_cannot_be_broken_unless_opponent_pays():
    for pays in (False, True):
        game = new_game(attack_turn=True)
        llednar = put(game, "4-024R")
        fwd(game, "Blocker", player=1, power=9000)
        cp(game, "Ice", 2, player=1)
        game.optional_selector = lambda _g, player, _s, pays=pays: pays
        attack(game, 0)
        block(game, 0)
        assert on_field(game, llednar) is (not pays)
        assert all(b.dull for b in game.state.players[1].backups) is pays


def test_llednar_triggers_when_blocking_and_when_chosen_by_opponent():
    game = new_game()
    llednar = put(game, "4-024R", player=1)
    cast(game, "4-003C")  # player 0's Ifrit chooses it
    assert llednar.damage == 4000
    game.break_permanent(game.state.players[1], llednar)
    assert on_field(game, llednar)  # could not pay: no Backups
    game = new_game(attack_turn=True)
    fwd(game, "A", power=20000)
    llednar = put(game, "4-024R", player=1)
    attack(game, 0)
    block(game, 0)
    assert on_field(game, llednar)


def test_llednar_not_triggered_by_own_summon():
    game = new_game()
    llednar = put(game, "4-024R")
    cast(game, "4-003C")
    game.break_permanent(game.state.players[0], llednar)
    assert not on_field(game, llednar)


# -- 4-025H Umaro --------------------------------------------------------------------
def test_umaro_searches_a_monster_and_bodyslams():
    game = new_game()
    deck(game, "4-019C", "4-124C")
    searcher(game, "Green Dragon")
    umaro = enter(game, "4-025H")
    assert codes(game.state.players[0].hand) == ["4-124C"]
    umaro.entered_turn = 0
    target = fwd(game, "T", player=1)
    assert not usable(game, umaro)  # no Umaro to discard
    to_hand(game, "4-025H")
    choose(game, "T")
    activate(game, umaro)
    assert target.damage == 7000 and umaro.dull


def test_umaro_must_attack():
    game = new_game(attack_turn=True)
    put(game, "4-025H")
    legal = game.legal_actions()
    assert any(type(a).__name__ == "Attack" for a in legal)
    assert not any(type(a).__name__ == "Pass" for a in legal)
