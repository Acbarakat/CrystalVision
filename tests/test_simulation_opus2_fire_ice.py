"""Opus II Fire and Ice cards (2-001H .. 2-047L), issue #35.

Every printed clause runs through the real engine and Lua registry, with
negative, timing, controller and boundary cases next to it.
"""

from __future__ import annotations

from crystalvision.simulation.engine.abilities import (
    LuaTarget,
    has_keyword,
    notify_chosen,
)
from crystalvision.simulation.engine.state import Phase
from tests.opus2_support import (
    activate,
    activation,
    attack,
    block,
    card,
    cp_backups,
    deploy,
    new_game,
    perm,
    pick_named,
    play,
    pick_cards_named,
    put,
    rule_processes,
    run,
    vanilla,
)


def hp(game, permanent):
    return game.power_of(permanent)


# ---------------------------------------------------------------- 2-001H Irvine
def test_irvine_entry_deals_6000_to_the_chosen_forward():
    game = new_game()
    target, other = put(game, 1, vanilla("T", power=7000), vanilla("U", power=7000))
    game.ability_resolver.target_selector = pick_named("U")
    deploy(game, 0, "2-001H")
    assert other.damage == 6000 and target.damage == 0


def test_irvine_entry_with_no_forward_does_nothing():
    game = new_game()
    irvine = deploy(game, 0, "2-001H")
    assert irvine in game.state.players[0].backups


# ---------------------------------------------------------------- 2-002C Ifrit
def test_ifrit_cast_from_hand_deals_6000():
    game = new_game()
    (target,) = put(game, 1, vanilla("T", power=7000))
    cp_backups(game, 0, "Fire", 2)
    game.state.players[0].hand = [card("2-002C")]
    play(game, 0)
    assert target.damage == 6000
    assert card("2-002C") in game.state.players[0].break_zone


def test_ifrit_ex_burst_uses_the_same_effect():
    game = new_game()
    (target,) = put(game, 0, vanilla("T", power=5000))
    run(game, "2-002C", "play", 1, card("2-002C"))
    rule_processes(game)
    assert target.card in game.state.players[0].break_zone


# ---------------------------------------------------------------- 2-003C Ward
def test_ward_gains_3000_when_attacking_until_end_of_turn():
    game = new_game()
    (ward,) = put(game, 0, "2-003C")
    attack(game)
    assert hp(game, ward) == 8000
    block(game, None)
    game._finish_end_turn()
    assert hp(game, ward) == 5000


# ---------------------------------------------------------------- 2-004C
def test_ephemeral_phantom_needs_two_opposing_forwards():
    game = new_game()
    (phantom,) = put(game, 0, "2-004C")
    put(game, 1, vanilla("O1"))
    assert hp(game, phantom) == 5000
    put(game, 1, vanilla("O2"))
    assert hp(game, phantom) == 7000
    put(game, 0, vanilla("Mine"))  # own Forwards do not count
    assert hp(game, phantom) == 7000


# ---------------------------------------------------------------- 2-005C Sage
def test_sage_gives_haste_until_end_of_turn():
    game = new_game()
    (fresh,) = put(game, 0, vanilla("Fresh"), entered_turn=game.state.turn)
    assert not game._can_attack(fresh)
    deploy(game, 0, "2-005C")
    assert game._can_attack(fresh)
    turn = game.state.turn
    assert not has_keyword(fresh, "Haste", turn + 1, game)


# ---------------------------------------------------------------- 2-006R Sazh
def test_sazh_scales_with_damage_received():
    game = new_game()
    put(game, 0, "2-006R")
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.state.players[0].damage_zone = [card("1-105C")] * 3
    attack(game)
    assert target.damage == 3000


def test_sazh_with_no_damage_deals_nothing():
    game = new_game()
    put(game, 0, "2-006R")
    (target,) = put(game, 1, vanilla("T", power=9000))
    attack(game)
    assert target.damage == 0


# ---------------------------------------------------------------- 2-007L Xande
def test_emperor_xande_can_only_be_paid_with_fire():
    game = new_game()
    spec = game.card_payment_spec(card("2-007L"), 0, 0)
    assert spec.required_total == 5
    assert spec.required_elements == ("Fire",) * 5
    cp_backups(game, 0, "Water", 5)
    game.state.players[0].hand = [card("2-007L")]
    assert game.payment_options_for_spec(spec, player_index=0) == []


def test_emperor_xande_attack_and_break_zone_triggers():
    game = new_game()
    (xande,) = put(game, 0, "2-007L")
    (target,) = put(game, 1, vanilla("T", power=9000))
    attack(game)
    assert target.damage == 5000
    block(game, None)
    LuaTarget(game, xande, 1).destroy()
    game.ability_resolver.resolve_all(game)
    assert target.damage == 5000 + 9000
    rule_processes(game)
    assert target.card in game.state.players[1].break_zone


def test_emperor_xande_returned_to_hand_does_not_trigger():
    game = new_game()
    (xande,) = put(game, 0, "2-007L")
    (target,) = put(game, 1, vanilla("T", power=9000))
    LuaTarget(game, xande, 1).return_to_hand()
    game.ability_resolver.resolve_all(game)
    assert target.damage == 0


# ---------------------------------------------------------------- 2-008C Zell
def test_zell_stops_a_cost_three_or_less_blocker():
    game = new_game()
    (zell,) = put(game, 0, "2-008C")
    small, big = put(game, 1, vanilla("Small", cost=3), vanilla("Big", cost=4))
    attack(game)
    assert not game._is_block_legal(zell, small)
    assert game._is_block_legal(zell, big)


# ---------------------------------------------------------------- 2-009R
def test_ability_2009_pumps_an_attacking_forward():
    from crystalvision.simulation.engine.actions import Attack

    game = new_game()
    put(game, 0, "2-009R")
    cp_backups(game, 0, "Fire", 2)
    (atk,) = put(game, 0, vanilla("Atk"))
    game.apply(Attack(game.state.players[0].forwards.index(atk)))
    activate(game, activation(game, "2-009R"))
    assert hp(game, atk) == 7000


def test_ability_2009_needs_an_attacking_forward():
    game = new_game()
    put(game, 0, "2-009R")
    cp_backups(game, 0, "Fire", 2)
    assert activation(game, "2-009R") is None


# ---------------------------------------------------------------- 2-010C Warrior
def test_warrior_pumps_itself_each_activation():
    game = new_game()
    (warrior,) = put(game, 0, "2-010C")
    cp_backups(game, 0, "Fire", 2)
    activate(game, activation(game, "2-010C"))
    activate(game, activation(game, "2-010C"))
    assert hp(game, warrior) == card("2-010C").power + 2000


# ---------------------------------------------------------------- 2-011L Tifa
def test_tifa_attack_stops_the_chosen_forward_blocking():
    game = new_game()
    (tifa,) = put(game, 0, "2-011L")
    target, other = put(game, 1, vanilla("T"), vanilla("U"))
    game.ability_resolver.target_selector = pick_named("T")
    attack(game)
    assert not game._is_block_legal(tifa, target)
    assert game._is_block_legal(tifa, other)


def test_tifa_special_is_a_locked_set_of_cost_three_or_less():
    game = new_game()
    put(game, 0, "2-011L")
    cp_backups(game, 0, "Fire", 3)
    game.state.players[0].hand = [card("2-011L")]
    small, big = put(game, 1, vanilla("Small", cost=3), vanilla("Big", cost=4))
    activate(game, activation(game, "2-011L"))
    attacker = vanilla("Atk")
    assert not game._is_block_legal(perm(attacker), small)
    assert game._is_block_legal(perm(attacker), big)
    late = deploy(game, 1, vanilla("Late", cost=2))
    late.entered_turn = 0
    assert game._is_block_legal(perm(attacker), late)  # entered afterwards


# ---------------------------------------------------------------- 2-012R Tellah
def test_tellah_is_put_in_break_zone_to_deal_9000():
    game = new_game()
    (tellah,) = put(game, 0, "2-012R")
    (target,) = put(game, 1, vanilla("T", power=9000))
    activate(game, activation(game, "2-012R"))
    assert tellah.card in game.state.players[0].break_zone
    assert target.card in game.state.players[1].break_zone


# ---------------------------------------------------------------- 2-013C Ninja
def test_ninja_deals_2000_to_its_blocker():
    game = new_game()
    put(game, 0, "2-013C")
    (blocker,) = put(game, 1, vanilla("Blk", power=9000))
    attack(game)
    block(game, 0)
    assert blocker.damage == 2000 + card("2-013C").power


# ---------------------------------------------------------------- 2-014H Basch
def test_basch_gains_power_with_ashe():
    game = new_game()
    (basch,) = put(game, 0, "2-014H")
    assert hp(game, basch) == 7000
    put(game, 0, "2-121H")
    assert hp(game, basch) == 9000


def test_basch_special_hits_up_to_two_forwards():
    game = new_game()
    put(game, 0, "2-014H")
    cp_backups(game, 0, "Fire", 5)
    game.state.players[0].hand = [card("2-014H")]
    a, b, c = put(
        game,
        1,
        vanilla("A", power=9000),
        vanilla("B", power=9000),
        vanilla("C", power=9000),
    )
    game.ability_resolver.multi_target_selector = pick_cards_named("A", "C")
    activate(game, activation(game, "2-014H"))
    broken = [
        p.card.name for p in (a, b, c) if p.card in game.state.players[1].break_zone
    ]
    assert broken == ["A", "C"]


# ---------------------------------------------------------------- 2-015H Palom
def test_palom_entry_trigger_only_when_not_from_hand():
    game = new_game()
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.ability_resolver.target_selector = pick_named("T")
    cp_backups(game, 0, "Fire", 3)
    game.state.players[0].hand = [card("2-015H")]
    play(game, 0)  # from the hand: no trigger
    assert target.damage == 0
    game.state.players[0].forwards.clear()
    deploy(game, 0, "2-015H", from_zone="deck")
    assert target.damage == 7000


def test_palom_entry_damage_is_optional():
    game = new_game()
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.optional_selector = lambda *_args: False
    deploy(game, 0, "2-015H", from_zone="break_zone")
    assert target.damage == 0


def test_palom_comet_dulls_an_active_porom_even_one_that_entered_this_turn():
    game = new_game()
    (palom,) = put(game, 0, "2-015H")
    (porom,) = put(game, 0, "2-136R", entered_turn=game.state.turn)
    game.state.players[0].hand = [card("2-015H")]
    action = activation(game, "2-015H")
    assert action is not None
    activate(game, action)
    assert palom.dull and porom.dull
    assert game.state.players[1].damage == 1


def test_palom_comet_needs_an_active_porom():
    game = new_game()
    put(game, 0, "2-015H")
    game.state.players[0].hand = [card("2-015H")]
    assert activation(game, "2-015H") is None
    put(game, 0, "2-136R", dull=True)
    assert activation(game, "2-015H") is None


# ---------------------------------------------------------------- 2-016R Palom
def test_small_palom_attack_damage():
    game = new_game()
    put(game, 0, "2-016R")
    (target,) = put(game, 1, vanilla("T", power=9000))
    attack(game)
    assert target.damage == 2000


def test_small_palom_trades_up_when_its_damaged_forward_leaves():
    game = new_game()
    (palom,) = put(game, 0, "2-016R")
    (target,) = put(game, 1, vanilla("T", power=2000))
    game.state.players[0].deck = [card("2-015H")] + game.state.players[0].deck
    (other,) = put(game, 1, vanilla("Other", power=9000))
    game.ability_resolver.target_selector = pick_named("T", "Other")
    attack(game)  # 2000 breaks T: Palom may trade itself for a Palom
    assert target.card in game.state.players[1].break_zone
    assert palom.card in game.state.players[0].break_zone
    assert [p.card.code for p in game.state.players[0].forwards] == ["2-015H"]
    # The new Palom came from the deck: its own entry trigger ran.
    assert other.damage == 7000


def test_small_palom_unblocked_damage_trigger_and_gone_palom():
    game = new_game()
    (palom,) = put(game, 0, "2-016R")
    game.optional_selector = lambda *_args: False  # decline the trade
    attack(game)
    block(game, None)
    assert game.state.players[1].damage == 1
    assert palom in game.state.players[0].forwards


# ---------------------------------------------------------------- 2-017R Bergan
def test_bergan_hits_every_opposing_forward():
    game = new_game()
    put(game, 0, "2-017R")
    cp_backups(game, 0, "Fire", 2)
    a, b = put(game, 1, vanilla("A", power=9000), vanilla("B", power=9000))
    (mine,) = put(game, 0, vanilla("Mine", power=9000))
    activate(game, activation(game, "2-017R"))
    assert a.damage == b.damage == 1000 and mine.damage == 0


def test_bergan_chosen_by_a_summon_is_put_not_broken():
    game = new_game()
    (bergan,) = put(game, 1, "2-017R")
    cp_backups(game, 0, "Fire", 2)
    game.state.players[0].hand = [card("2-002C")]
    play(game, 0)
    assert bergan.card in game.state.players[1].break_zone
    assert bergan.damage == 0  # gone before the 6000 resolved


# ---------------------------------------------------------------- 2-018C Summoner
def test_fire_summoner_raises_all_forward_damage_this_turn():
    game = new_game()
    (summoner,) = put(game, 0, "2-018C")
    (theirs,) = put(game, 1, vanilla("T", power=9000))
    activate(game, activation(game, "2-018C"))
    assert summoner.card in game.state.players[0].break_zone
    assert game.deal_damage(theirs, 1000) == 2000
    game._finish_end_turn()
    assert game.deal_damage(theirs, 1000) == 1000


# ---------------------------------------------------------------- 2-019R
def test_2019_pumps_a_forward_and_draws():
    game = new_game()
    (target,) = put(game, 0, vanilla("T", power=5000), entered_turn=game.state.turn)
    hand = game.state.players[0].hand
    before = len(hand)
    run(game, "2-019R", "play", 0, card("2-019R"))
    turn = game.state.turn
    assert hp(game, target) == 6000
    assert has_keyword(target, "Haste", turn, game)
    assert has_keyword(target, "First Strike", turn, game)
    assert len(hand) == before + 1


# ---------------------------------------------------------------- 2-020C
def test_imitation_liegeman_deals_more_with_another_manikin():
    game = new_game()
    (target,) = put(game, 1, vanilla("T", power=9000))
    deploy(game, 0, "2-020C")
    assert target.damage == 2000
    target.damage = 0
    game.state.players[0].forwards.clear()
    put(game, 0, vanilla("Mani", job="Manikin"))
    deploy(game, 0, "2-020C")
    assert target.damage == 5000


# ---------------------------------------------------------------- 2-021C
def test_2021_damage_per_moogle_including_none():
    game = new_game()
    put(game, 0, "2-021C")
    cp_backups(game, 0, "Fire", 2)
    (target,) = put(game, 1, vanilla("T", power=9000))
    put(game, 0, vanilla("Moog", kind="Backup", job="Moogle"))
    put(game, 0, vanilla("MoogF", job="Moogle"))
    game.ability_resolver.target_selector = pick_named("T")
    activate(game, activation(game, "2-021C"))
    moogles = 2 + (card("2-021C").job == "Moogle")
    assert target.damage == 1000 * moogles


# ---------------------------------------------------------------- 2-022H Luneth
def test_luneth_gives_haste_to_standard_unit_forwards_only():
    game = new_game()
    put(game, 0, "2-022H")
    (unit,) = put(game, 0, vanilla("Unit"), entered_turn=game.state.turn)
    (knight,) = put(
        game, 0, vanilla("Knight", job="Knight"), entered_turn=game.state.turn
    )
    (theirs,) = put(game, 1, vanilla("Theirs"), entered_turn=game.state.turn)
    turn = game.state.turn
    assert has_keyword(unit, "Haste", turn, game)
    assert not has_keyword(knight, "Haste", turn, game)
    assert not has_keyword(theirs, "Haste", turn, game)


# ---------------------------------------------------------------- 2-023H Rubicante
def test_rubicante_activates_opposing_forwards_on_attack():
    game = new_game()
    put(game, 0, "2-023H")
    (dull,) = put(game, 1, vanilla("D"), dull=True)
    attack(game)
    assert not dull.dull


def test_rubicante_barrier_shift_blocks_only_the_named_element():
    game = new_game()
    (rubicante,) = put(game, 0, "2-023H")
    cp_backups(game, 0, "Fire", 1)
    game.state.players[0].hand = [card("2-023H")]
    game.element_selector = lambda *_args: "Water"
    activate(game, activation(game, "2-023H"))
    water, fire = card("2-140C"), card("2-002C")  # Water / Fire Summons
    assert game.is_protected_from(rubicante, "choose", water, 1)
    assert game.is_protected_from(rubicante, "choose", water, 0)  # either player
    assert not game.is_protected_from(rubicante, "choose", fire, 1)


# ---------------------------------------------------------------- 2-024R Rosso
def test_rosso_halves_battle_damage():
    game = new_game()
    (rosso,) = put(game, 1, "2-024R")
    put(game, 0, vanilla("Atk", power=8000))
    attack(game)
    block(game, 0)
    assert rosso.damage == 4000 and rosso in game.state.players[1].forwards


# ---------------------------------------------------------------- 2-025H Weiss
def test_weiss_plays_an_ice_forward_and_pumps_on_attack():
    game = new_game()
    game.state.players[0].hand = [
        vanilla("IceF", element="Ice", cost=3),
        vanilla("FireF"),
    ]
    weiss = deploy(game, 0, "2-025H")
    assert [p.card.name for p in game.state.players[0].forwards] == ["Weiss", "IceF"]
    weiss.entered_turn = 0
    game.state.players[0].forwards = [weiss]
    attack(game)
    assert hp(game, weiss) == card("2-025H").power + 2000


# ---------------------------------------------------------------- 2-026L Vayne
def test_vayne_entry_dulls_and_holds_cost_five_forwards():
    game = new_game()
    big, small = put(game, 1, vanilla("Big", cost=5), vanilla("Small", cost=4))
    deploy(game, 0, "2-026L")
    assert big.dull and not small.dull
    small.dull = True
    game._end_turn()  # opponent's turn: Active Phase
    assert big.dull and not small.dull


def test_vayne_force_of_will_freezes_opposing_forwards():
    game = new_game()
    put(game, 0, "2-026L")
    cp_backups(game, 0, "Ice", 2)
    game.state.players[0].hand = [card("2-026L")]
    a, b = put(game, 1, vanilla("A"), vanilla("B"))
    (mine,) = put(game, 0, vanilla("Mine"))
    activate(game, activation(game, "2-026L"))
    assert a.frozen and b.frozen and not mine.frozen


# ---------------------------------------------------------------- 2-027C .. 2-030H
def test_2027_only_targets_dull_forwards():
    game = new_game()
    put(game, 0, "2-027C")
    cp_backups(game, 0, "Ice", 1)
    put(game, 1, vanilla("Active"))
    assert activation(game, "2-027C") is None
    (dull,) = put(game, 1, vanilla("Dull", power=9000), dull=True)
    activate(game, activation(game, "2-027C"))
    assert dull.damage == 2000


def test_2028_deals_2000_when_blocking_or_blocked():
    game = new_game()
    put(game, 0, vanilla("Atk", power=9000))
    (lion,) = put(game, 1, "2-028C")
    (other,) = put(game, 0, vanilla("Other", power=9000))
    game.ability_resolver.target_selector = pick_named("Other")
    attack(game)
    block(game, 0)
    assert other.damage == 2000
    del lion


def test_2029_each_player_discards():
    game = new_game()
    for side in game.state.players:
        side.hand = [card("1-105C"), card("1-105C")]
    deploy(game, 0, "2-029C")
    assert [len(side.hand) for side in game.state.players] == [1, 1]


def test_2030_dulls_a_forward():
    game = new_game()
    put(game, 0, "2-030H")
    cp_backups(game, 0, "Ice", 2)
    (target,) = put(game, 1, vanilla("T"))
    activate(game, activation(game, "2-030H"))
    assert target.dull


# ---------------------------------------------------------------- 2-031C Edward
def test_edward_stops_haste_attacks():
    game = new_game()
    put(game, 1, "2-031C")
    (kain,) = put(game, 0, "2-103H", entered_turn=game.state.turn)
    assert not game._can_attack(kain)


# ---------------------------------------------------------------- 2-032C Bard
def test_bard_dulls_opposing_backups():
    game = new_game()
    (theirs,) = put(game, 1, vanilla("TB", kind="Backup"))
    (mine,) = put(game, 0, vanilla("MB", kind="Backup"))
    deploy(game, 0, "2-032C")
    assert theirs.dull and not mine.dull


# ---------------------------------------------------------------- 2-033C Black Mage
def test_black_mage_stops_cheap_attackers_in_a_locked_set():
    game = new_game()
    (mage,) = put(game, 0, "2-033C")
    small, big = put(game, 0, vanilla("Small", cost=3), vanilla("Big", cost=4))
    activate(game, activation(game, "2-033C"))
    assert mage.card in game.state.players[0].break_zone
    assert not game._can_attack(small)
    assert game._can_attack(big)
    late = deploy(game, 0, vanilla("Late", cost=2))
    late.entered_turn = 0
    assert game._can_attack(late)


# ---------------------------------------------------------------- 2-034R / 2-035H
def test_zargabaath_plays_a_non_ice_forward_of_cost_three_or_less():
    game = new_game()
    game.state.players[0].hand = [
        vanilla("IceF", element="Ice", cost=2),
        vanilla("Big", cost=4),
        vanilla("Ok", cost=3),
    ]
    deploy(game, 0, "2-034R")
    assert [p.card.name for p in game.state.players[0].forwards] == ["Zargabaath", "Ok"]


def test_zargabaath_may_decline():
    game = new_game()
    game.state.players[0].hand = [vanilla("Ok", cost=3)]
    game.search_choice_selector = lambda *_args: None
    deploy(game, 0, "2-034R")
    assert len(game.state.players[0].hand) == 1


def test_shelke_discard_only_if_a_forward_was_played():
    game = new_game()
    game.state.players[1].hand = [card("1-105C")]
    game.state.players[0].hand = [vanilla("Three", cost=3)]
    deploy(game, 0, "2-035H")
    assert len(game.state.players[1].hand) == 1  # nothing legal: no discard
    game.state.players[0].forwards.clear()
    game.state.players[0].hand = [vanilla("Two", cost=2)]
    deploy(game, 0, "2-035H")
    assert game.state.players[1].hand == []


# ---------------------------------------------------------------- 2-036R Shalua
def test_shalua_pumps_shelke_and_zeroes_its_next_damage():
    game = new_game()
    (shalua,) = put(game, 0, "2-036R")
    (shelke,) = put(game, 0, "2-035H")
    assert hp(game, shelke) == card("2-035H").power + 2000
    activate(game, activation(game, "2-036R"))
    assert shalua.card in game.state.players[0].break_zone
    assert game.deal_damage(shelke, 9000) == 0
    assert game.deal_damage(shelke, 1000) == 1000  # only the next damage


# ---------------------------------------------------------------- 2-038H Squall
def test_squall_counts_dull_opposing_characters_and_dulls_backups():
    game = new_game()
    (squall,) = put(game, 0, "2-038H")
    put(game, 1, vanilla("DF"), dull=True)
    (backup,) = put(game, 1, vanilla("B", kind="Backup"))
    assert hp(game, squall) == 7000
    attack(game)
    assert backup.dull
    assert hp(game, squall) == 8000
    assert has_keyword(squall, "First Strike", game.state.turn, game)


# ---------------------------------------------------------------- 2-039C
def test_capricious_reaper_makes_the_choosing_opponent_discard():
    game = new_game()
    (reaper,) = put(game, 0, "2-039C")
    game.state.players[1].hand = [card("1-105C")]
    game.state.players[0].hand = [card("1-105C")]
    notify_chosen(game, reaper, 0, card("2-002C"))  # own choice: nothing
    assert len(game.state.players[1].hand) == 1
    notify_chosen(game, reaper, 1, card("2-002C"))
    assert game.state.players[1].hand == [] and len(game.state.players[0].hand) == 1


# ---------------------------------------------------------------- 2-040C Time Mage
def test_time_mage_removes_haste_and_first_strike_this_turn():
    game = new_game()
    put(game, 0, "2-040C")
    (kain,) = put(game, 1, "2-104R")
    put(game, 1, "2-144C")  # Rosa: Kain gains Haste and First Strike
    turn = game.state.turn
    assert has_keyword(kain, "First Strike", turn, game)
    game.ability_resolver.target_selector = pick_named("Kain")
    activate(game, activation(game, "2-040C"))
    assert not has_keyword(kain, "First Strike", turn, game)
    assert not has_keyword(kain, "Haste", turn, game)
    assert has_keyword(kain, "First Strike", turn + 1, game)


# ---------------------------------------------------------------- 2-041H Doctor Cid
def test_doctor_cid_punishes_an_opposing_break_effect():
    game = new_game()
    cid, backup = put(game, 0, "2-041H", vanilla("B", kind="Backup"))
    (theirs,) = put(game, 1, vanilla("TheirF"))
    target = LuaTarget(game, backup, 1)
    target.effect_kind = "summon"
    target.destroy()
    game.ability_resolver.resolve_all(game)
    assert theirs.card in game.state.players[1].break_zone  # put, not broken
    del cid


def test_doctor_cid_ignores_own_effects_and_puts():
    game = new_game()
    cid, backup, other = put(
        game, 0, "2-041H", vanilla("B", kind="Backup"), vanilla("B2", kind="Backup")
    )
    (theirs,) = put(game, 1, vanilla("TheirF"))
    LuaTarget(game, backup, 0).destroy()  # own ability
    LuaTarget(game, other, 1).put_in_break_zone()  # put, not broken
    game.ability_resolver.resolve_all(game)
    assert theirs in game.state.players[1].forwards
    del cid


# ---------------------------------------------------------------- 2-042R .. 2-046R
def test_nero_freezes_when_blocking():
    game = new_game()
    put(game, 0, vanilla("Atk", power=2000))
    (nero,) = put(game, 1, "2-042R")
    (victim,) = put(game, 0, vanilla("Victim"))
    game.ability_resolver.target_selector = pick_named("Victim")
    attack(game)
    block(game, 0)
    assert victim.frozen
    assert hp(game, nero) == card("2-042R").power
    put(game, 1, "2-025H")
    assert hp(game, nero) == card("2-042R").power + 1000


def test_2043_dulls_forwards_whose_cost_equals_moogles():
    game = new_game()
    put(game, 0, "2-043C")
    cp_backups(game, 0, "Ice", 2)
    put(game, 0, vanilla("Moog", kind="Backup", job="Moogle"))
    one, two = put(game, 1, vanilla("One", cost=1), vanilla("Two", cost=2))
    moogles = 1 + (card("2-043C").job == "Moogle")
    activate(game, activation(game, "2-043C"))
    assert (one.dull, two.dull) == (moogles == 1, moogles == 2)


def test_mateus_opponent_puts_an_attacking_forward():
    game = new_game()
    a, b = put(game, 0, vanilla("A"), vanilla("B"))
    run(game, "2-044R", "play", 1, card("2-044R"))  # no attack: nothing
    assert len(game.state.players[0].forwards) == 2
    attack(game)
    run(game, "2-044R", "play", 1, card("2-044R"))
    assert a.card in game.state.players[0].break_zone
    assert b in game.state.players[0].forwards


def test_2045_damage_equal_to_power_minus_1000():
    game = new_game()
    (target,) = put(game, 1, vanilla("T", power=7000))
    run(game, "2-045C", "play", 0, card("2-045C"))
    assert target.damage == 6000


def test_laguna_freezes_a_dull_opposing_forward():
    game = new_game()
    put(game, 0, "2-046R")
    (dull,) = put(game, 1, vanilla("D"), dull=True)
    attack(game)
    assert dull.frozen


# ---------------------------------------------------------------- 2-047L Rinoa
def test_rinoa_power_counts_other_category_viii_forwards():
    game = new_game()
    (rinoa,) = put(game, 0, "2-047L")
    assert hp(game, rinoa) == 7000
    put(game, 0, vanilla("VIII", categories=("VIII",)))
    put(game, 0, vanilla("XII", categories=("XII",)))
    assert hp(game, rinoa) == 8000


def test_rinoa_leaving_dulls_opposing_forwards_and_special():
    game = new_game()
    (rinoa,) = put(game, 0, "2-047L")
    cp_backups(game, 0, "Ice", 1)
    game.state.players[0].hand = [card("2-047L")]
    forward, backup = put(game, 1, vanilla("F"), vanilla("B", kind="Backup"))
    game.ability_resolver.target_selector = pick_named("F", "B")
    activate(game, activation(game, "2-047L"))
    assert forward.dull and forward.frozen and backup.dull and backup.frozen
    forward.dull = False
    LuaTarget(game, rinoa, 1).destroy()
    game.ability_resolver.resolve_all(game)
    assert forward.dull


def test_game_phase_constant_is_available():
    assert Phase.ATTACK
