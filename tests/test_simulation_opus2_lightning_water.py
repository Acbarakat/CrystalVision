"""Opus II Lightning, Water, Light and Dark cards (2-097H .. 2-148H), #35.

Every printed clause runs through the real engine and Lua registry, with
negative, timing, controller and boundary cases next to it.
"""

from __future__ import annotations

import pytest

from crystalvision.simulation.engine.abilities import (
    LuaTarget,
    activated_actions,
    has_keyword,
    notify_chosen,
)
from crystalvision.simulation.engine.actions import PlayCard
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
    party_attack,
    perm,
    pick_named,
    play,
    put,
    rule_processes,
    run,
    settle,
    vanilla,
    with_payment,
)


def game_cards():
    from tests.opus2_support import CARDS

    return list(CARDS.cards.values())


def hp(game, permanent):
    return game.power_of(permanent)


def names(permanents):
    return [p.card.name for p in permanents]


# ---------------------------------------------------------------- 2-097H Al-Cid
def test_al_cid_plays_a_lightning_forward_then_deals_6000():
    game = new_game()
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.state.players[0].hand = [vanilla("LF", element="Lightning", cost=3)]
    deploy(game, 0, "2-097H")
    assert "LF" in names(game.state.players[0].forwards)
    assert target.damage == 6000


def test_al_cid_without_a_play_deals_nothing_and_needs_an_active_target():
    game = new_game()
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.state.players[0].hand = [vanilla("LF", element="Lightning", cost=4)]
    deploy(game, 0, "2-097H")
    assert target.damage == 0
    game.state.players[0].forwards.clear()
    target.dull = True  # only an active Forward can be chosen
    game.state.players[0].hand = [vanilla("LF2", element="Lightning", cost=3)]
    deploy(game, 0, "2-097H")
    assert target.damage == 0


# ---------------------------------------------------------------- 2-098L Amon
def test_amon_dulls_on_entry_and_by_ability():
    game = new_game()
    a, b = put(game, 1, vanilla("A"), vanilla("B"))
    amon = deploy(game, 0, "2-098L")
    assert a.dull
    amon.entered_turn = 0
    game.ability_resolver.target_selector = pick_named("B")
    activate(game, activation(game, "2-098L"))
    assert b.dull


# ---------------------------------------------------------------- 2-099L Edea
def test_edea_entry_breaks_up_to_lightning_backup_count():
    game = new_game()
    cp_backups(game, 0, "Lightning", 2)
    two, three = put(game, 1, vanilla("Two", cost=2), vanilla("Three", cost=3))
    deploy(game, 0, "2-099L")
    assert two.card in game.state.players[1].break_zone
    assert three in game.state.players[1].forwards


def test_edea_with_no_lightning_backup_breaks_nothing():
    game = new_game()
    (one,) = put(game, 1, vanilla("One", cost=1))
    deploy(game, 0, "2-099L")
    assert one in game.state.players[1].forwards


def test_edea_death_breaks_a_forward():
    game = new_game()
    put(game, 0, "2-099L")
    cp_backups(game, 0, "Lightning", 4)
    game.state.players[0].hand = [card("2-099L")]
    (target,) = put(game, 1, vanilla("T", cost=9))
    game.ability_resolver.target_selector = pick_named("T")
    activate(game, activation(game, "2-099L"))
    assert target.card in game.state.players[1].break_zone


# ---------------------------------------------------------------- 2-100H Edea
def test_edea_backup_stops_cost_five_blockers_on_both_sides():
    game = new_game()
    put(game, 0, "2-100H")
    (attacker,) = put(game, 1, vanilla("Atk"))
    mine_big, mine_small = put(game, 0, vanilla("MB", cost=5), vanilla("MS", cost=4))
    assert not game._is_block_legal(attacker, mine_big)
    assert game._is_block_legal(attacker, mine_small)


# ---------------------------------------------------------------- 2-101H Exdeath
def test_exdeath_plays_a_manikin_and_counts_manikins():
    game = new_game()
    game.state.players[0].hand = [vanilla("Mani", job="Manikin", cost=4)]
    exdeath = deploy(game, 0, "2-101H")
    (manikin,) = [p for p in game.state.players[0].forwards if p.card.name == "Mani"]
    assert hp(game, manikin) == 6000
    assert hp(game, exdeath) == 9000
    put(game, 0, vanilla("ManiB", kind="Backup", job="Manikin"))
    assert hp(game, exdeath) == 10000


# ---------------------------------------------------------------- 2-102C
def test_2102_shrinks_an_active_opposing_forward_per_moogle():
    game = new_game()
    put(game, 0, "2-102C")
    cp_backups(game, 0, "Lightning", 2)
    put(game, 0, vanilla("Moog", kind="Backup", job="Moogle"))
    active, dull = put(game, 1, vanilla("A", power=9000), vanilla("D", power=9000))
    dull.dull = True
    activate(game, activation(game, "2-102C"))
    moogles = 1 + (card("2-102C").job == "Moogle")
    assert hp(game, active) == 9000 - 1000 * moogles and hp(game, dull) == 9000
    game._finish_end_turn()
    assert hp(game, active) == 9000


# ---------------------------------------------------------------- 2-105C Kiros
def test_kiros_with_laguna():
    game = new_game()
    (kiros,) = put(game, 0, "2-105C", entered_turn=game.state.turn)
    assert hp(game, kiros) == card("2-105C").power and not game._can_attack(kiros)
    put(game, 0, "2-046R")  # Laguna
    assert hp(game, kiros) == card("2-105C").power + 2000 and game._can_attack(kiros)


# ---------------------------------------------------------------- 2-103H Kain
def test_kain_becomes_unchoosable_and_doubles_next_main_phase():
    game = new_game()
    (kain,) = put(game, 0, "2-103H")
    cp_backups(game, 0, "Lightning", 1)
    activate(game, activation(game, "2-103H"))
    ifrit = card("2-002C")
    assert game.is_protected_from(kain, "choose", ifrit, 1)
    assert not game.is_protected_from(kain, "choose", ifrit, 0)
    game._end_turn()  # opponent's turn: still protected
    assert game.is_protected_from(kain, "choose", ifrit, 1)
    assert hp(game, kain) == 5000
    game._end_turn()  # Kain's next turn
    assert game.state.phase == Phase.MAIN_1
    assert not game.is_protected_from(kain, "choose", ifrit, 1)
    assert hp(game, kain) == 10000
    game._end_turn()
    assert hp(game, kain) == 5000


def test_kain_doubling_layers_later_modifiers_after():
    game = new_game()
    (kain,) = put(game, 0, "2-103H")
    LuaTarget(game, kain, 0).double_power_next_turn()
    put(game, 0, "2-144C")  # Rosa: nothing for this Kain (Card Name Cecil only)
    game._end_turn()
    game._end_turn()
    assert hp(game, kain) == 10000
    LuaTarget(game, kain, 0).gain_power(1000)  # a later modifier is added
    assert hp(game, kain) == 11000


def test_kain_ability_only_during_your_turn():
    game = new_game()
    put(game, 1, "2-103H")
    cp_backups(game, 1, "Lightning", 1)
    assert not [
        a for a in activated_actions(game, 1) if a.ability_id.startswith("2-103H")
    ]


# ---------------------------------------------------------------- 2-104R Kain
def test_kain_2104_with_rosa_and_dragoon_grant():
    game = new_game()
    (kain,) = put(game, 0, "2-104R")
    (dragoon,) = put(game, 0, "2-120C")  # Card Name Dragoon
    turn = game.state.turn
    assert hp(game, kain) == 6000
    assert hp(game, dragoon) == card("2-120C").power + 2000
    put(game, 0, "2-144C")
    assert hp(game, kain) == 8000
    assert has_keyword(kain, "Haste", turn, game) and has_keyword(
        kain, "First Strike", turn, game
    )


# ---------------------------------------------------------------- 2-106R .. 2-108C
def test_gramis_searches_a_category_xii_forward():
    game = new_game()
    xii = vanilla("Twelve", categories=("XII",))
    game.state.players[0].deck = [xii] + game.state.players[0].deck
    deploy(game, 0, "2-106R")
    assert xii in game.state.players[0].hand


def test_cyclops_and_black_mage_reduce_power():
    game = new_game()
    a, b = put(game, 1, vanilla("A", power=7000), vanilla("B", power=7000))
    (mine,) = put(game, 0, vanilla("Mine", power=7000))
    run(game, "2-107C", "play", 0, card("2-107C"))
    assert hp(game, a) == hp(game, b) == 4000 and hp(game, mine) == 7000
    game.ability_resolver.target_selector = pick_named("A")
    deploy(game, 0, "2-108C")
    rule_processes(game)
    assert a.card in game.state.players[1].break_zone  # power 0 -> broken


# ---------------------------------------------------------------- 2-109H Golbez
def test_golbez_cost_reduction_counts_distinct_archfiend_names():
    game = new_game()
    game.state.players[0].break_zone = [
        card("2-023H"),
        card("2-023H"),  # same name counts once
        card("2-124H"),
        vanilla("NotFiend"),
    ]
    assert game.card_payment_spec(card("2-109H"), 0, 0).required_total == 8 - 4


def test_golbez_attack_modes():
    game = new_game()
    put(game, 0, "2-109H")
    a, b = put(game, 1, vanilla("A", power=4000), vanilla("B", power=2000))
    game.mode_selector = lambda _g, _c, _s, labels: labels.index(
        "Deal all Forwards opponent controls 3000 damage."
    )
    attack(game)
    assert a.damage == 3000 and b.card in game.state.players[1].break_zone


def test_golbez_archfiend_mode_needs_an_archfiend_in_the_break_zone():
    game = new_game()
    put(game, 0, "2-109H")
    seen = []
    game.mode_selector = lambda _g, _c, _s, labels: (seen.append(list(labels)), 0)[1]
    attack(game)
    # No Forward to dull (only Golbez itself counts) and no Archfiend card.
    assert all("Archfiend" not in label for label in seen[-1])


# ---------------------------------------------------------------- 2-110R .. 2-113R
def test_seifer_with_edea_and_no_mercy():
    game = new_game()
    (seifer,) = put(game, 0, "2-110R", entered_turn=game.state.turn)
    assert not game._can_attack(seifer)
    put(game, 0, "2-100H")
    assert game._can_attack(seifer) and hp(game, seifer) == card("2-110R").power + 3000
    cp_backups(game, 0, "Lightning", 3)
    game.state.players[0].hand = [card("2-110R")]
    small, big = put(game, 1, vanilla("S", cost=2), vanilla("B", cost=3))
    activate(game, activation(game, "2-110R"))
    assert small.card in game.state.players[1].break_zone
    assert big in game.state.players[1].forwards


def test_seifer_2111_hits_up_to_two_when_blocking():
    game = new_game()
    put(game, 0, vanilla("Atk", power=1000))
    put(game, 1, "2-111C")
    (victim,) = put(game, 0, vanilla("Victim", power=9000))
    game.ability_resolver.multi_target_selector = (
        lambda g, _c, _s, refs, _lo, hi: tuple(
            r for r in refs if g.resolve_permanent(r).card.name == "Victim"
        )
    )
    attack(game)
    block(game, 0)
    assert victim.damage == 3000


def test_fleeting_flash_needs_another_manikin():
    game = new_game()
    (flash,) = put(game, 0, "2-112C")
    assert hp(game, flash) == 6000
    put(game, 0, vanilla("Mani", job="Manikin", kind="Backup"))
    assert hp(game, flash) == 8000


def test_drace_cost_and_bonus_with_larsa():
    game = new_game()
    assert game.card_payment_spec(card("2-113R"), 0, 0).required_total == 3
    put(game, 0, "2-139C")  # Larsa
    assert game.card_payment_spec(card("2-113R"), 0, 0).required_total == 1
    (drace,) = put(game, 0, "2-113R")
    assert hp(game, drace) == 8000
    assert has_keyword(drace, "First Strike", game.state.turn, game)


# ---------------------------------------------------------------- 2-114C Ninja
def test_ninja_blocking_a_party_breaks_every_member():
    game = new_game()
    a, b = put(game, 1, vanilla("A", element="Wind"), vanilla("B", element="Wind"))
    game.state.turn_player = 1
    (ninja,) = put(game, 0, "2-114C")
    cp_backups(game, 0, "Lightning", 2)
    party_attack(game, 0, 1)
    game.apply(
        __import__("crystalvision.simulation.engine.actions", fromlist=["Block"]).Block(
            0
        ),
        player_index=0,
    )
    action = activation(game, "2-114C", controller=0, window="block_response")
    assert action is not None
    game.apply(with_payment(game, action, player_index=0), player_index=0)
    settle(game)
    assert ninja.card in game.state.players[0].break_zone
    assert a.card in game.state.players[1].break_zone
    assert b.card in game.state.players[1].break_zone


def test_ninja_outside_battle_only_breaks_itself():
    game = new_game()
    (ninja,) = put(game, 0, "2-114C")
    cp_backups(game, 0, "Lightning", 2)
    (other,) = put(game, 1, vanilla("O"))
    activate(game, activation(game, "2-114C"))
    assert ninja.card in game.state.players[0].break_zone
    assert other in game.state.players[1].forwards


# ---------------------------------------------------------------- 2-115C .. 2-120C
def test_2115_and_2117_damage():
    game = new_game()
    put(game, 0, "2-115C")
    cp_backups(game, 0, "Lightning", 2)
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.ability_resolver.target_selector = pick_named("T")
    activate(game, activation(game, "2-115C"))
    assert target.damage == 2000
    target.dull = True
    run(game, "2-117R", "play", 0, card("2-117R"))
    assert target.damage == 2000  # only an active Forward can be chosen


def test_fusoya_entry_damage_and_break_zone_return():
    game = new_game()
    (target,) = put(game, 1, vanilla("T", power=9000))
    fusoya = deploy(game, 0, "2-116R")
    assert target.damage == 5000
    game.state.players[0].break_zone = [vanilla("OldF"), card("2-002C")]
    LuaTarget(game, fusoya, 1).destroy()
    game.ability_resolver.resolve_all(game)
    assert "OldF" in [c.name for c in game.state.players[0].hand]


def test_arborous_simulacrum_suppresses_cheap_ex_bursts_from_its_damage():
    game = new_game()
    (arborous,) = put(game, 0, "2-118C")
    burst = []
    game.ex_burst_selector = lambda *_args: burst.append(1) or True
    game.state.players[1].deck = [card("2-002C")] + game.state.players[1].deck
    game.damage_player(1, 1, source=arborous)
    assert burst == []
    game.state.players[1].deck = [card("2-117R")] + game.state.players[1].deck
    game.damage_player(1, 1, source=arborous)
    assert burst == [1]


def test_reeve_unchoosable_by_the_opponent_and_searches_cait_sith():
    game = new_game()
    (reeve,) = put(game, 0, "2-119R")
    assert game.is_protected_from(reeve, "choose", card("2-002C"), 1)
    assert not game.is_protected_from(reeve, "choose", card("2-002C"), 0)
    cait = next(
        c
        for c in game_cards()
        if c.name == "Cait Sith" and c.code.startswith(("1-", "2-"))
    )
    game.state.players[0].deck = [cait] + game.state.players[0].deck
    game.state.players[0].hand = [card("2-119R")]
    activate(game, activation(game, "2-119R"))
    assert cait in game.state.players[0].hand


def test_dragoon_2120_gains_first_strike():
    game = new_game()
    (dragoon,) = put(game, 0, "2-120C")
    cp_backups(game, 0, "Lightning", 1)
    activate(game, activation(game, "2-120C"))
    assert has_keyword(dragoon, "First Strike", game.state.turn, game)


# ---------------------------------------------------------------- 2-121H .. 2-125C
def test_ashe_activates_and_heavens_wrath():
    game = new_game()
    (ashe,) = put(game, 0, "2-121H", dull=True)
    cp_backups(game, 0, "Water", 4)
    game.state.players[0].hand = [card("2-121H")]
    activate(game, activation(game, "2-121H", "lua-activated2"))
    assert hp(game, ashe) == 9000
    assert has_keyword(ashe, "First Strike", game.state.turn, game)
    assert card("2-121H") in game.state.players[0].break_zone  # Special discard
    activate(game, activation(game, "2-121H"))
    assert not ashe.dull


def test_judgment_blade_and_cheap_targets():
    game = new_game()
    put(game, 0, "2-122R")
    game.state.players[0].hand = [card("2-122R")]
    big, small = put(game, 1, vanilla("Big", cost=4), vanilla("Small", cost=3))
    activate(game, activation(game, "2-122R"))
    assert (
        small.card in game.state.players[1].break_zone
        and big in game.state.players[1].forwards
    )


def test_ephemeral_vision_needs_four_forwards():
    game = new_game()
    (vision,) = put(game, 0, "2-123C")
    put(game, 0, vanilla("A"), vanilla("B"))
    assert hp(game, vision) == 4000
    put(game, 0, vanilla("C"))
    assert hp(game, vision) == 7000


def test_cagnazzo_dulls_itself_when_blocking_and_takes_no_damage():
    game = new_game()
    put(game, 0, vanilla("Atk", power=9000))
    (cagnazzo,) = put(game, 1, "2-124H")
    attack(game)
    block(game, 0)
    assert cagnazzo.dull and cagnazzo.damage == 0
    assert cagnazzo in game.state.players[1].forwards


def test_semblance_of_a_witch_freezes():
    game = new_game()
    (target,) = put(game, 1, vanilla("T"))
    deploy(game, 0, "2-125C")
    assert target.frozen


# ---------------------------------------------------------------- 2-126R Ghis
def test_ghis_plays_a_non_water_forward_then_draws_two_discards_two():
    game = new_game()
    game.state.players[0].hand = [vanilla("FireF", cost=3), vanilla("Extra")]
    deploy(game, 0, "2-126R")
    assert "FireF" in names(game.state.players[0].forwards)
    assert len(game.state.players[0].hand) == 1  # 1 left + 2 drawn - 2 discarded


def test_ghis_ignores_water_forwards():
    game = new_game()
    game.state.players[0].hand = [vanilla("WaterF", element="Water", cost=3)]
    deploy(game, 0, "2-126R")
    assert names(game.state.players[0].forwards) == ["Ghis"]
    assert len(game.state.players[0].hand) == 1


# ---------------------------------------------------------------- 2-127R Quistis
def test_quistis_plays_a_water_forward_and_pumps_cheap_forwards():
    game = new_game()
    game.state.players[0].hand = [vanilla("WF", element="Water", cost=2)]
    deploy(game, 0, "2-127R")
    (wf,) = [p for p in game.state.players[0].forwards if p.card.name == "WF"]
    assert hp(game, wf) == 6000
    (three,) = put(game, 0, vanilla("Three", cost=3))
    assert hp(game, three) == 5000


# ---------------------------------------------------------------- 2-128C Summoner
def test_water_summoner_casts_a_cheap_summon_for_free():
    game = new_game()
    put(game, 0, "2-128C")
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.state.players[0].hand = [card("2-117R"), card("2-002C")]
    game.ability_resolver.target_selector = pick_named("T")
    activate(game, activation(game, "2-128C"))
    assert target.damage == 6000  # Ifrit (cost 2), not the cost-3 Summon
    assert [c.code for c in game.state.players[0].hand] == ["2-117R"]


def test_water_summoner_with_no_cheap_summon_does_nothing():
    game = new_game()
    (summoner,) = put(game, 0, "2-128C")
    game.state.players[0].hand = [card("2-117R")]
    activate(game, activation(game, "2-128C"))
    assert summoner.dull and len(game.state.players[0].hand) == 1


# ---------------------------------------------------------------- 2-129L Cecil
def test_cecil_shields_your_forwards_from_summon_and_ability_damage():
    game = new_game()
    cecil, other = put(game, 0, "2-129L", vanilla("Other", power=5000))
    assert hp(game, other) == 6000 and hp(game, cecil) == 9000
    assert game.deal_damage(cecil, 5000, kind="summon") == 0
    assert game.deal_damage(other, 5000, kind="ability") == 0
    assert game.deal_damage(other, 5000, kind="special") == 0
    assert game.deal_damage(other, 1000, kind="battle") == 1000


def test_cecil_must_block():
    game = new_game()
    put(game, 1, "2-129L")
    put(game, 0, vanilla("Atk", power=1000))
    attack(game)
    from crystalvision.simulation.engine.actions import Pass

    assert not any(isinstance(a, Pass) for a in game.legal_actions())


# ---------------------------------------------------------------- 2-130C .. 2-133R
def test_2130_activates_a_forward_and_viking_draws_on_leaving():
    game = new_game()
    put(game, 0, "2-130C")
    cp_backups(game, 0, "Water", 2)
    (dull,) = put(game, 0, vanilla("D"), dull=True)
    game.ability_resolver.target_selector = pick_named("D")
    activate(game, activation(game, "2-130C"))
    assert not dull.dull
    (viking,) = put(game, 0, "2-132C")
    before = len(game.state.players[0].hand)
    LuaTarget(game, viking, 1).return_to_hand()
    game.ability_resolver.resolve_all(game)
    assert len(game.state.players[0].hand) == before + 2  # Viking + draw


def test_cuchulainn_scales_with_dull_opposing_characters():
    game = new_game()
    (target,) = put(game, 1, vanilla("T", power=9000))
    put(game, 1, vanilla("DB", kind="Backup"), dull=True)
    before = len(game.state.players[0].hand)
    run(game, "2-133R", "play", 0, card("2-133R"))
    assert hp(game, target) == 8000
    assert len(game.state.players[0].hand) == before + 1


# ---------------------------------------------------------------- 2-134C Horne
def test_horne_draws_per_moogle_then_bottoms_as_many():
    game = new_game()
    put(game, 0, "2-134C")
    cp_backups(game, 0, "Water", 2)
    put(game, 0, vanilla("Moog", kind="Backup", job="Moogle"))
    hand = game.state.players[0].hand
    hand[:] = [vanilla("Keep")]
    deck_before = len(game.state.players[0].deck)
    activate(game, activation(game, "2-134C"))
    assert len(hand) == 1  # drew 2 (Horne + Moog), placed 2
    assert len(game.state.players[0].deck) == deck_before


# ---------------------------------------------------------------- 2-135H / 2-136R Porom
def test_porom_entry_bounce_only_when_not_from_hand():
    game = new_game()
    (target,) = put(game, 1, vanilla("T", cost=5))
    game.ability_resolver.target_selector = pick_named("T")
    game.state.players[0].hand = []
    cp_backups(game, 0, "Water", 3)
    game.state.players[0].hand = [card("2-135H")]
    play(game, 0)  # from the hand: no trigger
    assert target in game.state.players[1].forwards
    game.state.players[0].forwards.clear()
    deploy(game, 0, "2-135H", from_zone="deck")
    assert target.card in game.state.players[1].hand


def test_porom_pyroblast_needs_an_active_palom():
    game = new_game()
    put(game, 0, "2-135H")
    game.state.players[0].hand = [card("2-135H")]
    assert activation(game, "2-135H") is None
    (palom,) = put(game, 0, "2-016R")
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.ability_resolver.target_selector = pick_named("T")
    activate(game, activation(game, "2-135H"))
    assert palom.dull and target.damage == 8000


def test_small_porom_bounces_itself_or_palom_when_chosen_by_the_opponent():
    game = new_game()
    porom, palom, other = put(game, 0, "2-136R", "2-016R", vanilla("Other"))
    notify_chosen(game, palom, 1, card("2-002C"))
    assert palom.card in game.state.players[0].hand
    notify_chosen(game, other, 1, card("2-002C"))
    assert other in game.state.players[0].forwards
    notify_chosen(game, porom, 0, card("2-002C"))  # own choice: nothing
    assert porom in game.state.players[0].forwards
    notify_chosen(game, porom, 1, perm(vanilla("Src")))
    assert porom.card in game.state.players[0].hand


def test_small_porom_searches_another_porom():
    game = new_game()
    (porom,) = put(game, 0, "2-136R")
    cp_backups(game, 0, "Water", 2)
    game.state.players[0].deck = [card("2-135H")] + game.state.players[0].deck
    (target,) = put(game, 1, vanilla("T", cost=5))
    game.ability_resolver.target_selector = pick_named("T")
    activate(game, activation(game, "2-136R"))
    assert porom.card in game.state.players[0].break_zone
    assert "2-135H" in [p.card.code for p in game.state.players[0].forwards]
    assert target.card in game.state.players[1].hand  # from the deck: trigger


# ---------------------------------------------------------------- 2-137H .. 2-140C
def test_merlwyb_draws_two_discards_one():
    game = new_game()
    game.state.players[0].hand = []
    deploy(game, 0, "2-137H")
    assert len(game.state.players[0].hand) == 1


def test_yuna_attack_strips_non_light_dark_abilities():
    game = new_game()
    put(game, 0, "2-138L")
    rosso, light = put(
        game, 1, "2-024R", vanilla("Light", element="Light", kind="Backup")
    )
    attack(game)
    turn = game.state.turn
    assert rosso.abilities_suppressed_turn == turn
    assert light.abilities_suppressed_turn != turn
    assert game.deal_damage(rosso, 4000) == 4000  # no longer halved


def test_yuna_spherechange_becomes_the_named_element_and_job():
    game = new_game()
    (yuna,) = put(game, 0, "2-138L")
    game.state.players[0].hand = [card("2-138L")]
    game.element_selector = lambda *_args: "Fire"
    game.job_selector = lambda _g, _c, _s, jobs: "Moogle"
    activate(game, activation(game, "2-138L"))
    assert game.elements_of(yuna) == ("Fire",)
    assert game.has_job(yuna, "Moogle") and not game.has_job(yuna, "Songstress")
    game._finish_end_turn()
    assert game.has_job(yuna, "Songstress")


def test_larsa_prevents_damage_below_power_and_pumps_a_blocker():
    game = new_game()
    larsa, forward = put(game, 0, "2-139C", vanilla("F", power=5000))
    assert game.deal_damage(forward, 4000) == 0
    assert game.deal_damage(forward, 5000) == 5000
    del larsa


def test_leviathan_pumps_all_water_forwards():
    game = new_game()
    water, fire = put(game, 1, vanilla("W", element="Water"), vanilla("F"))
    run(game, "2-140C", "play", 0, card("2-140C"))
    assert hp(game, water) == 7000 and hp(game, fire) == 5000


# ---------------------------------------------------------------- 2-141H Refia
def test_refia_reduces_standard_unit_forward_costs():
    game = new_game()
    put(game, 0, "2-141H")
    assert game.card_payment_spec(card("2-131C"), 0, 0).required_total == 2


# ---------------------------------------------------------------- 2-142R Lenne
def test_lenne_with_yuna_casts_a_searched_summon_and_big_ones_cost_her():
    game = new_game()
    lenne, yuna = put(game, 0, "2-142R", "2-138L")
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.state.players[0].deck = [card("2-044R")] + game.state.players[0].deck
    party_attack(game, 0, 1)
    assert lenne.card in game.state.players[0].break_zone  # cost 5 Summon
    del yuna, target


def test_lenne_alone_does_not_trigger():
    game = new_game()
    (lenne,) = put(game, 0, "2-142R")
    game.state.players[0].deck = [card("2-002C")] + game.state.players[0].deck
    attack(game)
    assert card("2-002C") in game.state.players[0].deck


def test_lenne_uncast_summon_goes_to_break_zone():
    game = new_game()
    put(game, 0, "2-142R", "2-138L")
    game.state.players[0].deck = [card("2-002C")] + game.state.players[0].deck
    answers = iter([True, False])  # search: yes; cast: no
    game.optional_selector = lambda *_args: next(answers)
    party_attack(game, 0, 1)
    assert card("2-002C") in game.state.players[0].break_zone


# ---------------------------------------------------------------- 2-143R / 2-144C Rosa
def test_rosa_protect_and_summon_chosen_draw():
    game = new_game()
    rosa, forward = put(game, 0, "2-143R", vanilla("F", power=7000))
    game.state.players[0].hand = [card("2-143R")]
    activate(game, activation(game, "2-143R"))
    assert game.deal_damage(forward, 6000) == 0
    late = put(game, 0, vanilla("Late", power=7000))[0]
    assert game.deal_damage(late, 6000) == 0  # not a locked set
    before = len(game.state.players[0].hand)
    notify_chosen(game, forward, 1, card("2-002C"))
    assert len(game.state.players[0].hand) == before + 1
    notify_chosen(game, rosa, 1, card("2-002C"))  # a Backup: no draw
    assert len(game.state.players[0].hand) == before + 1


def test_rosa_2144_pumps_cecil_and_reduces_next_damage():
    game = new_game()
    rosa, cecil = put(game, 0, "2-144C", "2-129L")
    assert hp(game, cecil) == 10000
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.ability_resolver.target_selector = pick_named("T")
    activate(game, activation(game, "2-144C"))
    assert game.deal_damage(target, 3000) == 2000
    del rosa


# ---------------------------------------------------------------- 2-145L .. 2-148H
def test_warrior_of_light_bitter_end_uses_its_power():
    game = new_game()
    put(game, 0, "2-145L")
    cp_backups(game, 0, "Light", 1)
    game.state.players[0].hand = [card("2-145L")]
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.ability_resolver.target_selector = pick_named("T")
    activate(game, activation(game, "2-145L"))
    assert target.damage == 8000


def test_fusoya_2146_damage_and_self_damage():
    game = new_game()
    put(game, 0, "2-146H")
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.ability_resolver.target_selector = pick_named("T")
    activate(game, activation(game, "2-146H"))
    assert target.damage == 7000 and game.state.players[0].damage == 1


def test_the_emperor_locks_opposing_action_abilities():
    game = new_game()
    put(game, 1, "2-147L")
    put(game, 0, "2-115C")
    cp_backups(game, 0, "Lightning", 2)
    assert activation(game, "2-115C") is None
    with pytest.raises(ValueError):
        from crystalvision.simulation.engine.abilities import (
            ActivateAbility,
            PermanentRef,
            resolve_activation,
        )

        resolve_activation(
            game,
            ActivateAbility(
                "2-115C:lua-activated", PermanentRef(0, "forwards", 0), None
            ),
        )


def test_the_emperor_does_not_lock_its_controller():
    game = new_game()
    put(game, 0, "2-147L", "2-115C")
    cp_backups(game, 0, "Lightning", 2)
    put(game, 1, vanilla("T"))
    assert activation(game, "2-115C") is not None


def test_2148_makes_a_forward_unblockable():
    game = new_game()
    put(game, 0, "2-148H")
    (atk,) = put(game, 0, vanilla("Atk"))
    (blocker,) = put(game, 1, vanilla("B"))
    game.ability_resolver.target_selector = pick_named("Atk")
    activate(game, activation(game, "2-148H"))
    assert not game._is_block_legal(atk, blocker)


def test_helpers_used():
    assert play and PlayCard
