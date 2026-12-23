"""Opus III Fire cards (3-001C .. 3-024R, 3-149S): one test group per card.

Real engine, real Lua scripts: abilities are activated with real payments,
triggers come from engine events. Rulings: Game Research (see the PR).
"""

from __future__ import annotations

from crystalvision.simulation.engine.abilities import has_keyword
from crystalvision.simulation.engine.actions import Block

from .opus3_support import (
    Attack,
    Pass,
    Step,
    ability_action,
    activate,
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
    pick_card,
    play,
    put,
    settle,
    to_hand,
    vanilla,
)


def foe(game, tag="Foe", power=9000, cost=3, player=1, **kw):
    return put(game, vanilla(tag, power, cost, **kw), player)


# ------------------------------------------------------------- 3-001C
def test_red_mage_deals_8000_with_four_red_mages():
    game = new_game()
    for _ in range(3):
        put(game, "3-001C")
    target = foe(game)
    enter(game, "3-001C")  # the entering one counts: 4
    assert target.damage == 8000


def test_red_mage_does_nothing_with_three_red_mages():
    game = new_game()
    for _ in range(2):
        put(game, "3-001C")
    target = foe(game)
    enter(game, "3-001C")
    assert target.damage == 0


def test_red_mage_only_chooses_opponent_forwards():
    game = new_game()
    for _ in range(3):
        put(game, "3-001C")
    mine = put(game, vanilla("Mine", 9000))
    enter(game, "3-001C")
    assert mine.damage == 0


# ------------------------------------------------------------- 3-002R
def test_ifrit_deals_7000_or_8000_with_a_cadet_forward():
    game = new_game()
    cp(game, "Fire", 4)
    target = foe(game, power=20000)
    play(game, "3-002R")
    assert target.damage == 7000
    game = new_game()
    cp(game, "Fire", 4)
    put(game, vanilla("Cadet", job="Class Zero Cadet"))
    target = foe(game, power=20000)
    choose(game, "Foe")
    play(game, "3-002R")
    assert target.damage == 8000


def test_ifrit_cadet_backup_does_not_count_and_ex_burst_resolves():
    game = new_game()
    put(game, vanilla("CadetBk", card_type="Backup", job="Class Zero Cadet"))
    target = foe(game, power=20000)
    assert game._resolve_ex_burst(0, card("3-002R"))
    assert target.damage == 7000


# ------------------------------------------------------------- 3-003R
def test_ace_boosts_other_cadet_forwards_only():
    game = new_game()
    ace = put(game, "3-003R")
    cadet = put(game, vanilla("Cadet", job="Class Zero Cadet"))
    other = put(game, vanilla("Other", job="Knight"))
    their_cadet = foe(game, "TheirCadet", job="Class Zero Cadet")
    assert game.power_of(ace) == 7000
    assert game.power_of(cadet) == 6000
    assert game.power_of(other) == 5000
    assert game.power_of(their_cadet) == 9000


def ace_cut_cards(top):
    game = new_game()
    ace = put(game, "3-003R")
    cp(game, "Fire", 1)
    to_hand(game, "3-003R")  # Special discard
    deck = game.state.players[0].deck
    deck[:0] = top
    target = foe(game, power=20000)
    choose(game, "Foe")
    return game, ace, target


def test_ace_cut_cards_one_damage_event_per_cadet_revealed():
    cadets = [vanilla(f"C{i}", job="Class Zero Cadet") for i in range(2)]
    others = [vanilla("N1", job="Knight"), vanilla("N2")]
    game, ace, target = ace_cut_cards([cadets[0], others[0], cadets[1], others[1]])
    put(game, "3-016H", player=1)  # Palom: +1000 per damage event
    activate(game, ace)
    assert target.damage == 8000 + 1000  # one 8000 event, Palom once
    deck = game.state.players[0].deck
    assert set(map(id, deck[-4:])) == set(map(id, cadets + others))


def test_ace_cut_cards_no_cadet_deals_nothing_but_bottoms_cards():
    top = [vanilla(f"N{i}") for i in range(4)]
    game, ace, target = ace_cut_cards(top)
    activate(game, ace)
    assert target.damage == 0
    assert game.state.players[0].deck[-4:] == top


def test_ace_cut_cards_cancelled_when_target_is_gone():
    top = [vanilla(f"C{i}", job="Class Zero Cadet") for i in range(4)]
    game, ace, target = ace_cut_cards(top)
    hold_priority(game)
    activate(game, ace, resolve=False)
    assert game.state.stack
    game.state.players[1].forwards.remove(target)
    settle(game)
    # Nothing happens, not even the reveal (Game Research ruling).
    assert game.state.players[0].deck[:4] == top


# ------------------------------------------------------------- 3-004H
def test_garland_soul_of_chaos_adds_1000_per_x():
    for x in (0, 2):
        game = new_game()
        garland = put(game, "3-004H")
        to_hand(game, "3-004H")
        cp(game, "Fire", 3)
        target = foe(game, power=30000)
        choose(game, "Foe")
        activate(
            game,
            garland,
            payment=lambda options, x=x: next(
                o for o in options if len(o.spent_cp) == x
            ),
        )
        assert target.damage == 6000 + 1000 * x
        assert garland.dull


def test_garland_reduction_only_during_its_controllers_turn():
    game = new_game()
    garland = put(game, "3-004H")
    assert game.deal_damage(garland, 3000) == 1000
    game.state.turn_player = 1
    assert game.deal_damage(garland, 3000) == 3000


# ------------------------------------------------------------- 3-005C
def test_imaginary_brawler_highest_cost_forward_cannot_block():
    game = new_game(attack_turn=True)
    put(game, "3-005C")
    high = foe(game, "High", cost=5)
    low = foe(game, "Low", cost=2)
    choose(game, "Low", "High")  # Low is not offered: High is chosen
    attack(game, 0)
    assert game.state.step is Step.BLOCKER_DECLARATION
    blockers = {a.forward_index for a in game.legal_actions() if isinstance(a, Block)}
    them = game.state.players[1].forwards
    assert them.index(high) not in blockers and them.index(low) in blockers


# ------------------------------------------------------------- 3-006R
def test_king_gains_1000_per_other_cadet_forward():
    game = new_game()
    king = put(game, "3-006R")
    put(game, vanilla("C1", job="Class Zero Cadet"))
    put(game, vanilla("C2", job="Class Zero Cadet"))
    put(game, vanilla("CB", job="Class Zero Cadet", card_type="Backup"))
    foe(game, "TheirCadet", job="Class Zero Cadet")
    assert game.power_of(king) == 9000 + 2000


def test_king_point_blank_shot_deals_kings_current_power():
    game = new_game()
    king = put(game, "3-006R")
    put(game, vanilla("C1", job="Class Zero Cadet"))
    cp(game, "Fire", 1)
    to_hand(game, "3-006R")
    target = foe(game, power=30000)
    choose(game, "Foe")
    activate(game, king)
    assert target.damage == 10000 and king.dull


# ------------------------------------------------------------- 3-007C
def test_bard_gives_my_forwards_2000_and_goes_to_break_zone():
    game = new_game()
    bard = put(game, "3-007C")
    cp(game, "Fire", 2)
    mine = put(game, vanilla("Mine"))
    theirs = foe(game)
    activate(game, bard)
    assert game.power_of(mine) == 7000 and game.power_of(theirs) == 9000
    assert bard.card in game.state.players[0].break_zone


def test_bard_only_during_your_turn():
    game = new_game()
    bard = put(game, "3-007C", player=1)
    cp(game, "Fire", 2, player=1)
    assert ability_action(game, bard) is None


# ------------------------------------------------------------- 3-008C
def test_cloud_brave_needs_another_category_vii_forward():
    game = new_game()
    cloud = put(game, "3-008C")
    turn = game.state.turn
    assert not has_keyword(cloud, "Brave", turn, game)
    put(game, vanilla("VIIBk", card_type="Backup", categories=("VII",)))
    assert not has_keyword(cloud, "Brave", turn, game)
    put(game, vanilla("VIIFw", categories=("VII",)))
    assert has_keyword(cloud, "Brave", turn, game)


def test_cloud_ability_only_targets_attacking_forwards():
    game = new_game(attack_turn=True)
    hold_priority(game)
    attacker = put(game, vanilla("Atk"))
    idle = put(game, vanilla("Idle"))
    cloud = put(game, "3-008C")
    choose(game, "Idle", "Atk")  # Idle is not attacking: never offered
    game.apply(Attack(0))
    pass_until(game, lambda: game.state.attacker is attacker)
    assert game.decision_player == 0
    activate(game, cloud)
    assert game.power_of(attacker) == 7000 and game.power_of(idle) == 5000


def test_cloud_ability_without_an_attacking_forward_does_nothing():
    game = new_game()
    idle = put(game, vanilla("Idle"))
    cloud = put(game, "3-008C")
    activate(game, cloud)
    assert game.power_of(idle) == 5000 and game.power_of(cloud) == 7000


# ------------------------------------------------------------- 3-009C
def test_cater_abilities():
    game = new_game()
    cater = put(game, "3-009C")
    cp(game, "Wind", 1)
    cp(game, "Lightning", 1)
    healthy = foe(game, "Healthy")
    activate(game, cater)
    assert healthy.damage == 1000
    cater.dull = False
    choose(game, "Healthy")
    activate(game, cater, 2)
    assert healthy.damage == 3000  # it was damaged, so it was a legal target


def test_cater_second_ability_needs_a_damaged_forward():
    game = new_game()
    cater = put(game, "3-009C")
    cp(game, "Lightning", 1)
    clean = foe(game, "Clean")
    activate(game, cater, 2)
    assert clean.damage == 0


# ------------------------------------------------------------- 3-010R
def test_gekkou_may_play_a_ninja_of_cost_4_or_less():
    game = new_game()
    to_hand(game, vanilla("BigNinja", cost=5, job="Ninja"))
    small = to_hand(game, vanilla("SmallNinja", cost=4, job="Ninja"))
    to_hand(game, vanilla("NotNinja", cost=2))
    game.search_choice_selector = pick_card("BigNinja", "SmallNinja")
    enter(game, "3-010R")
    names = [p.card.name for p in game.state.players[0].forwards]
    assert "SmallNinja" in names and "BigNinja" not in names
    assert small not in game.state.players[0].hand


def test_gekkou_boost_hits_job_and_name_ninja():
    game = new_game()
    gekkou = put(game, "3-010R")
    cp(game, "Fire", 2)
    job = put(game, vanilla("JobNinja", job="Ninja"))
    named = put(game, vanilla("N", name="Ninja"))
    plain = put(game, vanilla("Plain"))
    activate(game, gekkou)
    assert game.power_of(job) == 6000 and game.power_of(named) == 6000
    assert game.power_of(plain) == 5000 and game.power_of(gekkou) == 8000


# ------------------------------------------------------------- 3-011C
def test_gladiator_counts_opponent_backups():
    game = new_game()
    gladiator = put(game, "3-011C")
    cp(game, "Fire", 2)  # mine do not count
    cp(game, "Ice", 3, player=1)
    assert game.power_of(gladiator) == 3000 + 3000


# ------------------------------------------------------------- 3-012L
def test_zack_enter_boosts_my_forwards():
    game = new_game()
    mine = put(game, vanilla("Mine"))
    theirs = foe(game)
    zack = enter(game, "3-012L")
    assert game.power_of(mine) == 7000 and game.power_of(zack) == 10000
    assert game.power_of(theirs) == 9000


def test_zack_break_zone_trigger_searches_cloud_to_hand_or_field():
    for option, on_field in ((0, False), (1, True)):
        game = new_game()
        zack = put(game, "3-012L")
        game.state.players[0].deck.insert(5, card("3-008C"))  # Cloud cost 3
        game.option_selector = lambda *_a, option=option: option
        break_now(game, zack)
        me = game.state.players[0]
        in_play = any(p.card.code == "3-008C" for p in me.forwards)
        assert in_play is on_field
        if on_field:
            assert next(p for p in me.forwards if p.card.code == "3-008C").dull
        else:
            assert any(c.code == "3-008C" for c in me.hand)


def test_zack_returned_to_hand_does_not_trigger():
    game = new_game()
    zack = put(game, "3-012L")
    game.state.players[0].deck.insert(0, card("3-008C"))
    from crystalvision.simulation.engine.abilities import LuaEffectContext

    LuaEffectContext(game, 1, put(game, vanilla("Src"), 1))._wrap_target(
        zack
    ).return_to_hand()
    game.ability_resolver.resolve_all(game)
    assert not any(c.code == "3-008C" for c in game.state.players[0].hand)


# ------------------------------------------------------------- 3-013R
def test_amarant_sacrifices_a_forward_for_its_last_known_power():
    game = new_game()
    amarant = put(game, "3-013R")
    fodder = put(game, vanilla("Fodder", 4000))
    fodder.power_bonus = 3000  # temporary boost counts (last-known power)
    target = foe(game, power=20000)
    choose(game, "Foe")
    activate(
        game,
        amarant,
        payment=lambda options: next(o for o in options if o.sacrifice_forward == 1),
    )
    assert target.damage == 7000
    assert fodder.card in game.state.players[0].break_zone


def test_amarant_may_put_itself_into_the_break_zone():
    game = new_game()
    amarant = put(game, "3-013R")
    target = foe(game, power=20000)
    choose(game, "Foe")
    activate(
        game,
        amarant,
        payment=lambda options: next(o for o in options if o.sacrifice_forward == 0),
    )
    assert target.damage == 9000
    assert amarant.card in game.state.players[0].break_zone


# ------------------------------------------------------------- 3-014C
def test_cinque_forces_a_block_if_possible():
    game = new_game(attack_turn=True)
    cinque = put(game, "3-014C")
    cp(game, "Fire", 1)
    forced = foe(game, "Forced")
    foe(game, "Free")
    put(game, vanilla("Atk"))
    choose(game, "Forced")
    activate(game, cinque)
    attack(game, 1)
    blocks = [a for a in game.legal_actions() if isinstance(a, Block)]
    them = game.state.players[1].forwards
    assert blocks == [Block(them.index(forced))]
    assert not any(isinstance(a, Pass) for a in game.legal_actions())


def test_cinque_forced_forward_that_cannot_block_frees_the_defender():
    game = new_game(attack_turn=True)
    cinque = put(game, "3-014C")
    cp(game, "Fire", 1)
    forced = foe(game, "Forced")
    foe(game, "Free")
    put(game, vanilla("Atk"))
    choose(game, "Forced")
    activate(game, cinque)
    forced.dull = True  # a dull Forward cannot block: "if possible"
    attack(game, 1)
    blocks = [a for a in game.legal_actions() if isinstance(a, Block)]
    assert blocks == [Block(1)]
    assert any(isinstance(a, Pass) for a in game.legal_actions())


def test_cinque_homerun_swing_turn_only():
    game = new_game()
    cinque = put(game, "3-014C")
    to_hand(game, "3-014C")
    activate(game, cinque, 2)
    assert game.power_of(cinque) == 10000
    assert has_keyword(cinque, "Brave", game.state.turn, game)
    other = new_game()
    theirs = put(other, "3-014C", player=1)
    to_hand(other, "3-014C", player=1)
    assert ability_action(other, theirs, 2) is None


# ------------------------------------------------------------- 3-015R
def test_black_waltz_2_scales_with_opponent_hand_and_ex_burst():
    game = new_game()
    for i in range(3):
        to_hand(game, vanilla(f"H{i}"), player=1)
    target = foe(game, power=20000)
    enter(game, "3-015R")
    assert target.damage == 6000
    assert game._resolve_ex_burst(0, card("3-015R"))
    assert target.damage == 12000


# ------------------------------------------------------------- 3-016H
def test_palom_meteor_with_two_targets_deals_leading_amounts():
    game = new_game()
    palom = put(game, "3-016H")
    to_hand(game, "3-016H")
    cp(game, "Fire", 3)
    a = foe(game, "A", power=20000)
    b = foe(game, "B", power=20000)
    choose(game, "B", "A")
    activate(game, palom)
    assert b.damage == 7000 and a.damage == 5000  # 6000/4000 (+1000 each)


def test_palom_increase_applies_to_both_players_forwards_and_battle():
    game = new_game()
    put(game, "3-016H")
    mine = put(game, vanilla("Mine", 20000))
    theirs = foe(game, power=20000)
    assert game.deal_damage(mine, 1000) == 2000
    assert game.deal_damage(theirs, 1000, by_effect=True) == 2000


# ------------------------------------------------------------- 3-017L
def test_vivi_legend_enter_and_firaga():
    game = new_game()
    to_hand(game, vanilla("H"), player=1)
    target = foe(game, power=20000)
    vivi = enter(game, "3-017L")
    assert target.damage == 5000
    vivi.entered_turn = 0
    cp(game, "Fire", 3)
    to_hand(game, "3-017L")
    mine = put(game, vanilla("Mine", 20000))
    activate(game, vivi)
    assert target.damage == 12000 and mine.damage == 7000
    assert vivi not in game.state.players[0].forwards  # 4000 power: broken


# ------------------------------------------------------------- 3-018C
def test_vivi_backup_enter_and_ex_burst():
    game = new_game()
    target = foe(game, power=20000)
    enter(game, "3-018C")
    assert target.damage == 5000
    game._resolve_ex_burst(0, card("3-018C"))
    assert target.damage == 10000


# ------------------------------------------------------------- 3-019H
def test_faris_searches_syldra_and_gains_power_with_lenna():
    game = new_game()
    game.state.players[0].deck.insert(3, card("3-135H"))
    faris = enter(game, "3-019H")
    assert any(c.code == "3-135H" for c in game.state.players[0].hand)
    assert game.power_of(faris) == 8000
    put(game, "3-144L")
    assert game.power_of(faris) == 9000


def test_faris_ex_burst_search_and_may_decline():
    game = new_game()
    game.state.players[0].deck.insert(0, card("3-135H"))
    game.optional_selector = lambda *_a: False
    game._resolve_ex_burst(0, card("3-019H"))
    assert not game.state.players[0].hand


# ------------------------------------------------------------- 3-020H
def test_phoenix_revives_cost_2_or_less_and_burns_opponents():
    game = new_game()
    cp(game, "Fire", 4)
    me = game.state.players[0]
    me.break_zone.extend([vanilla("Big", cost=3), vanilla("Small", 3000, cost=2)])
    theirs = foe(game, power=20000)
    play(game, "3-020H")
    assert [p.card.name for p in me.forwards] == ["Small"]
    assert me.forwards[0].damage == 0  # only the opponent's Forwards
    assert theirs.damage == 2000


def test_phoenix_up_to_one_may_revive_nothing():
    game = new_game()
    cp(game, "Fire", 4)
    game.state.players[0].break_zone.append(vanilla("Small", cost=2))
    game.search_choice_selector = lambda *_a: None
    play(game, "3-020H")
    assert not game.state.players[0].forwards


# ------------------------------------------------------------- 3-021C
def test_fire_cannoneer_hits_two_forwards():
    game = new_game()
    cannoneer = put(game, "3-021C")
    cp(game, "Fire", 3)
    a, b = foe(game, "A"), foe(game, "B")
    activate(game, cannoneer)
    assert a.damage == 5000 and b.damage == 5000
    assert cannoneer.card in game.state.players[0].break_zone


# ------------------------------------------------------------- 3-022H
def test_machina_trigger_when_a_forward_it_damaged_breaks():
    game = new_game()
    machina = put(game, "3-022H")
    victim = foe(game, "Victim", power=3000)
    other = foe(game, "Other", power=20000)
    choose(game, "Other")
    game.deal_damage(victim, 3000, source=machina)
    game._apply_rule_processes()
    game.ability_resolver.resolve_all(game)
    assert victim not in game.state.players[1].forwards
    assert other.damage == 4000


def test_machina_trigger_includes_own_forwards():
    game = new_game()
    machina = put(game, "3-022H")
    mine = put(game, vanilla("Mine", 3000))
    target = foe(game, power=20000)
    game.deal_damage(mine, 3000, source=machina)
    game._apply_rule_processes()
    game.ability_resolver.resolve_all(game)
    assert target.damage == 4000


def test_machina_trigger_needs_the_same_turn():
    game = new_game()
    machina = put(game, "3-022H")
    victim = foe(game, "Victim", power=20000)
    target = foe(game, "Other", power=20000)
    game.deal_damage(victim, 3000, source=machina)
    game.state.turn += 1
    victim.damage = 0
    break_now(game, victim)
    assert target.damage == 0


def test_machina_guardian_blades():
    game = new_game()
    machina = put(game, "3-022H")
    to_hand(game, "3-022H")
    cp(game, "Fire", 3)
    main = foe(game, "Main", power=20000)
    rest = foe(game, "Rest", power=20000)
    mine = put(game, vanilla("Mine", 20000))
    choose(game, "Main")
    activate(game, machina)
    assert main.damage == 8000 and rest.damage == 4000 and mine.damage == 0


# ------------------------------------------------------------- 3-023C
def test_luca_boosts_palom_and_needs_an_active_rydia():
    game = new_game()
    luca = put(game, "3-023C")
    palom = put(game, "3-016H")
    assert game.power_of(palom) == 8000
    to_hand(game, "3-023C")
    cp(game, "Fire", 1)
    assert ability_action(game, luca) is None  # no Rydia
    rydia = put(game, "3-096R", entered_turn=game.state.turn)
    target = foe(game, power=20000)
    choose(game, "Foe")
    activate(game, luca)
    assert rydia.dull and target.damage == 10000 + 1000  # Palom on the field


# ------------------------------------------------------------- 3-024R
def test_rubicante_cost_reduction_needs_four_fire_backups():
    game = new_game()
    rubicante = card("3-024R")
    cp(game, "Fire", 3)
    assert game.card_payment_spec(rubicante, None, 0).required_total == 6
    cp(game, "Fire", 1)
    assert game.card_payment_spec(rubicante, None, 0).required_total == 4


def test_rubicante_blocked_trigger_and_inferno():
    game = new_game(attack_turn=True)
    put(game, "3-024R")
    blocker = foe(game, "Blocker", power=20000)
    other = foe(game, "Other", power=20000)
    choose(game, "Other")
    attack(game, 0)
    block(game, 0)
    assert other.damage == 5000
    assert blocker.damage == 9000
    game2 = new_game()
    rubi = put(game2, "3-024R")
    to_hand(game2, "3-024R")
    target = put(game2, vanilla("T", 20000), 1)
    choose(game2, "T")
    activate(game2, rubi)
    assert target.damage == 4000 and game2.power_of(rubi) == 11000


# ------------------------------------------------------------- 3-149S
def test_vivi_starter_both_abilities_put_vivi_in_break_zone():
    game = new_game()
    vivi = put(game, "3-149S")
    target = foe(game, power=20000)
    activate(game, vivi)
    assert target.damage == 5000
    assert vivi.card in game.state.players[0].break_zone
    vivi2 = put(game, "3-149S")
    cp(game, "Fire", 2)
    activate(game, vivi2, 2)
    assert target.damage == 13000
