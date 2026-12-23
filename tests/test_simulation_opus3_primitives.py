"""Opus III (issue #36): shared engine primitives, tested as primitives first.

Each primitive is exercised through the engine API (payment specs, the block
and attack rules, the priority loop, the Lua effect context) with synthetic
vanilla cards where possible; the card files test each printed clause.
Rulings: Game Research (CR v3.3), summarised in the PR.
"""

from __future__ import annotations

import pytest

from crystalvision.simulation.engine.abilities import (
    LuaEffectContext,
    TargetDeclaration,
    condition_met,
    count_matching,
    has_keyword,
)
from crystalvision.simulation.engine.actions import (
    Attack,
    EndTurn,
    Pass,
    Payment,
    PaymentSpec,
)
from crystalvision.simulation.engine.rules import IllegalAction

from .opus3_support import (
    Phase,
    Step,
    activate,
    attack,
    block,
    card,
    choose,
    cp,
    enter,
    new_game,
    pass_until,
    pick_card,
    play,
    put,
    settle,
    to_hand,
    vanilla,
)


def ctx_for(game, source, controller=0, event=None):
    return LuaEffectContext(game, controller, source, event)


# ---------------------------------------------------------------- field costs
def test_sacrifice_forward_spec_offers_each_forward_and_pays_it():
    game = new_game()
    a = put(game, vanilla("A", 4000))
    b = put(game, vanilla("B", 6000))
    spec = PaymentSpec(0, sacrifice_forward=True)
    options = game.payment_options_for_spec(spec, player_index=0)
    assert {option.sacrifice_forward for option in options} == {0, 1}
    assert not game._can_pay_spec(spec, Payment(), 0)  # the cost is required
    game.pay_ability(Payment(sacrifice_forward=1), player_index=0)
    me = game.state.players[0]
    assert me.forwards == [a] and b.card in me.break_zone


def test_sacrifice_forward_spec_without_forwards_has_no_payment():
    game = new_game()
    put(game, vanilla("Bk", card_type="Backup"))
    spec = PaymentSpec(0, sacrifice_forward=True)
    assert game.payment_options_for_spec(spec, player_index=0) == []


def test_dull_character_spec_only_offers_active_named_characters():
    game = new_game()
    rydia_backup = put(game, vanilla("Rydia", card_type="Backup", name="Rydia"))
    put(game, vanilla("Rydia2", name="Rydia"), dull=True)  # dull: not offered
    put(game, vanilla("Other", card_type="Backup"))
    spec = PaymentSpec(0, dull_character_name="Rydia")
    options = game.payment_options_for_spec(spec, player_index=0)
    assert [option.dull_character for option in options] == [("backups", 0)]
    game.pay_ability(options[0], player_index=0)
    assert rydia_backup.dull


def test_dull_character_backup_cannot_also_produce_cp():
    game = new_game()
    put(game, vanilla("Rydia", card_type="Backup", element="Fire", name="Rydia"))
    spec = PaymentSpec(1, ("Fire",), dull_character_name="Rydia")
    # The only Fire source is Rydia herself: she cannot pay both costs.
    assert game.payment_options_for_spec(spec, player_index=0) == []
    both = Payment(
        backups=(0,),
        backup_elements=("Fire",),
        spent_cp=("Fire",),
        dull_character=("backups", 0),
    )
    assert not game._can_pay_spec(spec, both, 0)


def test_dull_character_may_be_a_character_that_entered_this_turn():
    # Game Research: only the source's own dull icon needs start-of-turn
    # control (CR 11.7.2.2-3).
    game = new_game()
    put(game, vanilla("Rydia", name="Rydia"), entered_turn=game.state.turn)
    spec = PaymentSpec(0, dull_character_name="Rydia")
    assert game.payment_options_for_spec(spec, player_index=0)


def test_named_discard_cost_only_accepts_that_card_name():
    game = new_game()
    to_hand(game, "3-102R")  # Odin
    to_hand(game, vanilla("Junk"))
    spec = PaymentSpec(0, discard_cost=True, discard_cost_name="Odin")
    options = game.payment_options_for_spec(spec, player_index=0)
    assert [option.cost_discard for option in options] == [0]
    assert not game._can_pay_spec(spec, Payment(cost_discard=1), 0)


def test_excluded_sacrifice_never_offers_that_backup():
    game = new_game()
    put(game, vanilla("Src", card_type="Backup"))
    put(game, vanilla("Other", card_type="Backup"))
    spec = PaymentSpec(0, sacrifice_backup=True, excluded_sacrifice=0)
    options = game.payment_options_for_spec(spec, player_index=0)
    assert [option.sacrifice_backup for option in options] == [1]
    assert not game._can_pay_spec(spec, Payment(sacrifice_backup=0), 0)


# ------------------------------------------------------- party block (union)
def party_game(*members):
    game = new_game(attack_turn=True)
    for member in members:
        put(game, member)
    return game


def test_party_blockable_if_blocker_can_block_any_member_cr_15_1_1_9_6():
    # CR 15.1.1.9.6 example: "cannot be blocked by cost 3+" and "cannot be
    # blocked by cost 4+" in one party: a cost 3 or less Forward can block.
    game = party_game(
        card("3-060R"), vanilla("Cadet", job="Class Zero Cadet", element="Wind")
    )
    put(game, "3-057R")  # Seven: cadets cannot be blocked by cost 4+
    small = put(game, vanilla("Small", cost=3), player=1)
    large = put(game, vanilla("Large", cost=4), player=1)
    attack(game, 0, 1)
    legal = {
        action.forward_index
        for action in game.legal_actions()
        if type(action).__name__ == "Block"
    }
    assert game.state.players[1].forwards.index(small) in legal
    assert game.state.players[1].forwards.index(large) not in legal


def test_party_with_one_unrestricted_member_is_blockable_by_anything():
    game = party_game(card("3-060R"), vanilla("Plain", element="Wind"))
    put(game, vanilla("Big", cost=6), player=1)
    attack(game, 0, 1)
    assert any(type(a).__name__ == "Block" for a in game.legal_actions())


def test_solo_attacker_restriction_still_applies():
    game = party_game(card("3-060R"))
    put(game, vanilla("Big", cost=3), player=1)
    attack(game, 0)
    assert not any(type(a).__name__ == "Block" for a in game.legal_actions())


# --------------------------------------------------- lost abilities, printed
def test_printed_cannot_block_is_lost_with_abilities():
    game = new_game(attack_turn=True)
    put(game, vanilla("Atk"))
    jack = put(game, "3-111H", player=1)
    assert not game._is_block_legal(game.state.players[0].forwards[0], jack)
    jack.abilities_suppressed_turn = game.state.turn
    assert game._is_block_legal(game.state.players[0].forwards[0], jack)


# ------------------------------------------------------------- must attack
def berserker_game():
    game = new_game(attack_turn=True)
    put(game, "3-091C")
    put(game, vanilla("Mate", element="Earth"))
    return game


def test_must_attack_blocks_ending_the_attack_phase():
    game = berserker_game()
    game.apply(EndTurn())
    # The Attack Phase cannot end: the turn player is sent to declare.
    assert game.state.phase is Phase.ATTACK
    assert game.state.step is Step.ATTACK_DECLARATION
    assert Pass() not in game.legal_actions()
    with pytest.raises(IllegalAction):
        game.apply(Pass())
    game.apply(Attack(1))  # another attack first is allowed
    block(game)
    assert Pass() not in game.legal_actions()
    game.apply(Attack(0))
    block(game)
    assert Pass() in game.legal_actions()
    game.apply(Pass())
    assert game.state.phase is Phase.MAIN_2


def test_must_attack_only_if_possible():
    game = berserker_game()
    game.state.players[0].forwards[0].dull = True
    game.apply(EndTurn())
    assert game.state.phase is not Phase.ATTACK or game.state.step is None


def test_must_attack_lost_with_abilities():
    game = berserker_game()
    game.state.players[0].forwards[0].abilities_suppressed_turn = game.state.turn
    assert not game._compulsory_attackers()


def test_cannot_party_member_is_never_offered_in_a_party():
    game = berserker_game()
    parties = game._party_attack_actions()
    assert all(0 not in party.forward_indices for party in parties)
    from crystalvision.simulation.engine.actions import PartyAttack

    with pytest.raises(IllegalAction):
        game.apply(PartyAttack((0, 1)))


# ----------------------------------------------------- conditional 2 attacks
def test_scripted_attack_limit_follows_its_condition_live():
    game = new_game(attack_turn=True)
    bartz = put(game, "3-065L")
    for index, job in enumerate(("Knight", "Monk", "Thief", "Dragoon")):
        put(game, vanilla(f"J{index}", job=job, element="Wind"))
    assert game._scripted_attack_limit(bartz) == 2
    game.state.players[0].forwards.pop()  # 4 Jobs now
    assert game._scripted_attack_limit(bartz) == 1


# ---------------------------------------------------------- state triggers
def test_state_trigger_goes_on_the_stack_once_and_rechecks_on_resolution():
    game = new_game()
    gogo = put(game, "3-142H")
    # The opponent can respond (an Ice Summon and CP), so priority stops.
    cp(game, "Ice", 2, player=1)
    to_hand(game, "3-032R", player=1)
    game.apply(EndTurn())  # priority is settled: the condition holds
    triggers = [item for item in game.state.stack if item.source is gogo]
    assert len(triggers) == 1 and gogo.state_trigger_pending
    # The opponent gets a Forward before it resolves: it does nothing.
    put(game, vanilla("Late"), player=1)
    settle(game)
    assert gogo in game.state.players[0].forwards
    assert not gogo.state_trigger_pending


def test_state_trigger_resolves_when_condition_still_holds():
    game = new_game()
    gogo = put(game, "3-142H")
    game.apply(EndTurn())
    settle(game)
    assert gogo not in game.state.players[0].forwards
    assert gogo.card in game.state.players[0].break_zone


def test_state_trigger_does_not_trigger_without_abilities():
    game = new_game()
    gogo = put(game, "3-142H")
    gogo.abilities_suppressed_turn = game.state.turn
    game._check_state_triggers()
    assert not game.state.stack


# --------------------------------------------------- Ice-Backup-only casting
def test_cast_cp_from_ice_backups_only_and_no_discards():
    game = new_game()
    put(game, vanilla("IceA", card_type="Backup", element="Ice"))
    put(game, vanilla("IceWind", card_type="Backup", element=("Ice", "Wind")))
    put(game, vanilla("Fire", card_type="Backup", element="Fire"))
    to_hand(game, vanilla("Discardable", element="Ice"))
    nimbus = to_hand(game, "3-046H")
    spec = game.card_payment_spec(nimbus, 1, 0)
    assert spec.cp_backup_element == "Ice"
    assert game.payment_options_for_spec(spec, player_index=0) == []  # only 2 Ice
    put(game, vanilla("IceB", card_type="Backup", element="Ice"))
    options = game.payment_options_for_spec(spec, player_index=0)
    assert options
    for option in options:
        assert not option.discards
        assert 2 not in option.backups  # the Fire Backup never pays
    # The Ice/Wind Backup may pay with Wind CP (any declared Element).
    wind = Payment(
        backups=(0, 1, 3),
        backup_elements=("Ice", "Wind", "Ice"),
        spent_cp=("Ice", "Wind", "Ice"),
    )
    assert game._can_pay_spec(spec, wind, 0)


def test_any_element_non_ice_backup_cannot_pay_ice_backup_only_cost():
    game = new_game()
    cp(game, "Ice", 2)
    put(game, vanilla("Rainbow", card_type="Backup", element="Fire"))
    nimbus = to_hand(game, "3-046H")
    spec = game.card_payment_spec(nimbus, 0, 0)
    payment = Payment(
        backups=(0, 1, 2),
        backup_elements=("Ice", "Ice", "Fire"),
        spent_cp=("Ice", "Ice", "Fire"),
    )
    assert not game._can_pay_spec(spec, payment, 0)


def test_no_effect_play_from_hand_excludes_the_card():
    game = new_game()
    to_hand(game, "3-046H")
    ctx = ctx_for(game, put(game, vanilla("Src")))
    assert ctx._hand_play_candidates(kind="Forward") == []
    assert ctx.play_from_hand_spec({"kind": "Forward"}) is None


# ------------------------------------------------------- damage modifiers
def test_signed_damage_fold_palom_after_reduction():
    # Game Research / CR 4.3: signed running value, clamped when applied.
    game = new_game()
    put(game, "3-016H", player=1)  # Palom: +1000 to any Forward
    knight = put(game, "3-048C")  # Mystic Knight: -5000 from effects
    assert game.deal_damage(knight, 4000, kind="ability") == 0  # -1000+1000
    assert game.deal_damage(knight, 6000, kind="ability") == 2000
    assert game.deal_damage(knight, 1000, kind="battle") == 2000  # battle


def test_turn_scoped_damage_modifiers():
    game = new_game()
    garland = put(game, "3-004H")  # -2000 during its controller's turn
    cagnazzo = put(game, "3-130R", player=1)  # -4000 during opponent's turn
    assert game.deal_damage(garland, 5000) == 3000
    assert game.deal_damage(cagnazzo, 5000) == 1000
    game.state.turn_player = 1
    assert game.deal_damage(garland, 1000) == 1000
    assert game.deal_damage(cagnazzo, 3000) == 3000


def test_party_scoped_damage_modifier_white_mage():
    game = new_game(attack_turn=True)
    put(game, "3-136C")
    mate = put(game, vanilla("Mate", element="Water"))
    loner = put(game, vanilla("Loner", element="Water"))
    game.state.party = [game.state.players[0].forwards[0], mate]
    assert game.deal_damage(mate, 5000) == 2000
    assert game.deal_damage(loner, 5000) == 5000


# --------------------------------------------- declared modes and snapshots
def test_select_mode_is_declared_when_put_on_the_stack():
    game = new_game()
    calls = []

    def option(game_, player, _source, labels):
        calls.append((player, len(game_.state.stack), labels[0]))
        return 0  # "Draw 1 card."

    game.mode_selector = option
    cp(game, "Wind", 3)  # a Light card may be paid with any CP
    hand_before = len(game.state.players[0].hand)
    play(game, "3-154S", resolve=False)
    # The mode is asked while the trigger is placed (CR 11.8.10).
    assert [call[2] for call in calls] == ["Draw 1 card."]
    settle(game)
    assert len(calls) == 1  # resolution replayed it
    assert len(game.state.players[0].hand) == hand_before + 1


def test_snapshot_all_matching_skips_characters_that_entered_later():
    game = new_game()
    exdeath = put(game, "3-100L")
    early = put(game, vanilla("Early", job="Knight"), player=1)
    declaration = TargetDeclaration()
    declaration.recording = True
    ctx = LuaEffectContext(game, 0, exdeath, None, 0, declaration)
    assert len(ctx.all_matching({"scope": "opponent", "snapshot": True})) == 1
    declaration.recording = False
    late = put(game, vanilla("Late", job="Knight"), player=1)
    declaration.rewind()
    replay = LuaEffectContext(game, 0, exdeath, None, 0, declaration)
    got = [
        t.permanent
        for t in replay.all_matching({"scope": "opponent", "snapshot": True}).values()
    ]
    assert got == [early] and late not in got


def test_slots_keep_amount_order_when_a_declared_target_is_gone():
    game = new_game()
    palom = put(game, "3-016H")
    cp(game, "Fire", 3)
    to_hand(game, "3-016H")  # the Special discard
    first = put(game, vanilla("First", 9000), player=1)
    second = put(game, vanilla("Second", 9000), player=1)
    choose(game, "First", "Second")
    activate(game, palom, resolve=False)
    # In response the first target (6000) leaves the field.
    game.state.players[1].forwards.remove(first)
    settle(game)
    assert second.damage == 4000 + 1000  # its 4000 slot, plus Palom's +1000


def test_select_number_offers_zero_to_one_past_highest_cost():
    game = new_game()
    put(game, vanilla("C5", cost=5))
    seen = []
    game.mode_selector = lambda _g, _p, _s, labels: seen.append(labels) or 2
    ctx = ctx_for(game, card("3-112H"))
    assert ctx.select_number("mine") == 2
    assert list(seen[0]) == [str(n) for n in range(7)]


# ------------------------------------------------------ zone card helpers
def test_reveal_hand_select_discard_and_empty_hand():
    game = new_game()
    source = put(game, vanilla("Src"))
    to_hand(game, vanilla("Keep"), player=1)
    target = to_hand(game, vanilla("Lose"), player=1)
    game.search_choice_selector = pick_card("Lose")
    ctx = ctx_for(game, source)
    assert ctx.reveal_hand_select_discard("opponent") is target
    them = game.state.players[1]
    assert [c.name for c in them.hand] == ["Keep"] and target in them.break_zone
    them.hand.clear()
    assert ctx.reveal_hand_select_discard("opponent") is None


def test_cards_lists_every_match_without_a_choice():
    game = new_game()
    game.state.players[0].break_zone.extend([vanilla("A"), card("3-102R")])
    game.state.players[1].break_zone.append(vanilla("B"))
    ctx = ctx_for(game, put(game, vanilla("Src")))
    assert len(ctx.cards({"scope": "all"})) == 3
    assert len(ctx.cards({"kind": "Summon"})) == 1


def test_in_break_zone_and_same_as():
    game = new_game()
    source = put(game, vanilla("Src"))
    foe = put(game, vanilla("Foe"), player=1)
    ctx = ctx_for(game, source)
    target = ctx._wrap_target(foe)
    assert not target.in_break_zone()
    assert target.same_as(ctx._wrap_target(foe))
    assert not target.same_as(ctx._wrap_target(source))
    assert target.destroy() and target.in_break_zone()


# ------------------------------------------------- conditions and counting
def test_count_matching_zones_and_distinct():
    game = new_game()
    put(game, vanilla("F1", element="Fire", card_type="Backup"))
    put(game, vanilla("F2", element="Fire", card_type="Backup"))
    put(game, vanilla("W1", element="Water", card_type="Backup"))
    to_hand(game, vanilla("H1"), player=1)
    assert count_matching(game, 0, None, {"kind": "Backup", "scope": "mine"}) == 3
    assert (
        count_matching(
            game, 0, None, {"kind": "Backup", "scope": "mine", "distinct": "element"}
        )
        == 2
    )
    assert count_matching(game, 0, None, {"zone": "hand", "scope": "opponent"}) == 1
    assert condition_met(game, 0, None, {"zone": "hand", "scope": "opponent", "max": 1})
    assert not condition_met(game, 0, None, {"turn": "opponent"})


def test_min_source_jobs_condition_uses_current_jobs():
    game = new_game()
    bartz = put(game, "3-065L")
    put(game, vanilla("K", job="Knight"))
    assert condition_met(game, 0, bartz, {"min_source_jobs": 2})
    assert not condition_met(game, 0, bartz, {"min_source_jobs": 3})
    bartz.temporary_keywords["Loses Jobs"] = game.state.turn
    assert game.jobs_of(bartz) == frozenset()


def test_remove_keyword_beats_printed_and_granted():
    game = new_game()
    freya = put(game, "3-114C")
    ctx = ctx_for(game, put(game, vanilla("Src")))
    target = ctx._wrap_target(freya)
    assert has_keyword(freya, "First Strike", game.state.turn, game)
    target.remove_keyword("First Strike")
    assert not has_keyword(freya, "First Strike", game.state.turn, game)
    target.grant_keyword("First Strike")  # a later grant restores it
    assert has_keyword(freya, "First Strike", game.state.turn, game)


def test_cannot_be_chosen_by_opponent_and_by_summons_keywords():
    game = new_game()
    mine = put(game, vanilla("Mine"))
    mine.temporary_keywords["Cannot Be Chosen By Opponent"] = game.state.turn
    summon = card("3-032R")
    assert game.is_protected_from(mine, "choose", summon, 1)
    assert not game.is_protected_from(mine, "choose", summon, 0)
    other = put(game, vanilla("Other"))
    other.temporary_keywords["Cannot Be Chosen By Summons"] = game.state.turn
    assert game.is_protected_from(other, "choose", summon, 0)
    assert not game.is_protected_from(other, "choose", mine, 1)


def test_unselectable_by_backup_rows_and_active_dull_rows():
    game = new_game()
    put(game, "3-050L")  # Aerith: Forwards cannot be chosen by opp Backups
    mine = put(game, vanilla("Mine"))
    their_backup = put(game, vanilla("TB", card_type="Backup"), player=1)
    their_forward = put(game, vanilla("TF"), player=1)
    assert game.is_protected_from(mine, "choose", their_backup, 1)
    assert not game.is_protected_from(mine, "choose", their_forward, 1)
    trey = put(game, "3-064H")
    assert game.is_protected_from(trey, "choose", their_forward, 1)
    assert not game.is_protected_from(trey, "choose", card("3-032R"), 1)
    trey.dull = True
    assert not game.is_protected_from(trey, "choose", their_forward, 1)
    assert game.is_protected_from(trey, "choose", card("3-032R"), 1)


def test_active_phase_skip_and_no_active_phase_activate():
    game = new_game()
    jack = put(game, "3-111H", dull=True)
    jack.skip_next_activation = True
    ghido = put(game, "3-131H", dull=True)
    plain = put(game, vanilla("Plain"), dull=True)
    game.apply(EndTurn())
    pass_until(game, lambda: game.state.turn_player == 1)
    game.apply(EndTurn(), player_index=1)
    pass_until(game, lambda: game.state.turn_player == 0)
    assert jack.dull and not jack.skip_next_activation
    assert ghido.dull and not plain.dull
    game.apply(EndTurn())
    pass_until(game, lambda: game.state.turn_player == 1)
    game.apply(EndTurn(), player_index=1)
    pass_until(game, lambda: game.state.turn_player == 0)
    assert not jack.dull  # only the next Active Phase was skipped
    assert ghido.dull


def test_summon_cast_scope_and_character_enter_filter():
    game = new_game()
    garnet = put(game, "3-129L")
    game.ability_resolver.collect(
        game,
        __import__(
            "crystalvision.simulation.engine.abilities", fromlist=["SummonCast"]
        ).SummonCast(1, card("3-032R")),
    )
    assert not game.ability_resolver.stack  # an opponent's Summon: no trigger
    ceodore = put(game, "3-138H")
    enter(game, vanilla("Fire", element="Fire"))
    assert game.power_of(ceodore) == ceodore.card.power
    assert garnet  # still on the field
