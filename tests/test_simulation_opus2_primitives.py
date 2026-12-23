"""Shared engine primitives added for Opus II (issue #35), tested first.

Each primitive is exercised through the real ``Game`` with throwaway Lua
scripts or text-less Characters, independent of any Opus II card.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import (
    BLOCKED_ONLY_BY_COST_OR_LESS,
    CANNOT_BE_CHOSEN_BY_OPPONENT,
    CardEnteredField,
    LuaEffectContext,
    LuaTarget,
    TargetDeclaration,
    has_keyword,
    notify_chosen,
)
from crystalvision.simulation.engine.actions import Attack, Block, Pass, PaymentSpec
from crystalvision.simulation.engine.rules import _special_discard_matches
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Step
from tests.opus2_support import (
    card,
    new_game,
    perm,
    put,
    vanilla,
)


def ctx(game, source=None, controller=0, event=None, effect_kind=None):
    return LuaEffectContext(
        game,
        controller,
        source if source is not None else card("2-001H"),
        event,
        effect_kind=effect_kind,
    )


# ----------------------------------------------------------------------
# Damage replacement layer (Game.deal_damage)
# ----------------------------------------------------------------------
def test_deal_damage_returns_applied_amount_and_ignores_non_positive():
    game = new_game()
    (target,) = put(game, 1, vanilla("Big", power=9000))
    assert game.deal_damage(target, 0) == 0
    assert game.deal_damage(target, -1000) == 0
    assert game.deal_damage(target, 4000) == 4000
    assert target.damage == 4000


def test_halve_rounds_up_to_units_of_1000():
    # 2-024R Rosso: 5000 -> 3000, 1000 -> 1000 (rounded up), 4000 -> 2000.
    game = new_game()
    (rosso,) = put(game, 1, "2-024R")
    assert game.deal_damage(rosso, 1000) == 1000
    rosso.damage = 0
    assert game.deal_damage(rosso, 4000) == 2000
    rosso.damage = 0
    assert game.deal_damage(rosso, 5000) == 3000


def test_damage_received_zero_by_kind_filters_damage_source():
    # 2-126R Ghis: "abilities other than special abilities" only.
    game = new_game()
    (ghis,) = put(game, 1, "2-126R")
    assert game.deal_damage(ghis, 3000, kind="ability") == 0
    assert game.deal_damage(ghis, 3000, kind="special") == 3000
    assert game.deal_damage(ghis, 1000, kind="summon") == 1000
    assert game.deal_damage(ghis, 1000, kind="battle") == 1000
    assert game.deal_damage(ghis, 1000) == 1000  # unknown kind: no replacement


def test_damage_received_dealer_type_and_target_forwards():
    # 2-037R Jihl Nabaat: Forwards you control dealt damage by a Backup.
    game = new_game()
    jihl, mine = put(game, 0, "2-037R", vanilla("Mine", power=9000))
    (backup,) = put(game, 1, vanilla("Dealer", kind="Backup"))
    (enemy_forward,) = put(game, 1, vanilla("EnemyF", power=9000))
    assert game.deal_damage(mine, 3000, source=backup, kind="ability") == 0
    assert game.deal_damage(mine, 3000, source=enemy_forward, kind="ability") == 3000
    # The opponent's Forwards are not covered.
    (theirs,) = put(game, 1, vanilla("Theirs", power=9000))
    assert game.deal_damage(theirs, 2000, source=backup) == 2000


def test_damage_received_reduce_by_job_and_floor_at_zero():
    # 2-145L Warrior of Light reduces damage to [Job (Warrior of Light)].
    game = new_game()
    wol, luneth, other = put(game, 0, "2-145L", "2-022H", vanilla("NotWoL", power=9000))
    assert game.deal_damage(wol, 5000) == 3000
    assert game.deal_damage(luneth, 1000) == 0  # 1000 - 2000 floors at 0
    assert game.deal_damage(other, 5000) == 5000


def test_while_dull_rows_cover_dealing_and_receiving():
    # 2-124H Cagnazzo: damage it deals or is dealt while dull becomes 0.
    game = new_game()
    (cagnazzo,) = put(game, 0, "2-124H")
    (enemy,) = put(game, 1, vanilla("Enemy", power=9000))
    assert game.deal_damage(cagnazzo, 2000) == 2000  # active
    cagnazzo.damage = 0
    cagnazzo.dull = True
    assert game.deal_damage(cagnazzo, 2000) == 0
    assert game.deal_damage(enemy, 3000, source=cagnazzo) == 0
    cagnazzo.dull = False
    assert game.deal_damage(enemy, 3000, source=cagnazzo) == 3000


def test_damage_increase_turn_effect_covers_every_forward_and_stacks():
    game = new_game()
    mine, theirs = vanilla("Mine", power=9000), vanilla("Theirs", power=9000)
    (a,) = put(game, 0, mine)
    (b,) = put(game, 1, theirs)
    game.add_turn_effect(0, "damage_increase", {"amount": 1000}, None)
    assert game.deal_damage(a, 2000) == 3000
    assert game.deal_damage(b, 2000, kind="battle") == 3000
    game.add_turn_effect(1, "damage_increase", {"amount": 1000}, None)
    late = put(game, 1, vanilla("Late", power=9000))[0]  # entered afterwards
    assert game.deal_damage(late, 1000) == 3000
    # It ends with the turn.
    game._finish_end_turn()
    assert game.active_turn_effects("damage_increase") == []


def test_receiver_orders_replacements_for_the_least_damage():
    # Rosa Protect (below power -> 0) and Summoner (+1000) on a 7000 Forward:
    # Protect first gives 0 then +1000 = 1000 (GR batch 2, CR 11.12.5.7).
    game = new_game()
    (forward,) = put(game, 0, vanilla("Seven", power=7000))
    game.add_turn_effect(0, "prevent_damage_below_power", {}, None)
    game.add_turn_effect(1, "damage_increase", {"amount": 1000}, None)
    assert game.deal_damage(forward, 6500) == 1000
    forward.damage = 0
    # Damage not less than its power is not prevented.
    assert game.deal_damage(forward, 7000) == 8000


def test_prevent_below_power_turn_effect_only_covers_its_controller():
    game = new_game()
    (mine,) = put(game, 0, vanilla("Mine", power=7000))
    (theirs,) = put(game, 1, vanilla("Theirs", power=7000))
    game.add_turn_effect(0, "prevent_damage_below_power", {}, None)
    assert game.deal_damage(mine, 6000) == 0
    assert game.deal_damage(theirs, 6000) == 6000


def test_next_damage_reduction_is_used_once_this_turn():
    game = new_game()
    (forward,) = put(game, 0, vanilla("F", power=9000))
    LuaTarget(game, forward, 0).reduce_next_damage(1000)
    assert game.deal_damage(forward, 3000) == 2000
    assert game.deal_damage(forward, 3000) == 3000
    # A reduction from an earlier turn no longer applies.
    LuaTarget(game, forward, 0).reduce_next_damage(1000)
    game.state.turn += 1
    assert game.deal_damage(forward, 1000) == 1000


def test_damage_dealt_to_player_becomes_zero():
    # 2-088C Ba'Gamnan: its player damage becomes 0; Forward damage is kept.
    game = new_game()
    (bagamnan,) = put(game, 0, "2-088C")
    (enemy,) = put(game, 1, vanilla("Enemy", power=9000))
    assert game.damage_player(1, 1, source=bagamnan) == 0
    assert game.state.players[1].damage == 0
    assert game.deal_damage(enemy, 2000, source=bagamnan) == 2000


def test_effect_kind_follows_source_and_special():
    game = new_game()
    (forward,) = put(game, 0, vanilla("F"))
    assert ctx(game, source=card("2-002C")).effect_kind == "summon"
    assert ctx(game, source=forward).effect_kind == "ability"
    assert ctx(game, source=forward, effect_kind="special").effect_kind == "special"
    target = ctx(game, source=forward, effect_kind="special").source()
    assert target.effect_kind == "special"


# ----------------------------------------------------------------------
# Damage-zone rule (break_zone_at_damage) and EX Burst suppression
# ----------------------------------------------------------------------
def test_break_zone_at_damage_puts_without_breaking():
    game = new_game()
    (antiquity,) = put(game, 0, "2-074C")
    game.state.players[0].damage_zone = [card("1-105C")] * 5
    game._damage_zone_checks()
    assert antiquity in game.state.players[0].forwards
    game.damage_player(0, 1)
    assert antiquity not in game.state.players[0].forwards
    assert antiquity.card in game.state.players[0].break_zone


def test_suppress_ex_burst_damage_max_cost_only_covers_cheap_cards():
    game = new_game()
    (arborous,) = put(game, 0, "2-118C")
    cheap = card("2-002C")  # cost 2 EX Burst Summon
    dear = card("2-117R")  # cost 3 EX Burst Summon
    assert game._ex_burst_suppressed((arborous,), cheap)
    assert not game._ex_burst_suppressed((arborous,), dear)
    arborous.abilities_suppressed_turn = game.state.turn
    assert not game._ex_burst_suppressed((arborous,), cheap)


# ----------------------------------------------------------------------
# Blocks: obligations and restrictions
# ----------------------------------------------------------------------
def _to_block_step(game, attacker_index=0):
    game.state.phase = game.state.phase.__class__.ATTACK
    game.apply(Attack(attacker_index))
    while game.state.step != Step.BLOCKER_DECLARATION:
        game.apply(Pass(), player_index=game.decision_player)


def test_block_restriction_min_cost_applies_to_every_blocker():
    game = new_game()
    (attacker,) = put(game, 0, vanilla("Atk", cost=2))
    put(game, 1, "2-100H")  # Edea: Forwards of cost 5 or more cannot block
    big, small = put(game, 1, vanilla("Big", cost=5), vanilla("Small", cost=4))
    assert not game._is_block_legal(attacker, big)
    assert game._is_block_legal(attacker, small)


def test_blocked_only_by_cost_or_less_and_party_any_member():
    game = new_game()
    cheap, dear = put(game, 0, vanilla("Cheap", cost=2), vanilla("Dear", cost=5))
    (blocker,) = put(game, 1, vanilla("Blk", cost=4))
    for forward in (cheap, dear):
        LuaTarget(game, forward, 0).grant_keyword(BLOCKED_ONLY_BY_COST_OR_LESS)
    assert not game._is_block_legal(cheap, blocker)
    assert game._is_block_legal(dear, blocker)
    # A party is blockable when the blocker may block at least one member.
    game.state.party = [cheap, dear]
    assert game._is_block_legal(cheap, blocker)
    game.state.party = []


def test_cannot_block_party_flag():
    game = new_game()
    a, b = put(game, 0, vanilla("A"), vanilla("B"))
    (cagnazzo,) = put(game, 1, "2-124H")
    assert game._is_block_legal(a, cagnazzo)
    game.state.party = [a, b]
    assert not game._is_block_legal(a, cagnazzo)
    game.state.party = []


def test_must_block_removes_pass_while_a_compulsory_blocker_can_block():
    game = new_game()
    put(game, 0, vanilla("Atk", power=3000))
    put(game, 1, "2-129L", vanilla("Other", power=9000))
    _to_block_step(game)
    actions = game.legal_actions()
    assert not any(isinstance(action, Pass) for action in actions)
    assert all(
        isinstance(action, Block) and action.forward_index == 0 for action in actions
    )


def test_must_be_blocked_forces_some_block_but_any_blocker():
    game = new_game()
    put(game, 0, "2-088C")
    put(game, 1, vanilla("X", power=9000), vanilla("Y", power=9000))
    _to_block_step(game)
    actions = game.legal_actions()
    assert not any(isinstance(action, Pass) for action in actions)
    assert {action.forward_index for action in actions} == {0, 1}


def test_must_be_blocked_with_no_legal_blocker_allows_pass():
    game = new_game()
    put(game, 0, "2-088C")
    put(game, 1, vanilla("Dull", power=9000), dull=True)
    _to_block_step(game)
    assert any(isinstance(action, Pass) for action in game.legal_actions())


def test_must_attack_keeps_attack_phase_open_until_it_attacked():
    game = new_game()
    (reddas,) = put(game, 0, "2-072C")
    assert reddas in game._compulsory_attackers()
    reddas.dull = True  # cannot attack: no longer compulsory
    assert reddas not in game._compulsory_attackers()
    reddas.dull = False
    reddas.attacked_turn = game.state.turn
    assert reddas not in game._compulsory_attackers()


# ----------------------------------------------------------------------
# Keywords: loss, global loss, party grants, conditional and static grants
# ----------------------------------------------------------------------
def test_remove_keyword_until_end_of_turn_and_later_grant_wins():
    game = new_game()
    (chocobo,) = put(game, 0, "2-060C")  # printed First Strike
    turn = game.state.turn
    target = LuaTarget(game, chocobo, 0)
    target.remove_keyword("First Strike")
    assert not has_keyword(chocobo, "First Strike", turn, game)
    target.grant_keyword("First Strike")  # a later grant overrides the loss
    assert has_keyword(chocobo, "First Strike", turn, game)
    target.remove_keyword("First Strike")
    assert not has_keyword(chocobo, "First Strike", turn, game)
    assert has_keyword(chocobo, "First Strike", turn + 1, game)  # loss expired


def test_forwards_lose_keywords_blocks_printed_and_granted_on_every_forward():
    game = new_game()
    kain, theirs = put(game, 0, "2-103H"), put(game, 1, vanilla("T"))
    kain, theirs = kain[0], theirs[0]
    turn = game.state.turn
    assert has_keyword(kain, "Haste", turn, game)
    (edward,) = put(game, 1, "2-031C")
    assert not has_keyword(kain, "Haste", turn, game)
    LuaTarget(game, theirs, 1).grant_keyword("Haste")
    assert not has_keyword(theirs, "Haste", turn, game)
    # Only Haste, and only while Edward has his abilities.
    assert has_keyword(kain, "Haste", turn, game) is False
    edward.abilities_suppressed_turn = turn
    assert has_keyword(kain, "Haste", turn, game)
    assert has_keyword(theirs, "Haste", turn, game)


def test_party_grants_keyword_to_other_members_only_while_partied():
    game = new_game()
    chocobo, other = put(game, 0, "2-060C", vanilla("Partner"))
    turn = game.state.turn
    assert not has_keyword(other, "First Strike", turn, game)
    game.state.party = [chocobo, other]
    assert has_keyword(other, "First Strike", turn, game)
    chocobo.abilities_suppressed_turn = turn
    assert not has_keyword(other, "First Strike", turn, game)
    chocobo.abilities_suppressed_turn = None
    game.state.party = []
    assert not has_keyword(other, "First Strike", turn, game)


# ----------------------------------------------------------------------
# Power grants: counts, requirements, Card Name / Job any-of
# ----------------------------------------------------------------------
def test_power_grant_count_require_and_all_forwards():
    game = new_game()
    (phantom,) = put(game, 0, "2-004C")
    assert game.power_of(phantom) == 5000
    put(game, 1, vanilla("O1"), vanilla("O2"))
    assert game.power_of(phantom) == 7000  # opponent controls 2 Forwards
    (penelo,) = put(game, 1, "2-067R")
    sky = put(game, 1, vanilla("Pirate", job="Sky Pirate"))[0]
    # Not all of player 1's Forwards are (Sky) Pirates.
    assert game.power_of(sky) == 5000
    game.state.players[1].forwards = [sky]
    assert game.power_of(sky) == 6000


def test_power_grant_card_name_list_and_exclude_self():
    game = new_game()
    ormi, logos, leblanc = put(game, 0, "2-079R", "2-084R", "2-096H")
    assert game.power_of(ormi) == 5000 + 2000  # from Logos only
    assert game.power_of(logos) == 7000 + 2000  # from Ormi only
    assert game.power_of(leblanc) == 8000 + 4000  # both


# ----------------------------------------------------------------------
# Costs: named Character costs, alternative Special discard, reductions
# ----------------------------------------------------------------------
def test_special_discard_alt_accepts_the_alternative_card():
    spec = PaymentSpec(
        0, special_discard_name="Rydia", special_discard_alt=("Summon", "Earth")
    )
    assert _special_discard_matches(spec, card("2-094H"))
    assert _special_discard_matches(spec, card("2-087R"))  # Earth Summon
    assert not _special_discard_matches(spec, card("2-002C"))  # Fire Summon
    assert not _special_discard_matches(spec, card("2-096H"))  # Earth Forward
    plain = replace(spec, special_discard_alt=None)
    assert not _special_discard_matches(plain, card("2-087R"))


def test_character_cost_reduction_and_floor():
    game = new_game()
    put(game, 0, "2-141H")  # Refia
    unit = vanilla("Unit", cost=3)
    one = vanilla("One", cost=1)
    other_job = vanilla("Other", cost=3, job="Knight")
    assert game.card_payment_spec(unit, 0, 0).required_total == 2
    assert game.card_payment_spec(one, 0, 0).required_total == 1  # floor 1
    assert game.card_payment_spec(other_job, 0, 0).required_total == 3
    backup = vanilla("UnitB", cost=3, kind="Backup")
    assert game.card_payment_spec(backup, 0, 0).required_total == 3  # Forwards only


# ----------------------------------------------------------------------
# Choice primitives: modes, options, named Jobs, "when chosen" observers
# ----------------------------------------------------------------------
def test_select_mode_records_and_replays_declared_mode():
    game = new_game()
    calls = []
    game.mode_selector = lambda _g, _c, _s, labels: (calls.append(list(labels)), 1)[1]
    declaration = TargetDeclaration()
    declaration.recording = True
    recording = LuaEffectContext(game, 0, card("2-049H"), declaration=declaration)
    assert recording.select_mode(["a", "b", "c"]) == 2
    declaration.recording = False
    declaration.rewind()
    replay = LuaEffectContext(game, 0, card("2-049H"), declaration=declaration)
    assert replay.select_mode(["a", "b", "c"]) == 2
    assert calls == [["a", "b", "c"]]  # not asked again on resolution


def test_select_mode_offers_only_available_modes():
    game = new_game()
    seen = []
    game.mode_selector = lambda _g, _c, _s, labels: (seen.append(list(labels)), 1)[1]
    assert ctx(game).select_mode(["a", "b", "c"], [True, False, True]) == 3
    assert seen == [["a", "c"]]
    assert ctx(game).select_mode(["a", "b"], [False, False]) == 0
    game.mode_selector = lambda *_args: 5
    with pytest.raises(ValueError):
        ctx(game).select_mode(["a", "b"])


def test_choose_option_and_name_job_defaults_and_selector():
    game = new_game()
    assert ctx(game).choose_option(["x", "y"]) == 1
    game.mode_selector = lambda *_args: 1
    assert ctx(game).choose_option(["x", "y"]) == 2
    assert ctx(game).name_job()  # default: first Job in the database
    game.job_selector = lambda _g, _c, _s, jobs: (
        "Moogle" if "Moogle" in jobs else jobs[0]
    )
    assert ctx(game).name_job() == "Moogle"


def test_notify_chosen_fires_self_and_observer_handlers():
    game = new_game()
    ashe, rosa, mine = put(game, 0, "2-121H", "2-143R", vanilla("Mine", power=4000))
    hand = game.state.players[0].hand
    before = len(hand)
    # Opponent's Summon chooses Ashe: her own +3000 trigger, and Rosa's
    # observer draws (the chooser used a Summon).
    notify_chosen(game, ashe, 1, card("2-002C"))
    assert game.power_of(ashe) == 7000 + 3000
    assert len(hand) == before + 1
    # The same player's own choice triggers neither.
    notify_chosen(game, ashe, 0, card("2-002C"))
    assert game.power_of(ashe) == 10000
    assert len(hand) == before + 1
    # An opponent's ability (not a Summon): Rosa does not draw.
    notify_chosen(game, mine, 1, perm(vanilla("Src")))
    assert len(hand) == before + 1


def test_on_chosen_triggers_for_either_players_summon():
    game = new_game()
    (bergan,) = put(game, 0, "2-017R")
    notify_chosen(game, bergan, 0, card("2-002C"))  # own Summon
    assert bergan.card in game.state.players[0].break_zone
    (bergan2,) = put(game, 0, "2-017R")
    notify_chosen(game, bergan2, 1, perm(vanilla("Src")))  # an ability
    assert bergan2 in game.state.players[0].forwards


def test_entered_from_reports_the_zone():
    game = new_game()
    seen = {}
    event = CardEnteredField(0, perm(vanilla("E")), controller=0, from_zone="deck")
    seen["deck"] = ctx(game, event=event).entered_from()
    assert seen == {"deck": "deck"}
    assert ctx(game).entered_from() is None


def test_global_enter_watches_only_its_controllers_kind():
    game = new_game()
    (balthier,) = put(game, 0, "2-065L", dull=True)
    game.deploy_card(game.state.players[1], vanilla("TheirB", kind="Backup"))
    assert balthier.dull
    game.deploy_card(game.state.players[0], vanilla("MyF"))
    assert balthier.dull
    game.deploy_card(game.state.players[0], vanilla("MyB", kind="Backup"))
    assert not balthier.dull


def test_second_trigger_handler_is_its_own_trigger():
    registry = get_registry()
    assert registry.handler("2-078R", "attack") is not None
    assert registry.handler("2-078R", "attack_2") is not None
    assert registry.handler("2-078R", "block_2") is not None


def test_kain_power_doubles_from_next_main_phase_one_layered():
    game = new_game()
    (kain,) = put(game, 0, "2-103H")
    LuaTarget(game, kain, 0).double_power_next_turn()
    assert kain.power_double_turn == game.state.turn + 2
    assert game.power_of(kain) == 5000
    assert CANNOT_BE_CHOSEN_BY_OPPONENT  # constant exported for scripts
