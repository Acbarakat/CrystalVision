"""Opus I damage replacement / damage tracking / delayed effects (issue #34).

Cards: 1-005R Warrior of Light, 1-047R Terra, 1-018L Bahamut, 1-072R and
1-073C Cid Highwind, 1-104H Kefka. Every printed clause is exercised through
the real engine (``Game`` + Lua registry); primitives are tested first.
"""

from dataclasses import replace

from crystalvision.simulation.engine.abilities import (
    DAMAGE_MULTIPLIER,
    REMOVE_INSTEAD_OF_BREAK_ZONE,
    ActivateAbility,
    LuaTarget,
    run_lua_effect,
)
from crystalvision.simulation.engine.actions import Attack, Block, PartyAttack
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import (
    DamageReplacement,
    get_registry,
)
from crystalvision.simulation.engine.state import Permanent, Phase

CARDS = load_card_database()

WOL = "1-005R"  # Fire Forward, cost 2, 5000
TERRA = "1-047R"  # Ice Forward, cost 4, 7000
TERRA_OTHER = "1-046H"  # also named Terra (Special Ability discard)
BAHAMUT = "1-018L"  # Fire Summon
CID_R = "1-072R"  # Wind Forward, cost 4, 8000
CID_C = "1-073C"  # Wind Forward, cost 2, 5000
KEFKA = "1-104H"  # Earth Backup
BLACK_BELT = "1-099C"  # vanilla Earth Forward, cost 4, 8000
ICE_KNIGHT = "1-050C"  # vanilla Ice Forward, cost 3, 7000
SQUIRE = "1-025C"  # vanilla Fire Forward, cost 2, 5000
SQUIRE_SMALL = "1-026C"  # vanilla Fire Forward, cost 1, 3000
ICE_BACKUP = "1-040C"  # vanilla Ice Backup
FILLER = "1-105C"


def _game(deck_size: int = 30) -> Game:
    filler = CARDS.get(FILLER)
    game = Game(
        [[filler] * deck_size, [filler] * deck_size],
        seed=2,
        rules=GameRules(starting_hand=0),
    )
    game.state.turn_player = 0
    return game


def _perm(code: str, **kwargs) -> Permanent:
    kwargs.setdefault("entered_turn", 0)
    return Permanent(CARDS.get(code), **kwargs)


def _first(_game, _player, _source, refs):
    return refs[0]


def _activation(game: Game, code: str, suffix: str = "lua-activated"):
    return next(
        (
            action
            for action in game.legal_actions()
            if isinstance(action, ActivateAbility)
            and action.ability_id == f"{code}:{suffix}"
        ),
        None,
    )


# ----------------------------------------------------------------------
# Primitives
# ----------------------------------------------------------------------
def test_damage_replacement_script_field_is_parsed():
    registry = get_registry()

    assert registry.get(WOL).damage_replacements == (
        DamageReplacement(multiplier=2, min_cost=4),
    )
    assert registry.get(BLACK_BELT) is None or not (
        registry.get(BLACK_BELT).damage_replacements
    )
    assert "damaged_forward_break_zone" in registry.get(CID_R).handlers
    assert "damaged_forward_break_zone" in registry.get(CID_C).handlers


def test_deal_damage_doubles_only_for_a_dealer_with_a_replacement():
    game = _game()
    wol = _perm(WOL)
    big = _perm(BLACK_BELT)
    game.state.players[0].forwards = [wol]
    game.state.players[1].forwards = [big]

    assert game.deal_damage(big, 1000, source=wol) == 2000
    assert game.deal_damage(big, 1000) == 1000  # no dealer (e.g. a Summon)
    assert game.deal_damage(big, 1000, source=CARDS.get(BAHAMUT)) == 1000
    assert big.damage == 4000


def test_granted_damage_multiplier_respects_cost_floor_and_expiry():
    game = _game()
    dealer = _perm(SQUIRE)
    small = _perm(SQUIRE_SMALL)
    big = _perm(BLACK_BELT)
    game.state.players[0].forwards = [dealer]
    game.state.players[1].forwards = [small, big]

    LuaTarget(game, dealer, 0).grant_damage_multiplier(2, 4)
    assert game.deal_damage(small, 1000, source=dealer) == 1000
    assert game.deal_damage(big, 1000, source=dealer) == 2000

    game._end_turn()
    assert dealer.damage_multipliers == []
    assert game.deal_damage(big, 1000, source=dealer) == 1000


def test_damage_replacement_needs_dealer_on_field_with_abilities():
    game = _game()
    wol = _perm(WOL)
    big = _perm(BLACK_BELT)
    game.state.players[1].forwards = [big]

    # Off the field: the printed replacement no longer exists.
    assert game.deal_damage(big, 1000, source=wol) == 1000
    game.state.players[0].forwards = [wol]
    wol.abilities_suppressed_turn = game.state.turn
    assert game.deal_damage(big, 1000, source=wol) == 1000
    wol.abilities_suppressed_turn = None
    assert game.deal_damage(big, 1000, source=wol) == 2000


def test_receiving_side_zero_replacements_are_applied_before_doubling():
    # CR 11.12.5.7: the damaged card's controller orders the replacements.
    game = _game()
    wol = _perm(WOL)
    big = _perm(BLACK_BELT)
    game.state.players[0].forwards = [wol]
    game.state.players[1].forwards = [big]
    game.state.players[1].backups = [_perm("1-171H")]  # Minwu

    # 5000 < 8000 power: Minwu zeroes it; doubling first would give 10000.
    assert game.deal_damage(big, 5000, source=wol) == 0
    LuaTarget(game, big, 1).prevent_next_damage()
    assert game.deal_damage(big, 8000, source=wol) == 0
    assert game.deal_damage(big, 8000, source=wol) == 16000


def test_damaged_by_records_only_damage_a_forward_actually_took():
    game = _game()
    cid = _perm(CID_C)
    target = _perm(BLACK_BELT)
    game.state.players[0].forwards = [cid]
    game.state.players[1].forwards = [target]
    LuaTarget(game, target, 1).prevent_next_damage()

    game.deal_damage(target, 1000, source=cid)
    assert target.damaged_by == []
    game.deal_damage(target, 1000, source=cid)
    assert target.damaged_by == [(game.state.turn, cid)]

    game._end_turn()
    assert target.damaged_by == []


def test_applied_effects_list_damage_multiplier_and_removal_replacement():
    game = _game()
    dealer = _perm(SQUIRE)
    target = _perm(BLACK_BELT)
    game.state.players[0].forwards = [dealer]
    game.state.players[1].forwards = [target]
    source = _perm(TERRA)

    grant = LuaTarget(game, dealer, 0)
    grant.source = source
    grant.grant_damage_multiplier(2)
    mark = LuaTarget(game, target, 0)
    mark.source = CARDS.get(BAHAMUT)
    mark.remove_instead_of_break_zone()

    rows = {
        effect.value: effect
        for permanent in (dealer, target)
        for effect in game.applied_effects(permanent)
        if effect.kind == "other"
    }
    assert rows["Doubles damage it deals to Forwards"].source_code == TERRA
    assert rows[REMOVE_INSTEAD_OF_BREAK_ZONE].source_code == BAHAMUT
    assert DAMAGE_MULTIPLIER != REMOVE_INSTEAD_OF_BREAK_ZONE

    game._end_turn()
    assert [e for e in game.applied_effects(dealer) if e.kind == "other"] == []
    assert [e for e in game.applied_effects(target) if e.kind == "other"] == []


def test_end_of_turn_effects_run_once_before_cleanup_in_end_phase():
    game = _game()
    forward = _perm(SQUIRE, damage=2000)
    game.state.players[0].forwards = [forward]
    seen = []

    def handler(ctx):
        seen.append((game.state.phase, forward.damage, game.state.turn))

    game.schedule_end_of_turn(0, forward, handler)
    game._end_turn()
    game._end_turn()

    # Damage is still marked: it runs before 9.5.1.3 removes damage.
    assert seen == [(Phase.END, 2000, 1)]
    assert game.end_of_turn_effects == []


# ----------------------------------------------------------------------
# 1-005R Warrior of Light
# ----------------------------------------------------------------------
def _attack(attacker_code: str, blocker_code: str, shield_attacker: bool = False):
    game = _game()
    attacker = _perm(attacker_code)
    blocker = _perm(blocker_code)
    game.state.players[0].forwards = [attacker]
    game.state.players[1].forwards = [blocker]
    if shield_attacker:
        LuaTarget(game, attacker, 0).prevent_next_damage()
    game.apply(Attack(0))
    game.apply(Block(0))
    return game, attacker, blocker


def test_warrior_of_light_doubles_battle_damage_to_cost_4_or_more():
    game, wol, blocker = _attack(WOL, BLACK_BELT)

    assert blocker.damage == 10000
    assert blocker.card in game.state.players[1].break_zone
    # The blocker's damage to Warrior of Light is not doubled.
    assert wol.damage == 8000


def test_warrior_of_light_does_not_double_damage_to_cost_3_or_less():
    game, wol, blocker = _attack(WOL, ICE_KNIGHT)

    assert blocker.damage == 5000
    assert blocker in game.state.players[1].forwards


def test_warrior_of_light_doubles_damage_it_deals_while_blocking():
    game = _game()
    game.state.turn_player = 1
    wol = _perm(WOL)
    attacker = _perm(BLACK_BELT)
    game.state.players[0].forwards = [wol]
    game.state.players[1].forwards = [attacker]

    game.apply(Attack(0))
    game.apply(Block(0))

    assert attacker.damage == 10000
    assert attacker.card in game.state.players[1].break_zone


def test_warrior_of_light_party_damage_is_doubled_as_one_attack():
    # CR 15.1.1.9.1: a party attacks as if it were a single Forward.
    game = _game()
    wol = _perm(WOL)
    squire = _perm(SQUIRE)
    blocker = _perm(BLACK_BELT)
    game.state.players[0].forwards = [wol, squire]
    game.state.players[1].forwards = [blocker]

    game.apply(PartyAttack((0, 1)))
    game.apply(Block(0))

    assert blocker.damage == 20000


def test_warrior_of_light_does_not_double_ability_damage_from_other_sources():
    game = _game()
    wol = _perm(WOL)
    big = _perm(BLACK_BELT)
    game.state.players[0].forwards = [wol]
    game.state.players[1].forwards = [big]
    game.ability_resolver.target_selector = _first

    # Terra's 《Ice》 ability (its source is Terra, not Warrior of Light).
    terra = _perm(TERRA)
    game.state.players[0].forwards.append(terra)
    big.dull = True
    run_lua_effect(game, get_registry().activated(TERRA).handler, 0, terra)

    assert big.damage == 1000


# ----------------------------------------------------------------------
# 1-047R Terra
# ----------------------------------------------------------------------
def test_terra_entry_deals_4000_to_up_to_2_dull_opponent_forwards():
    game = _game()
    dull_a = _perm(BLACK_BELT, dull=True)
    active = _perm(ICE_KNIGHT)
    dull_b = _perm(SQUIRE_SMALL, dull=True)  # 3000: broken by 4000
    dull_c = _perm(SQUIRE, dull=True)
    own_dull = _perm(SQUIRE, dull=True)
    game.state.players[0].forwards = [own_dull]
    game.state.players[1].forwards = [dull_a, active, dull_b, dull_c]
    offered = []

    def chooser(game_, _player, _source, refs, min_count, max_count):
        codes = {game_.resolve_permanent(ref).card.code for ref in refs}
        offered.append((refs, codes, min_count, max_count))
        return refs[:2]

    game.ability_resolver.multi_target_selector = chooser
    terra = game.deploy_card(game.state.players[0], CARDS.get(TERRA))
    game._apply_rule_processes()

    refs, codes, min_count, max_count = offered[0]
    assert (min_count, max_count) == (0, 2)
    assert codes == {
        BLACK_BELT,
        SQUIRE,
        SQUIRE_SMALL,
    }
    assert all(ref.player == 1 for ref in refs)
    assert dull_a.damage == 4000
    assert dull_a in game.state.players[1].forwards
    assert dull_b.card in game.state.players[1].break_zone
    assert dull_c.damage == 0
    assert active.damage == 0
    assert own_dull.damage == 0
    assert terra in game.state.players[0].forwards


def test_terra_entry_may_choose_no_targets_and_handles_none_legal():
    game = _game()
    dull = _perm(BLACK_BELT, dull=True)
    game.state.players[1].forwards = [dull]
    game.ability_resolver.multi_target_selector = lambda *_args: ()

    game.deploy_card(game.state.players[0], CARDS.get(TERRA))
    assert dull.damage == 0

    empty = _game()
    empty.state.players[1].forwards = [_perm(BLACK_BELT)]  # active only
    empty.deploy_card(empty.state.players[0], CARDS.get(TERRA))
    assert empty.state.players[1].forwards[0].damage == 0


def test_terra_ice_ability_costs_ice_and_deals_1000_to_a_dull_forward():
    game = _game()
    terra = _perm(TERRA)
    own_dull = _perm(SQUIRE, dull=True)
    opp_active = _perm(BLACK_BELT)
    opp_dull = _perm(ICE_KNIGHT, dull=True)
    game.state.players[0].forwards = [terra, own_dull]
    game.state.players[0].backups = [_perm(ICE_BACKUP)]
    game.state.players[1].forwards = [opp_active, opp_dull]
    offered = []

    def selector(_game, _player, _source, refs):
        offered.append(refs)
        return next(ref for ref in refs if ref.player == 1)

    game.ability_resolver.target_selector = selector
    ability = get_registry().activated(TERRA)
    assert ability.cp_cost == ("Ice",)
    assert not ability.dull_source and not ability.special_discard

    action = _activation(game, TERRA)
    assert action is not None
    payment = game.payment_options_for_action(action, 0)[0]
    game.apply(replace(action, payment=payment))

    # "Choose 1 dull Forward": either player's dull Forwards, never active.
    assert {game.resolve_permanent(ref).card.code for ref in offered[0]} == {
        SQUIRE,
        ICE_KNIGHT,
    }
    assert opp_dull.damage == 1000
    assert opp_active.damage == 0
    assert not terra.dull


def test_terra_ice_ability_with_no_dull_forward_does_nothing():
    game = _game()
    terra = _perm(TERRA)
    opp = _perm(BLACK_BELT)
    game.state.players[0].forwards = [terra]
    game.state.players[1].forwards = [opp]

    run_lua_effect(game, get_registry().activated(TERRA).handler, 0, terra)

    assert opp.damage == 0


def test_terra_magic_charge_is_a_special_ability_and_doubles_her_damage():
    game = _game()
    terra = _perm(TERRA)
    opp_dull = _perm(ICE_KNIGHT, dull=True)  # cost 3: no cost floor on Terra
    game.state.players[0].forwards = [terra]
    game.state.players[0].hand = [CARDS.get(TERRA_OTHER)]
    game.state.players[1].forwards = [opp_dull]
    game.ability_resolver.target_selector = _first

    special = get_registry().activations(TERRA)[1]
    assert special.special_discard and special.cp_cost == ()
    action = _activation(game, TERRA, "lua-activated2")
    assert action is not None
    payment = game.payment_options_for_action(action, 0)[0]
    assert payment.special_discard is not None
    game.apply(replace(action, payment=payment))

    assert game.state.players[0].hand == []
    assert terra.damage_multipliers == [(2, None, game.state.turn)]
    run_lua_effect(game, get_registry().activated(TERRA).handler, 0, terra)
    assert opp_dull.damage == 2000
    # Damage dealt *to* Terra is unaffected.
    assert game.deal_damage(terra, 1000, source=opp_dull) == 1000


def test_terra_magic_charge_doubles_battle_damage_until_end_of_turn():
    game = _game()
    terra = _perm(TERRA)
    blocker = _perm(ICE_KNIGHT)
    game.state.players[0].forwards = [terra]
    game.state.players[1].forwards = [blocker]
    run_lua_effect(game, get_registry().activations(TERRA)[1].handler, 0, terra)

    game.apply(Attack(0))
    game.apply(Block(0))
    assert blocker.damage == 14000

    game._end_turn()  # opponent's turn
    target = _perm(BLACK_BELT, dull=True)
    game.state.players[1].forwards = [target]
    game.ability_resolver.target_selector = _first
    run_lua_effect(game, get_registry().activated(TERRA).handler, 0, terra)
    assert target.damage == 1000


def test_terra_magic_charge_doubles_entry_damage_only_after_it_resolves():
    # The granted replacement exists only once Magic Charge resolves
    # (CR 11.12.5.3) and is lost if Terra loses her abilities.
    game = _game()
    terra = _perm(TERRA)
    target = _perm(BLACK_BELT, dull=True)
    game.state.players[0].forwards = [terra]
    game.state.players[1].forwards = [target]
    game.ability_resolver.target_selector = _first
    ice = get_registry().activated(TERRA).handler

    run_lua_effect(game, ice, 0, terra)
    run_lua_effect(game, get_registry().activations(TERRA)[1].handler, 0, terra)
    run_lua_effect(game, ice, 0, terra)
    assert target.damage == 3000
    terra.abilities_suppressed_turn = game.state.turn
    run_lua_effect(game, ice, 0, terra)
    assert target.damage == 4000


# ----------------------------------------------------------------------
# 1-018L Bahamut
# ----------------------------------------------------------------------
def _cast_bahamut(game: Game, controller: int = 0) -> None:
    run_lua_effect(
        game, get_registry().handler(BAHAMUT, "play"), controller, CARDS.get(BAHAMUT)
    )
    game._apply_rule_processes()


def test_bahamut_deals_10000_to_up_to_2_opponent_forwards_and_removes_them():
    game = _game()
    a, b, c = _perm(BLACK_BELT), _perm(ICE_KNIGHT), _perm(SQUIRE)
    own = _perm(SQUIRE)
    game.state.players[0].forwards = [own]
    game.state.players[1].forwards = [a, b, c]
    offered = []

    def chooser(_game, _player, _source, refs, min_count, max_count):
        offered.append((refs, min_count, max_count))
        return refs[:2]

    game.ability_resolver.multi_target_selector = chooser
    _cast_bahamut(game)

    refs, min_count, max_count = offered[0]
    assert (min_count, max_count) == (0, 2)
    assert all(ref.player == 1 for ref in refs)
    opponent = game.state.players[1]
    assert opponent.removed_from_game == [a.card, b.card]
    assert opponent.break_zone == []
    assert opponent.forwards == [c]
    assert c.damage == 0
    assert own.damage == 0


def test_bahamut_marked_survivor_is_removed_if_put_in_break_zone_this_turn():
    game = _game()
    target = _perm(BLACK_BELT)
    other = _perm(ICE_KNIGHT)
    game.state.players[1].forwards = [target, other]
    LuaTarget(game, target, 1).prevent_next_damage()
    game.ability_resolver.multi_target_selector = lambda _g, _p, _s, refs, *_: refs[:1]

    _cast_bahamut(game)
    assert target.damage == 0 and target in game.state.players[1].forwards

    # Any move from the field to the Break Zone this turn is replaced.
    LuaTarget(game, target, 0).put_in_break_zone()
    assert game.state.players[1].removed_from_game == [target.card]
    assert game.state.players[1].break_zone == []
    # An unmarked Forward still goes to the Break Zone.
    game.break_permanent(game.state.players[1], other)
    assert game.state.players[1].break_zone == [other.card]


def test_bahamut_replacement_ends_with_the_turn_and_with_a_new_object():
    game = _game()
    target = _perm(BLACK_BELT)
    returner = _perm(ICE_KNIGHT)
    game.state.players[1].forwards = [target, returner]
    LuaTarget(game, target, 1).prevent_next_damage()
    LuaTarget(game, returner, 1).prevent_next_damage()
    game.ability_resolver.multi_target_selector = lambda _g, _p, _s, refs, *_: refs

    _cast_bahamut(game)
    # Returned to hand and replayed: a new object, not marked (CR 11.8.17.3).
    LuaTarget(game, returner, 0).return_to_hand()
    replayed = game.deploy_card(game.state.players[1], returner.card)
    game.break_permanent(game.state.players[1], replayed)
    assert game.state.players[1].break_zone == [returner.card]

    game._end_turn()
    game.break_permanent(game.state.players[1], target)
    assert target.card in game.state.players[1].break_zone
    assert target.card not in game.state.players[1].removed_from_game


def test_bahamut_with_no_opponent_forwards_does_nothing():
    game = _game()
    own = _perm(SQUIRE)
    game.state.players[0].forwards = [own]

    _cast_bahamut(game)

    assert own.damage == 0
    assert game.state.players[0].forwards == [own]


# ----------------------------------------------------------------------
# 1-072R / 1-073C Cid Highwind
# ----------------------------------------------------------------------
def test_cid_highwind_attack_break_makes_opponent_mill_2():
    game, cid, blocker = _attack(CID_C, SQUIRE_SMALL)

    assert blocker.card in game.state.players[1].break_zone
    assert cid in game.state.players[0].forwards
    assert len(game.state.players[1].deck) == 28
    assert len(game.state.players[0].deck) == 29  # opening draw only


def test_cid_highwind_trigger_sees_a_simultaneous_battle_break():
    # Cid (8000) and Black Belt (8000) break in the same rule-process pass.
    game, cid, blocker = _attack(CID_R, BLACK_BELT)

    assert cid.card in game.state.players[0].break_zone
    assert blocker.card in game.state.players[1].break_zone
    assert len(game.state.players[1].deck) == 28


def test_cid_highwind_damaged_forward_broken_later_same_turn_by_effect():
    game, cid, blocker = _attack(CID_C, BLACK_BELT, shield_attacker=True)
    assert blocker in game.state.players[1].forwards
    assert len(game.state.players[1].deck) == 30

    LuaTarget(game, blocker, 0).put_in_break_zone()  # not a break: still counts
    assert len(game.state.players[1].deck) == 28


def test_cid_highwind_does_not_trigger_on_a_later_turn_or_other_damage():
    game, _cid, blocker = _attack(CID_C, BLACK_BELT, shield_attacker=True)
    other = _perm(ICE_KNIGHT)
    game.state.players[1].forwards.append(other)
    game.deal_damage(other, 1000)  # not from Cid
    game.break_permanent(game.state.players[1], other)
    assert len(game.state.players[1].deck) == 30

    game._end_turn()  # the opponent draws 2 for their turn
    deck_before = len(game.state.players[1].deck)
    game.break_permanent(game.state.players[1], blocker)
    assert blocker.card in game.state.players[1].break_zone
    assert len(game.state.players[1].deck) == deck_before


def test_cid_highwind_needs_the_forward_to_reach_the_break_zone():
    game, _cid, blocker = _attack(CID_C, BLACK_BELT, shield_attacker=True)
    blocker.break_zone_removal_turn = game.state.turn  # e.g. Bahamut
    game.break_permanent(game.state.players[1], blocker)
    assert blocker.card in game.state.players[1].removed_from_game
    assert len(game.state.players[1].deck) == 30

    game2, _cid2, blocker2 = _attack(CID_C, BLACK_BELT, shield_attacker=True)
    LuaTarget(game2, blocker2, 0).return_to_hand()
    assert len(game2.state.players[1].deck) == 30


def test_cid_highwind_must_be_on_the_field_when_the_forward_moves():
    game, cid, blocker = _attack(CID_C, BLACK_BELT, shield_attacker=True)
    LuaTarget(game, cid, 0).return_to_hand()

    game.break_permanent(game.state.players[1], blocker)

    assert len(game.state.players[1].deck) == 30


def test_cid_highwind_blocking_on_opponents_turn_mills_its_controllers_opponent():
    game = _game()
    game.state.turn_player = 1
    cid = _perm(CID_C)
    attacker = _perm(SQUIRE_SMALL)
    game.state.players[0].forwards = [cid]
    game.state.players[1].forwards = [attacker]

    game.apply(Attack(0))
    game.apply(Block(0))

    assert attacker.card in game.state.players[1].break_zone
    assert len(game.state.players[1].deck) == 28
    assert len(game.state.players[0].deck) == 29  # opening draw only


def test_two_cid_highwinds_in_a_party_each_trigger():
    game = _game()
    cid_r, cid_c = _perm(CID_R), _perm(CID_C)
    blocker = _perm(BLACK_BELT)
    game.state.players[0].forwards = [cid_r, cid_c]
    game.state.players[1].forwards = [blocker]

    game.apply(PartyAttack((0, 1)))
    game.apply(Block(0))

    assert blocker.card in game.state.players[1].break_zone
    assert len(game.state.players[1].deck) == 26


def test_cid_highwind_short_deck_mills_what_it_has():
    game = _game()
    game.state.players[1].deck = game.state.players[1].deck[:1]
    cid = _perm(CID_C)
    target = _perm(SQUIRE_SMALL)
    game.state.players[0].forwards = [cid]
    game.state.players[1].forwards = [target]

    game.deal_damage(target, 1000, source=cid)
    game.break_permanent(game.state.players[1], target)

    assert game.state.players[1].deck == []
    assert len(game.state.players[1].break_zone) == 2
    assert not game.over


def test_cid_highwind_special_mills_opponent_2():
    game = _game()
    cid = _perm(CID_R)
    game.state.players[0].forwards = [cid]
    game.state.players[0].hand = [CARDS.get(CID_C)]  # same Card Name

    ability = get_registry().activated(CID_R)
    assert ability.dull_source and ability.special_discard
    assert ability.cp_cost == ()
    action = _activation(game, CID_R)
    assert action is not None
    payment = game.payment_options_for_action(action, 0)[0]
    game.apply(replace(action, payment=payment))

    assert cid.dull
    assert game.state.players[0].hand == []
    assert len(game.state.players[1].deck) == 28
    assert len(game.state.players[0].deck) == 29  # opening draw only


def test_cid_highwind_common_has_no_special_ability():
    assert get_registry().activations(CID_C) == ()


# ----------------------------------------------------------------------
# 1-104H Kefka
# ----------------------------------------------------------------------
def test_kefka_boosts_own_forward_then_breaks_it_at_end_of_turn():
    game = _game()
    kefka = _perm(KEFKA)
    mine = _perm(SQUIRE)
    theirs = _perm(BLACK_BELT)
    game.state.players[0].backups = [kefka]
    game.state.players[0].forwards = [mine]
    game.state.players[1].forwards = [theirs]
    offered = []

    def selector(_game, _player, _source, refs):
        offered.append(refs)
        return refs[0]

    game.ability_resolver.target_selector = selector
    action = _activation(game, KEFKA)
    assert action is not None
    game.apply(replace(action, payment=game.payment_options_for_action(action, 0)[0]))

    assert kefka.dull
    assert all(ref.player == 0 for ref in offered[0])
    assert game.power_of(mine) == 10000
    assert mine in game.state.players[0].forwards

    game._end_turn()

    assert mine.card in game.state.players[0].break_zone
    assert theirs in game.state.players[1].forwards
    assert game.end_of_turn_effects == []


def test_kefka_break_happens_even_if_kefka_left_the_field():
    game = _game()
    kefka = _perm(KEFKA)
    mine = _perm(SQUIRE)
    game.state.players[0].backups = [kefka]
    game.state.players[0].forwards = [mine]
    game.ability_resolver.target_selector = _first

    run_lua_effect(game, get_registry().activated(KEFKA).handler, 0, kefka)
    LuaTarget(game, kefka, 1).put_in_break_zone()
    game._end_turn()

    assert mine.card in game.state.players[0].break_zone


def test_kefka_break_on_opponents_turn_resolves_at_that_turns_end():
    game = _game()
    game.state.turn_player = 1
    kefka = _perm(KEFKA)
    mine = _perm(SQUIRE)
    game.state.players[0].backups = [kefka]
    game.state.players[0].forwards = [mine]
    game.ability_resolver.target_selector = _first

    run_lua_effect(game, get_registry().activated(KEFKA).handler, 0, kefka)
    game._end_turn()

    assert mine.card in game.state.players[0].break_zone


def test_kefka_delayed_break_stops_if_the_forward_left_the_field():
    game = _game()
    kefka = _perm(KEFKA)
    mine = _perm(SQUIRE)
    game.state.players[0].backups = [kefka]
    game.state.players[0].forwards = [mine]
    game.ability_resolver.target_selector = _first

    run_lua_effect(game, get_registry().activated(KEFKA).handler, 0, kefka)
    LuaTarget(game, mine, 0).return_to_hand()
    replayed = game.deploy_card(game.state.players[0], mine.card)
    game._end_turn()

    assert replayed in game.state.players[0].forwards
    assert game.state.players[0].break_zone == []


def test_kefka_delayed_break_respects_cannot_be_broken_and_fires_once():
    game = _game()
    kefka = _perm(KEFKA)
    mine = _perm(SQUIRE)
    game.state.players[0].backups = [kefka]
    game.state.players[0].forwards = [mine]
    game.ability_resolver.target_selector = _first

    run_lua_effect(game, get_registry().activated(KEFKA).handler, 0, kefka)
    LuaTarget(game, mine, 0).prevent_break()
    game._end_turn()
    assert mine in game.state.players[0].forwards
    game._end_turn()
    assert mine in game.state.players[0].forwards


def test_kefka_without_own_forward_schedules_nothing():
    game = _game()
    kefka = _perm(KEFKA)
    theirs = _perm(BLACK_BELT)
    game.state.players[0].backups = [kefka]
    game.state.players[1].forwards = [theirs]

    run_lua_effect(game, get_registry().activated(KEFKA).handler, 0, kefka)

    assert game.end_of_turn_effects == []
    assert theirs.power_bonus == 0


def test_kefka_break_triggers_resolve_in_the_end_phase_of_that_turn():
    # The opponent's Cid Highwind damaged my Forward; Kefka's end-of-turn
    # break puts it into the Break Zone, and Cid's auto-ability resolves in
    # that End Phase (nothing can respond there, CR 9.5.1.1 / 9.5.1.4).
    game = _game()
    kefka = _perm(KEFKA)
    mine = _perm(BLACK_BELT)
    cid = _perm(CID_C)
    game.state.players[0].backups = [kefka]
    game.state.players[0].forwards = [mine]
    game.state.players[1].forwards = [cid]
    game.ability_resolver.target_selector = _first
    game.deal_damage(mine, 1000, source=cid)
    run_lua_effect(game, get_registry().activated(KEFKA).handler, 0, kefka)
    deck_before = len(game.state.players[0].deck)

    game._in_apply = True  # as inside Game.apply(EndTurn()): triggers defer
    try:
        game._end_turn()
    finally:
        game._in_apply = False

    assert mine.card in game.state.players[0].break_zone
    assert game.ability_resolver.stack == []
    assert game.state.turn == 2
    # Milled 2 in turn 1's End Phase (turn 2 is the opponent's draw).
    assert len(game.state.players[0].deck) == deck_before - 2
    assert len(game.state.players[0].break_zone) == 3
