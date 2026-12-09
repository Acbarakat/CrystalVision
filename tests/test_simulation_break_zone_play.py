"""Play-from-Break-Zone support: 1-077C / 1-048C Devout + the shared helper.

Real-engine tests for ``LuaEffectContext.play_from_break_zone``: printed
clauses, inclusive cost boundaries, Forward-only filtering, controller-only
Break Zone, field limits, required choice, entry triggers + entered-turn state,
1-048C's discard-source cost and during-your-turn restriction.
"""

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import (
    LuaEffectContext,
    activated_actions,
    run_lua_effect,
)
from crystalvision.simulation.engine.actions import Attack, Pass
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent, Phase, Step

CARDS = load_card_database("fftcg_data.csv")

VIKING = "1-167C"  # Water Forward cost 2, generic; on_enter draw 1
CAIT_SITH = "1-132C"  # Lightning Forward cost 1
DELITA = "1-113C"  # Earth Forward cost 2, non-generic
ONION_KNIGHT_LIGHT = "1-181H"  # Light Forward cost 2, Haste
CLOUD_LIGHT = "1-182L"  # Light Forward cost 4
SAMURAI = "1-014C"  # Fire Forward cost 3
FIRION = "1-021H"  # Fire Forward cost 4; on_enter 4000 damage
LIGHTNING = "1-142R"  # Lightning Forward cost 4, Haste
GARLAND = "1-006H"  # Fire Forward cost 5
RED_MAGE = "1-003C"  # Backup
ICE_DEVOUT = "1-048C"
WIND_DEVOUT = "1-077C"
SUMMON = "1-004C"  # Ifrit Summon


def card(code):
    found = CARDS.get(code)
    assert found is not None, code
    return found


def make_game(**kwargs) -> Game:
    filler = card(SAMURAI)
    game = Game(
        [[filler] * 20, [filler] * 20],
        seed=7,
        rules=GameRules(starting_hand=0),
        **kwargs,
    )
    for player in game.state.players:
        player.hand.clear()
    return game


def add(game: Game, code: str, player_index: int = 0, **kwargs) -> Permanent:
    found = card(code)
    permanent = Permanent(found, entered_turn=0, **kwargs)
    zone = {"Forward": "forwards", "Backup": "backups"}[found.card_type]
    getattr(game.state.players[player_index], zone).append(permanent)
    return permanent


def choose_card(code: str, offered: list | None = None):
    def selector(_game, _controller, _source, choices, _requirement, required):
        if offered is not None:
            offered.append(([c.code for c in choices], required))
        return next(c for c in choices if c.code == code)

    return selector


def enter_wind_devout(game: Game, player_index: int = 0) -> Permanent:
    player = game.state.players[player_index]
    return game.deploy_card(player, card(WIND_DEVOUT))


def devout_actions(game: Game, source: Permanent, controller: int | None = None):
    return [
        action
        for action in activated_actions(game, controller)
        if action.ability_id == f"{ICE_DEVOUT}:lua-activated"
        and game.resolve_permanent(action.source) is source
    ]


def activate_ice_devout(game: Game, source: Permanent) -> None:
    actions = devout_actions(game, source)
    assert actions
    action = actions[0]
    options = game.payment_options_for_action(action)
    assert options
    game.apply(replace(action, payment=options[0]))
    # CR 9.1: the ability waits on the stack until both players pass in turn.
    # A player holding another legal response keeps priority, so pass it out.
    while game.state.stack:
        game.apply(Pass())


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_registry_reload_keeps_both_devout_scripts():
    registry = get_registry()
    registry.reload()
    assert registry.handler(WIND_DEVOUT, "enter_field") is not None
    ability = registry.activated(ICE_DEVOUT)
    assert ability is not None
    assert ability.dull_source and ability.discard_source
    assert ability.cp_cost == ()
    assert ability.window is None


# ---------------------------------------------------------------------------
# 1-077C Devout (on enter, Forward cost <= 2)
# ---------------------------------------------------------------------------


def test_wind_devout_plays_cost_two_forward_with_entry_trigger():
    offered: list = []
    game = make_game(search_choice_selector=choose_card(VIKING, offered))
    player = game.state.players[0]
    viking = card(VIKING)
    player.break_zone.extend([viking, card(SAMURAI), card(SUMMON)])
    hand_before = len(player.hand)

    devout = enter_wind_devout(game)

    assert devout in player.backups
    played = [f for f in player.forwards if f.card is viking]
    assert len(played) == 1
    forward = played[0]
    assert forward.entered_turn == game.state.turn
    assert not forward.dull
    assert viking not in player.break_zone
    # Viking's own entry trigger resolved exactly once.
    assert len(player.hand) == hand_before + 1
    # Unrelated Break Zone cards stay put.
    assert [c.code for c in player.break_zone] == [SAMURAI, SUMMON]
    # Cost 3 Forward + Summon excluded; choice is required.
    assert offered == [([VIKING], True)]


def test_wind_devout_cost_boundary_inclusive_and_any_element():
    offered: list = []
    game = make_game(search_choice_selector=choose_card(CAIT_SITH, offered))
    player = game.state.players[0]
    player.break_zone.extend(
        [card(GARLAND), card(VIKING), card(SAMURAI), card(CAIT_SITH)]
    )

    enter_wind_devout(game)

    assert offered == [([VIKING, CAIT_SITH], True)]
    assert [f.card.code for f in player.forwards] == [CAIT_SITH]
    assert [c.code for c in player.break_zone] == [GARLAND, VIKING, SAMURAI]


def test_wind_devout_no_op_when_only_wrong_type_or_too_expensive():
    calls: list = []
    game = make_game(search_choice_selector=lambda *args: calls.append(args))
    player = game.state.players[0]
    zone = [card(SAMURAI), card(RED_MAGE), card(SUMMON), card(ICE_DEVOUT)]
    player.break_zone.extend(zone)

    enter_wind_devout(game)

    assert player.forwards == []
    assert player.break_zone == zone
    assert calls == []


def test_wind_devout_empty_break_zone_is_no_op():
    game = make_game()
    devout = enter_wind_devout(game)
    assert game.state.players[0].backups == [devout]
    assert game.state.players[0].forwards == []


def test_wind_devout_ignores_opponents_break_zone():
    game = make_game()
    me, opponent = game.state.players
    opponent.break_zone.append(card(VIKING))

    enter_wind_devout(game)

    assert me.forwards == [] and opponent.forwards == []
    assert [c.code for c in opponent.break_zone] == [VIKING]


def test_wind_devout_for_second_player_uses_their_break_zone():
    game = make_game()
    me, opponent = game.state.players
    me.break_zone.append(card(CAIT_SITH))
    opponent.break_zone.append(card(VIKING))

    enter_wind_devout(game, player_index=1)

    assert [f.card.code for f in opponent.forwards] == [VIKING]
    assert me.forwards == []
    assert [c.code for c in me.break_zone] == [CAIT_SITH]


def test_wind_devout_skips_duplicate_name_and_second_light():
    offered: list = []
    game = make_game(search_choice_selector=choose_card(CAIT_SITH, offered))
    player = game.state.players[0]
    add(game, DELITA)
    add(game, CLOUD_LIGHT)
    player.break_zone.extend([card(DELITA), card(ONION_KNIGHT_LIGHT), card(CAIT_SITH)])

    enter_wind_devout(game)

    assert offered == [([CAIT_SITH], True)]
    assert [f.card.code for f in player.forwards] == [DELITA, CLOUD_LIGHT, CAIT_SITH]
    assert [c.code for c in player.break_zone] == [DELITA, ONION_KNIGHT_LIGHT]


def test_wind_devout_no_legal_target_when_only_field_limited_cards():
    game = make_game()
    player = game.state.players[0]
    delita = add(game, DELITA)
    player.break_zone.append(card(DELITA))

    enter_wind_devout(game)

    assert player.forwards == [delita]
    assert [c.code for c in player.break_zone] == [DELITA]


def test_wind_devout_choice_is_required_when_legal_card_exists():
    game = make_game(search_choice_selector=lambda *_args: None)
    game.state.players[0].break_zone.append(card(VIKING))
    with pytest.raises(ValueError, match="Required choice"):
        enter_wind_devout(game)


def test_wind_devout_rejects_unoffered_selection():
    game = make_game(search_choice_selector=lambda *_args: card(SAMURAI))
    player = game.state.players[0]
    player.break_zone.extend([card(VIKING), card(SAMURAI)])
    with pytest.raises(ValueError, match="offered"):
        enter_wind_devout(game)
    assert [c.code for c in player.break_zone] == [VIKING, SAMURAI]


def test_wind_devout_resolves_after_source_left_field():
    game = make_game()
    player = game.state.players[0]
    player.break_zone.append(card(VIKING))
    devout = Permanent(card(WIND_DEVOUT), entered_turn=game.state.turn)
    # Devout already left the field before its trigger resolves.
    handler = get_registry().handler(WIND_DEVOUT, "enter_field")

    run_lua_effect(game, handler, 0, devout)

    assert [f.card.code for f in player.forwards] == [VIKING]
    assert player.backups == []


def test_played_forward_cannot_attack_without_haste_but_haste_can():
    game = make_game(search_choice_selector=choose_card(ONION_KNIGHT_LIGHT))
    player = game.state.players[0]
    player.break_zone.extend([card(VIKING), card(ONION_KNIGHT_LIGHT)])
    game.state.phase = Phase.MAIN_1
    game.state.step = None

    enter_wind_devout(game)
    haste = player.forwards[0]
    assert haste.card.code == ONION_KNIGHT_LIGHT
    assert Attack(0) in game.legal_actions()

    game2 = make_game(search_choice_selector=choose_card(VIKING))
    game2.state.players[0].break_zone.append(card(VIKING))
    game2.state.phase = Phase.MAIN_1
    game2.state.step = None
    enter_wind_devout(game2)
    assert not any(isinstance(a, Attack) for a in game2.legal_actions())


# ---------------------------------------------------------------------------
# Shared helper directly
# ---------------------------------------------------------------------------


def test_helper_returns_played_target_and_dull_option():
    game = make_game()
    player = game.state.players[0]
    player.break_zone.extend([card(RED_MAGE), card(VIKING)])
    ctx = LuaEffectContext(game, 0, card(SUMMON))

    target = ctx.play_from_break_zone("Character", 2, True)

    assert target is not None
    assert target.permanent.card.code == RED_MAGE  # first legal Character
    assert target.permanent in player.backups and target.permanent.dull
    assert [c.code for c in player.break_zone] == [VIKING]
    assert ctx.play_from_break_zone("Forward", 1) is None
    assert [c.code for c in player.break_zone] == [VIKING]
    with pytest.raises(ValueError):
        ctx.play_from_break_zone("Summon", 9)


# ---------------------------------------------------------------------------
# 1-048C Devout (Dull + put into Break Zone; Forward cost <= 4; own turn)
# ---------------------------------------------------------------------------


def ice_game(**kwargs):
    game = make_game(**kwargs)
    game.state.phase = Phase.MAIN_1
    game.state.step = None
    game.state.turn_player = 0
    return game


def test_ice_devout_pays_cost_then_plays_cost_four_forward_with_trigger():
    offered: list = []
    game = ice_game(search_choice_selector=choose_card(FIRION, offered))
    player, opponent = game.state.players
    devout = add(game, ICE_DEVOUT)
    victim = add(game, SAMURAI, 1)
    player.break_zone.extend([card(GARLAND), card(FIRION), card(RED_MAGE)])

    activate_ice_devout(game, devout)

    # Cost: Devout is in the Break Zone before resolution; it is a Backup, so
    # it is never a legal choice for its own effect.
    assert devout not in player.backups
    assert offered == [([FIRION], True)]
    assert [c.code for c in player.break_zone] == [GARLAND, RED_MAGE, ICE_DEVOUT]
    firion = player.forwards[0]
    assert firion.card.code == FIRION
    assert firion.entered_turn == game.state.turn and not firion.dull
    # Firion's entry trigger ("choose 1 Forward") resolved exactly once on the
    # first legal target, which is now Firion itself (the source is choosable).
    assert victim in opponent.forwards
    assert firion.damage == 4000
    assert victim.damage == 0


def test_ice_devout_cost_boundary_and_too_expensive():
    game = ice_game()
    player = game.state.players[0]
    devout = add(game, ICE_DEVOUT)
    player.break_zone.extend([card(GARLAND), card(SUMMON)])

    activate_ice_devout(game, devout)

    # Cost is still paid; nothing legal to play.
    assert player.backups == [] and player.forwards == []
    assert [c.code for c in player.break_zone] == [GARLAND, SUMMON, ICE_DEVOUT]


def test_ice_devout_haste_forward_can_attack_this_turn():
    game = ice_game(search_choice_selector=choose_card(LIGHTNING))
    player = game.state.players[0]
    devout = add(game, ICE_DEVOUT)
    player.break_zone.extend([card(SAMURAI), card(LIGHTNING)])

    activate_ice_devout(game, devout)

    assert [f.card.code for f in player.forwards] == [LIGHTNING]
    assert Attack(0) in game.legal_actions()
    assert [c.code for c in player.break_zone] == [SAMURAI, ICE_DEVOUT]


def test_ice_devout_not_usable_on_opponents_turn_or_responses():
    game = ice_game()
    devout = add(game, ICE_DEVOUT)
    game.state.players[0].break_zone.append(card(SAMURAI))

    # Opponent's turn: condition fails even if asked for this controller.
    game.state.turn_player = 1
    assert devout_actions(game, devout, controller=0) == []
    # Defender windows during the opponent's turn don't expose it either.
    attacker = add(game, SAMURAI, 1)
    game.state.phase = Phase.ATTACK
    game.state.attacker = attacker
    game.state.step = Step.BLOCKER_DECLARATION
    assert not any(
        getattr(a, "ability_id", "") == f"{ICE_DEVOUT}:lua-activated"
        for a in game.legal_actions()
    )
    game.state.step = Step.BLOCK_RESPONSE
    game.state.block_response_player = 0
    assert not any(
        getattr(a, "ability_id", "") == f"{ICE_DEVOUT}:lua-activated"
        for a in game.legal_actions()
    )
    assert devout in game.state.players[0].backups
    assert [c.code for c in game.state.players[0].break_zone] == [SAMURAI]


def test_ice_devout_requires_active_source_from_start_of_turn():
    game = ice_game()
    dull = add(game, ICE_DEVOUT, dull=True)
    assert devout_actions(game, dull) == []
    fresh = Permanent(card(ICE_DEVOUT), entered_turn=game.state.turn)
    game.state.players[0].backups.append(fresh)
    assert devout_actions(game, fresh) == []


def test_ice_devout_available_on_own_turn_and_single_use():
    game = ice_game()
    devout = add(game, ICE_DEVOUT)
    second = add(game, ICE_DEVOUT)  # generic: two Devouts coexist
    player = game.state.players[0]
    player.break_zone.extend([card(VIKING), card(CAIT_SITH)])
    assert devout_actions(game, devout)

    activate_ice_devout(game, devout)

    assert devout not in player.backups and second in player.backups
    assert [f.card.code for f in player.forwards] == [VIKING]
    assert devout_actions(game, devout) == []
    assert [c.code for c in player.break_zone] == [CAIT_SITH, ICE_DEVOUT]
