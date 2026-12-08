"""Applied-effect provenance (issue #69): one enumeration, engine truth."""

import pytest

from crystalvision.simulation.engine.abilities import (
    NO_EXPIRY,
    LuaEffectContext,
    has_keyword,
    run_lua_effect,
)
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import (
    CONTINUOUS,
    PERMANENT,
    UNTIL_TURN,
)
from crystalvision.simulation.render import applied_effect_lines

from .test_simulation_opus1_dynamic_power import enter, leave, make_game, put

LEBREAU_ROW = "+1000 Power — Lebreau (1-030R) · Always (while Lebreau is in play)"


def rows(game, permanent):
    _summary, lines = applied_effect_lines(
        game.applied_effects(permanent),
        permanent.card.power,
        game.power_of(permanent),
    )
    return lines


def summary(game, permanent):
    lines, _rows = applied_effect_lines(
        game.applied_effects(permanent),
        permanent.card.power,
        game.power_of(permanent),
    )
    return lines


def effect_from(game, source, controller=0):
    """A Lua effect context resolving on behalf of ``source``."""
    return LuaEffectContext(game, controller, source)


def assert_power_matches(game, permanent):
    """Listed power amounts (plus printed/override) equal ``power_of``."""
    effects = game.applied_effects(permanent)
    override = [e for e in effects if e.kind == "override"]
    base = override[0].amount if override else permanent.card.power
    listed = sum(e.amount for e in effects if e.kind == "power")
    assert base + listed == game.power_of(permanent)


# ---------------------------------------------------------------- criterion 1
def test_lebreau_row_on_fire_forward_and_removed_with_lebreau():
    game = make_game()
    lebreau = put(game, "1-030R")
    samurai = put(game, "1-014C")  # Fire Forward, 6000 printed
    ice = put(game, "1-049C")  # Time Mage: a Backup is never a target
    ice_forward = put(game, "1-033C")  # Argath: Ice Forward
    assert "Fire" not in ice_forward.card.elements

    assert rows(game, samurai) == [LEBREAU_ROW]
    assert summary(game, samurai) == ["Power 6000 printed +1000 = 7000"]
    assert game.power_of(samurai) == 7000
    (effect,) = game.applied_effects(samurai)
    assert (effect.kind, effect.amount, effect.duration) == ("power", 1000, CONTINUOUS)
    assert (effect.source_name, effect.source_code) == ("Lebreau", "1-030R")
    assert effect.source_controller == 0
    assert effect.source_card is lebreau.card

    assert not any("Lebreau" in row for row in rows(game, ice_forward))
    assert rows(game, ice) == []

    leave(game, 0, lebreau)
    assert rows(game, samurai) == []
    assert game.power_of(samurai) == 6000


def test_lebreau_row_disappears_when_suppressed_or_broken():
    game = make_game()
    lebreau = put(game, "1-030R")
    samurai = put(game, "1-014C")
    lebreau.abilities_suppressed_turn = game.state.turn
    assert rows(game, samurai) == []
    lebreau.abilities_suppressed_turn = None
    assert rows(game, samurai) == [LEBREAU_ROW]
    game.break_permanent(game.state.players[0], lebreau)
    assert rows(game, samurai) == []
    assert game.power_of(samurai) == 6000


def test_two_copies_give_one_row_per_source_instance():
    game = make_game()
    first, second = put(game, "1-030R"), put(game, "1-030R")
    samurai = put(game, "1-014C")
    effects = game.applied_effects(samurai)
    assert [e.source_card for e in effects] == [first.card, second.card]
    assert rows(game, samurai) == [LEBREAU_ROW, LEBREAU_ROW]
    assert game.power_of(samurai) == 8000


def test_opponent_lebreau_does_not_apply_to_my_forward():
    game = make_game()
    put(game, "1-030R", player=1)
    samurai = put(game, "1-014C")
    theirs = put(game, "1-014C", player=1)
    assert rows(game, samurai) == []
    assert rows(game, theirs) == [LEBREAU_ROW]
    assert game.applied_effects(theirs)[0].source_controller == 1


# ---------------------------------------------------------------- criterion 2
def test_stacking_positive_negative_scaled_sum_to_power():
    game = make_game()
    put(game, "1-030R")
    put(game, "1-030R")
    ramza = put(game, "1-144R")  # +1000 per Backup you control (self)
    samurai = put(game, "1-014C")
    red_mage = put(game, "1-003C", player=1)
    effect_from(game, red_mage, controller=1)._wrap_target(samurai).gain_power(-2000)
    effect_from(game, red_mage, controller=1)._wrap_target(ramza).gain_power(-500)

    ramza_rows = rows(game, ramza)
    assert (
        "+2000 Power (1000 x 2 Backups) — Ramza (1-144R) · "
        "Always (while Ramza is in play)" in ramza_rows
    )
    assert "-500 Power — Red Mage (1-003C) · Until end of turn" in ramza_rows
    assert "-2000 Power — Red Mage (1-003C) · Until end of turn" in rows(game, samurai)
    for permanent in (ramza, samurai):
        assert_power_matches(game, permanent)
    assert game.power_of(samurai) == 6000 - 2000 + 2000
    assert summary(game, samurai) == ["Power 6000 printed +0 = 6000"]


def test_override_listed_as_override_with_source_and_duration():
    game = make_game()
    put(game, "1-030R")
    samurai = put(game, "1-014C")
    wakka = put(game, "1-216S", player=1)
    red_mage = put(game, "1-003C")
    effect_from(game, red_mage)._wrap_target(samurai).gain_power(3000)
    effect_from(game, wakka, controller=1)._wrap_target(samurai).set_power(1000)

    effects = game.applied_effects(samurai)
    assert effects[0].kind == "override"
    # The override superseded the earlier +3000 bonus (engine semantics).
    assert [e.amount for e in effects if e.kind == "power"] == [1000]  # Lebreau
    lines = rows(game, samurai)
    assert lines[0] == "Power set to 1000 — Wakka (1-216S) · Until end of turn"
    assert summary(game, samurai) == ["Power 1000 set +1000 = 2000"]
    assert game.power_of(samurai) == 2000

    # Later bonuses stack on top of the override.
    effect_from(game, red_mage)._wrap_target(samurai).gain_power(-500)
    assert "-500 Power — Red Mage (1-003C) · Until end of turn" in rows(game, samurai)
    assert summary(game, samurai) == ["Power 1000 set +500 = 1500"]
    assert_power_matches(game, samurai)

    game._end_turn()
    assert rows(game, samurai) == [LEBREAU_ROW]
    assert game.power_of(samurai) == 7000


def test_unattributed_bonus_still_sums_to_power():
    game = make_game()
    samurai = put(game, "1-014C")
    samurai.power_bonus = 1500  # applied without provenance
    effect_from(game, put(game, "1-003C"))._wrap_target(samurai).gain_power(500)
    assert rows(game, samurai) == [
        "+500 Power — Red Mage (1-003C) · Until end of turn",
        "+1500 Power · Until end of turn",
    ]
    assert_power_matches(game, samurai)


# ---------------------------------------------------------------- criterion 3
def test_temporary_power_and_keywords_from_named_ability_until_cleanup():
    game = make_game()
    ramza = put(game, "1-144R")
    handler = get_registry().get("1-144R").activated.handler
    run_lua_effect(game, handler, 0, ramza)  # +2000, Haste, First Strike

    lines = rows(game, ramza)
    assert "+2000 Power — Ramza (1-144R) · Until end of turn" in lines
    assert "Haste — Ramza (1-144R) · Until end of turn" in lines
    assert "First Strike — Ramza (1-144R) · Until end of turn" in lines
    haste = next(e for e in game.applied_effects(ramza) if e.value == "Haste")
    assert haste.applied_turn == game.state.turn
    assert haste.expires_turn == game.state.turn
    assert haste.ability
    assert_power_matches(game, ramza)

    game._end_turn()
    assert rows(game, ramza) == []
    assert ramza.effect_records == []
    # (Ramza's printed text mentions Haste, so has_keyword's text fallback
    # stays True; the granted keyword itself is gone.)
    assert ramza.temporary_keywords == {}


def test_geomancer_enter_grants_brave_with_source_until_cleanup():
    game = make_game()
    samurai = put(game, "1-014C")
    enter(game, "1-115C")
    assert rows(game, samurai) == ["Brave — Geomancer (1-115C) · Until end of turn"]
    game._end_turn()
    assert rows(game, samurai) == []


def test_multi_turn_and_no_expiry_labels_are_distinct_from_continuous():
    game = make_game()
    put(game, "1-030R")
    samurai = put(game, "1-014C")
    target = effect_from(game, put(game, "1-003C"))._wrap_target(samurai)
    target.grant_keyword("Cannot Block", "end_of_next_turn")
    target.grant_keyword("Brave", "permanent")
    turn = game.state.turn

    by_value = {e.value: e for e in game.applied_effects(samurai) if e.value}
    assert by_value["Cannot Block"].duration == UNTIL_TURN
    assert by_value["Cannot Block"].expires_turn == turn + 1
    assert by_value["Brave"].duration == PERMANENT
    lines = rows(game, samurai)
    assert f"Cannot Block — Red Mage (1-003C) · Until end of turn {turn + 1}" in lines
    assert "Brave — Red Mage (1-003C) · Permanent (no expiry)" in lines
    assert LEBREAU_ROW in lines

    game._end_turn()
    lines = rows(game, samurai)
    assert f"Cannot Block — Red Mage (1-003C) · Until end of turn {turn + 1}" in lines
    assert "Brave — Red Mage (1-003C) · Permanent (no expiry)" in lines
    game._end_turn()
    lines = rows(game, samurai)
    assert not any("Cannot Block" in line for line in lines)
    assert "Brave — Red Mage (1-003C) · Permanent (no expiry)" in lines
    assert samurai.temporary_keywords == {"Brave": NO_EXPIRY}


def test_regrant_refreshes_single_keyword_row():
    game = make_game()
    samurai = put(game, "1-014C")
    first = effect_from(game, put(game, "1-003C"))._wrap_target(samurai)
    first.grant_keyword("Cannot Block")
    effect_from(game, put(game, "1-049C"))._wrap_target(samurai).grant_keyword(
        "Cannot Block", "end_of_next_turn"
    )
    (row,) = rows(game, samurai)
    assert row.startswith("Cannot Block — Time Mage (1-049C) · Until end of turn")


def test_other_temporary_effects_have_provenance_and_expire():
    game = make_game()
    samurai = put(game, "1-014C")
    attacker = put(game, "1-014C", player=1)
    source = put(game, "1-003C")
    target = effect_from(game, source)._wrap_target(samurai)
    target.prevent_break()
    target.prevent_next_damage()
    target.allow_attack_twice()
    target.force_block(effect_from(game, source)._wrap_target(attacker))
    target.set_named_element("Water")
    lines = rows(game, samurai)
    suffix = " — Red Mage (1-003C) · Until end of turn"
    for what in (
        "Cannot be broken",
        "Next damage becomes 0",
        "Can attack 2 times",
        "Must block Samurai",
        "Element becomes Water",
    ):
        assert what + suffix in lines
    assert game.elements_of(samurai) == ("Water",)
    game._end_turn()
    assert rows(game, samurai) == []
    assert samurai.effect_records == []


def test_suppression_row_hides_granted_keywords_like_has_keyword():
    game = make_game()
    samurai = put(game, "1-014C")
    target = effect_from(game, put(game, "1-003C"))._wrap_target(samurai)
    target.grant_keyword("Haste")
    target.suppress_abilities()
    assert not has_keyword(samurai, "Haste", game.state.turn, game)
    assert rows(game, samurai) == [
        "Loses all abilities — Red Mage (1-003C) · Until end of turn"
    ]


def test_temporary_forward_conversion_records_power_and_type():
    game = make_game()
    dragon = put(game, "4-124C")  # Green Dragon monster
    handler = get_registry().get("4-124C").activated.handler
    run_lua_effect(game, handler, 0, dragon)
    lines = rows(game, dragon)
    assert any(
        line.startswith(f"+{7000 - dragon.card.power} Power (becomes a Forward")
        for line in lines
    )
    assert "Is also a Forward — Green Dragon (4-124C) · Until end of turn" in lines
    assert_power_matches(game, dragon)
    game._end_turn()
    assert rows(game, dragon) == []


# ---------------------------------------------------------------- criterion 4
def test_static_keyword_grant_is_listed_printed_keyword_is_not():
    game = make_game()
    zangan = put(game, "1-188S")  # Tifa (cost <= 4) gains Haste
    tifa = put(game, "1-189S")  # cost 4, no printed Haste
    samurai = put(game, "1-014C")  # printed Brave, never attributed
    assert "Haste — Zangan (1-188S) · Always (while Zangan is in play)" in rows(
        game, tifa
    )
    (grant,) = [e for e in game.applied_effects(tifa) if e.kind == "keyword"]
    assert grant.duration == CONTINUOUS and grant.source_card is zangan.card
    assert has_keyword(tifa, "Haste", game.state.turn, game)
    assert has_keyword(samurai, "Brave", game.state.turn, game)
    assert rows(game, samurai) == []
    leave(game, 0, zangan)
    assert rows(game, tifa) == []
    assert not has_keyword(tifa, "Haste", game.state.turn, game)


def test_named_element_is_granted_row_printed_element_is_not():
    game = make_game()
    samurai = put(game, "1-014C")
    assert rows(game, samurai) == []
    mime = put(game, "1-173C")
    effect_from(game, mime)._wrap_target(mime).set_named_element("Ice")
    assert rows(game, mime) == [
        "Element becomes Ice — Mime (1-173C) · Until end of turn"
    ]
    assert game.elements_of(mime) == ("Ice",)


# ---------------------------------------------------------------- criterion 6
@pytest.mark.parametrize("case", ["continuous", "scaled", "temporary", "negative"])
def test_rows_match_engine_power_and_keywords(case):
    game = make_game()
    samurai = put(game, "1-014C")
    source = put(game, "1-003C")
    if case == "continuous":
        put(game, "1-030R")
    elif case == "scaled":
        put(game, "1-030R")
        samurai = put(game, "1-144R")
    elif case == "temporary":
        effect_from(game, source)._wrap_target(samurai).gain_power(2000)
        effect_from(game, source)._wrap_target(samurai).grant_keyword("Haste")
    else:
        effect_from(game, source)._wrap_target(samurai).gain_power(-3000)
    assert_power_matches(game, samurai)
    turn = game.state.turn
    for effect in game.applied_effects(samurai):
        if effect.kind == "keyword":
            assert has_keyword(samurai, effect.value, turn, game)
    assert game.applied_effects(samurai) or case == "scaled"
