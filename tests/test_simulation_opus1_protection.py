"""Opus I targeting/protection primitives (issue #34) on the real engine.

Covers the shared ``Game.is_protected_from`` protection model (opponent-only,
Summon-vs-ability ``unselectable_by`` rows, grants to another Card Name or
card type you control, ``effect_protection`` break/dull rows, the temporary
``Cannot Be Chosen`` grant), the opponent ``summon_cost_increase`` and the
cards that use them: Auron (1-002R), Dajh (1-017R), Serah (1-045R),
Terra (1-046H), Aerith (1-064R), Zidane (1-071L) and Guy (1-097H).
"""

from crystalvision.simulation.engine.abilities import (
    CANNOT_BE_CHOSEN,
    LuaEffectContext,
    LuaTarget,
    PermanentRef,
    activated_actions,
    has_keyword,
    run_lua_effect,
)
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent

from .test_simulation_opus1_low import (
    CARDS,
    add_backup,
    add_forward,
    enter_character,
    make_game,
    play_summon,
    select_permanent,
)
from .test_simulation_opus1_opponent_effects import activate, backup

ODIN = "1-124R"  # Summon: choose 1 Forward. Break it.
HECATONCHEIR = "1-117R"  # Summon: break a Backup of cost 3 or more
SHIVA = "1-038R"  # Summon: choose 1 Forward. Dull it and Freeze it.
TITAN = "1-110C"  # Summon: dull one of your Forwards
FAIRY = "1-170C"  # 2-cost Water Summon
SEPHIROTH = "1-186L"  # Forward: on enter, choose 1 Backup. Break it.
CHEMIST = "1-031C"  # Backup: on enter, choose 1 Forward. Dull it.
ORRAN = "1-034R"  # Backup Special: dull all Forwards opponent controls
SAMURAI = "1-014C"  # vanilla Fire Forward, cost 3
SAZH = "1-013H"  # Backup, cost 3
SNOW = "1-043H"
SNOW_ALT = "1-194S"
YUNA = "1-177R"  # Water Summons cost 1 less (cannot become 0)


def ref_of(game, permanent) -> PermanentRef:
    for index, player in enumerate(game.state.players):
        for zone in ("forwards", "backups", "monsters"):
            for slot, candidate in enumerate(getattr(player, zone)):
                if candidate is permanent:
                    return PermanentRef(index, zone, slot)
    raise AssertionError("permanent is not on the field")


def summon_candidates(game, controller, permanent) -> tuple:
    """Refs ``controller``'s Summon (Odin) may choose among ``permanent``."""
    ref = ref_of(game, permanent)
    return game.filter_target_refs(controller, (ref,), CARDS.get(ODIN))


def ability_candidates(game, controller, permanent, source=None) -> tuple:
    ref = ref_of(game, permanent)
    source = source or Permanent(CARDS.get(CHEMIST), entered_turn=0)
    return game.filter_target_refs(controller, (ref,), source)


def suppress(game, permanent) -> None:
    permanent.abilities_suppressed_turn = game.state.turn


# ---------------------------------------------------------------------------
# Shared primitive
# ---------------------------------------------------------------------------


def test_is_protected_from_unknown_controller_never_matches_opponent_only_rows():
    game = make_game()
    zidane = add_forward(game, 0, "1-071L")

    assert not game.is_protected_from(zidane, "choose", None, None)
    assert game.is_protected_from(zidane, "choose", None, 1)
    assert not game.is_protected_from(zidane, "choose", None, 0)
    # Choose protection is not break/dull protection.
    assert not game.is_protected_from(zidane, "break", None, 1)
    assert not game.is_protected_from(zidane, "dull", None, 1)


def test_rikku_any_player_protection_is_unchanged_by_opponent_flag():
    """1-201S has no ``opponent`` flag: even its controller cannot choose it."""
    game = make_game()
    rikku = add_forward(game, 0, "1-201S")
    add_backup(game, 0, YUNA)

    assert summon_candidates(game, 0, rikku) == ()
    assert summon_candidates(game, 1, rikku) == ()
    assert ability_candidates(game, 1, rikku) == (ref_of(game, rikku),)


def test_temporary_cannot_be_chosen_grant_blocks_everyone_until_turn_end():
    game = make_game()
    forward = add_forward(game, 0, SAMURAI)
    LuaTarget(game, forward, 0).grant_keyword(CANNOT_BE_CHOSEN)

    assert summon_candidates(game, 0, forward) == ()
    assert summon_candidates(game, 1, forward) == ()
    assert ability_candidates(game, 1, forward) == ()

    game._end_turn()
    assert summon_candidates(game, 1, forward) == (ref_of(game, forward),)


# ---------------------------------------------------------------------------
# Auron 1-002R
# ---------------------------------------------------------------------------


def test_auron_backups_survive_opponent_summon_break_but_can_be_chosen():
    game = make_game()
    add_forward(game, 0, "1-002R")
    sazh = add_backup(game, 0, SAZH)
    select_permanent(game, sazh)

    play_summon(game, HECATONCHEIR, controller=1)

    assert sazh in game.state.players[0].backups
    assert "chooses" in "\n".join(game.state.log)  # still a legal choice
    assert "cannot break" in game.state.log[-1]


def test_auron_backups_survive_opponent_ability_break():
    game = make_game()
    add_forward(game, 0, "1-002R")
    sazh = add_backup(game, 0, SAZH)
    select_permanent(game, sazh)

    enter_character(game, SEPHIROTH, controller=1)

    assert sazh in game.state.players[0].backups


def test_auron_does_not_stop_own_breaks_forwards_or_opponent_backups():
    game = make_game()
    add_forward(game, 0, "1-002R")
    own = add_backup(game, 0, SAZH)
    select_permanent(game, own)
    play_summon(game, HECATONCHEIR, controller=0)
    assert own not in game.state.players[0].backups

    forward = add_forward(game, 0, SAMURAI)
    select_permanent(game, forward)
    play_summon(game, ODIN, controller=1)
    assert forward not in game.state.players[0].forwards

    theirs = add_backup(game, 1, SAZH)
    select_permanent(game, theirs)
    play_summon(game, HECATONCHEIR, controller=0)
    assert theirs not in game.state.players[1].backups


def test_auron_protection_ends_when_auron_leaves_or_loses_abilities():
    game = make_game()
    auron = add_forward(game, 0, "1-002R")
    sazh = add_backup(game, 0, SAZH)
    select_permanent(game, sazh)
    suppress(game, auron)
    play_summon(game, HECATONCHEIR, controller=1)
    assert sazh not in game.state.players[0].backups

    game = make_game()
    sazh = add_backup(game, 0, SAZH)
    select_permanent(game, sazh)
    play_summon(game, HECATONCHEIR, controller=1)
    assert sazh not in game.state.players[0].backups


# ---------------------------------------------------------------------------
# Dajh 1-017R
# ---------------------------------------------------------------------------


def test_dajh_protects_own_sazh_from_opponent_summons_and_abilities():
    game = make_game()
    add_backup(game, 0, "1-017R")
    sazh = add_backup(game, 0, SAZH)

    assert summon_candidates(game, 1, sazh) == ()
    assert ability_candidates(game, 1, sazh) == ()
    # Own Summons/abilities may still choose Sazh.
    assert summon_candidates(game, 0, sazh) == (ref_of(game, sazh),)
    assert ability_candidates(game, 0, sazh) == (ref_of(game, sazh),)

    select_permanent(game, sazh)
    play_summon(game, HECATONCHEIR, controller=1)
    assert sazh in game.state.players[0].backups


def test_dajh_does_not_protect_itself_other_backups_or_opponent_sazh():
    game = make_game()
    dajh = add_backup(game, 0, "1-017R")
    other = add_backup(game, 0, CHEMIST)
    their_sazh = add_backup(game, 1, SAZH)

    assert ability_candidates(game, 1, dajh) == (ref_of(game, dajh),)
    assert ability_candidates(game, 1, other) == (ref_of(game, other),)
    assert summon_candidates(game, 0, their_sazh) == (ref_of(game, their_sazh),)


def test_dajh_protection_needs_dajh_on_field_with_abilities():
    game = make_game()
    dajh = add_backup(game, 0, "1-017R")
    sazh = add_backup(game, 0, SAZH)
    suppress(game, dajh)
    assert summon_candidates(game, 1, sazh) == (ref_of(game, sazh),)

    game.state.players[0].backups.remove(dajh)
    game.state.turn += 1
    assert summon_candidates(game, 1, sazh) == (ref_of(game, sazh),)


# ---------------------------------------------------------------------------
# Serah 1-045R
# ---------------------------------------------------------------------------


def test_serah_protects_snow_from_opponent_abilities_only():
    game = make_game()
    add_backup(game, 0, "1-045R")
    snow = add_forward(game, 0, SNOW)
    select_permanent(game, snow)

    enter_character(game, CHEMIST, controller=1)
    assert not snow.dull
    assert ability_candidates(game, 1, snow) == ()

    # Opponent Summons can still choose Snow.
    play_summon(game, ODIN, controller=1)
    assert snow not in game.state.players[0].forwards


def test_serah_snow_choosable_by_own_abilities_and_every_snow_is_covered():
    game = make_game()
    add_backup(game, 0, "1-045R")
    snow = add_forward(game, 0, SNOW_ALT)

    assert ability_candidates(game, 0, snow) == (ref_of(game, snow),)
    assert ability_candidates(game, 1, snow) == ()


def test_serah_does_not_protect_herself_or_without_snow_controlled_by_her():
    game = make_game()
    serah = add_backup(game, 0, "1-045R")
    their_snow = add_forward(game, 1, SNOW)
    other = add_forward(game, 0, SAMURAI)

    assert ability_candidates(game, 1, serah) == (ref_of(game, serah),)
    assert ability_candidates(game, 1, other) == (ref_of(game, other),)
    assert ability_candidates(game, 0, their_snow) == (ref_of(game, their_snow),)

    game.state.players[0].backups.clear()
    snow = add_forward(game, 0, SNOW)
    assert ability_candidates(game, 1, snow) == (ref_of(game, snow),)


# ---------------------------------------------------------------------------
# Terra 1-046H
# ---------------------------------------------------------------------------


def test_terra_raises_only_the_opponent_summon_cost():
    game = make_game()
    odin = CARDS.get(ODIN)

    assert game.card_payment_spec(odin, player_index=1).required_total == 7
    terra = add_forward(game, 0, "1-046H")
    assert game.card_payment_spec(odin, player_index=1).required_total == 8
    assert game.card_payment_spec(odin, player_index=0).required_total == 7
    # Characters are not Summons.
    samurai = CARDS.get(SAMURAI)
    assert game.card_payment_spec(samurai, player_index=1).required_total == 3

    suppress(game, terra)
    assert game.card_payment_spec(odin, player_index=1).required_total == 7
    game.state.players[0].forwards.clear()
    game.state.turn += 1
    assert game.card_payment_spec(odin, player_index=1).required_total == 7


def test_terra_increase_combines_with_caster_reduction():
    game = make_game()
    add_backup(game, 1, YUNA)
    fairy = CARDS.get(FAIRY)
    assert game.card_payment_spec(fairy, player_index=1).required_total == 1

    add_forward(game, 0, "1-046H")
    assert game.card_payment_spec(fairy, player_index=1).required_total == 2


def test_terra_increase_blocks_casting_with_exactly_printed_cost():
    game = make_game()
    add_forward(game, 0, "1-046H")
    opponent = game.state.players[1]
    opponent.backups = [backup("Water", 1), backup("Water", 2)]
    spec = game.card_payment_spec(CARDS.get(FAIRY), player_index=1)
    assert not game.payment_options_for_spec(spec, player_index=1)

    opponent.backups.append(backup("Water", 3))
    assert game.payment_options_for_spec(spec, player_index=1)


def test_terra_cannot_be_chosen_by_opponent_summons_only():
    game = make_game()
    terra = add_forward(game, 0, "1-046H")

    assert summon_candidates(game, 1, terra) == ()
    assert ability_candidates(game, 1, terra) == (ref_of(game, terra),)
    assert summon_candidates(game, 0, terra) == (ref_of(game, terra),)

    select_permanent(game, terra)
    play_summon(game, ODIN, controller=1)
    assert terra in game.state.players[0].forwards


def test_terra_trance_gives_power_and_first_strike_until_end_of_turn():
    game = make_game()
    active = game.state.players[0]
    terra = add_forward(game, 0, "1-046H")
    active.backups = [backup("Ice", 1), backup("Ice", 2)]
    assert not [
        a for a in activated_actions(game) if a.ability_id.startswith("1-046H:")
    ]

    active.hand = [CARDS.get("1-046H")]
    activate(game, terra, special=True)

    assert [card.code for card in active.break_zone] == ["1-046H"]
    assert game.power_of(terra) == 9000
    assert has_keyword(terra, "First Strike", game.state.turn, game)
    game._end_turn()
    assert game.power_of(terra) == 6000
    assert not has_keyword(terra, "First Strike", game.state.turn, game)


# ---------------------------------------------------------------------------
# Aerith 1-064R
# ---------------------------------------------------------------------------


def test_aerith_enter_activates_up_to_three_other_own_backups():
    game = make_game()
    mine = [add_backup(game, 0, code, dull=True) for code in (SAZH, CHEMIST, ORRAN)]
    extra = add_backup(game, 0, "1-017R", dull=True)
    theirs = add_backup(game, 1, CHEMIST, dull=True)
    seen = []

    def chooser(current, controller, source, refs, min_count, max_count):
        seen.append((controller, refs, min_count, max_count))
        return refs[:max_count]

    game.ability_resolver.multi_target_selector = chooser
    aerith = enter_character(game, "1-064R", controller=0)
    aerith.dull = True

    controller, refs, min_count, max_count = seen[0]
    assert (controller, min_count, max_count) == (0, 0, 3)
    assert all(ref.player == 0 and ref.zone == "backups" for ref in refs)
    assert ref_of(game, aerith) not in refs
    assert [backup.dull for backup in mine] == [False, False, False]
    assert extra.dull
    assert theirs.dull


def test_aerith_enter_may_choose_no_backups():
    game = make_game()
    dulled = add_backup(game, 0, SAZH, dull=True)
    game.ability_resolver.multi_target_selector = lambda *_args: ()

    enter_character(game, "1-064R", controller=0)

    assert dulled.dull


def test_aerith_planet_protector_activates_and_shields_own_forwards():
    game = make_game()
    active = game.state.players[0]
    aerith = add_backup(game, 0, "1-064R")
    mine = [add_forward(game, 0, SAMURAI, dull=True), add_forward(game, 0, SNOW)]
    theirs = add_forward(game, 1, SAMURAI, dull=True)
    assert not [
        a for a in activated_actions(game) if a.ability_id.startswith("1-064R:")
    ]

    active.hand = [CARDS.get("1-064R")]
    activate(game, aerith, special=True)

    assert aerith.dull
    assert [forward.dull for forward in mine] == [False, False]
    assert theirs.dull
    for forward in mine:
        assert summon_candidates(game, 0, forward) == ()
        assert summon_candidates(game, 1, forward) == ()
        assert ability_candidates(game, 1, forward) == ()
        assert ability_candidates(game, 0, forward) == ()
    assert summon_candidates(game, 0, theirs) == (ref_of(game, theirs),)

    game._end_turn()
    assert summon_candidates(game, 1, mine[0]) == (ref_of(game, mine[0]),)


def test_aerith_planet_protector_does_not_cover_forwards_entering_later():
    game = make_game()
    aerith = add_backup(game, 0, "1-064R")
    game.state.players[0].hand = [CARDS.get("1-064R")]
    activate(game, aerith, special=True)

    later = add_forward(game, 0, SAMURAI)
    assert summon_candidates(game, 1, later) == (ref_of(game, later),)


# ---------------------------------------------------------------------------
# Zidane 1-071L
# ---------------------------------------------------------------------------


def test_zidane_cannot_be_chosen_by_opponent_summons_or_abilities():
    game = make_game()
    zidane = add_forward(game, 0, "1-071L")

    assert summon_candidates(game, 1, zidane) == ()
    assert ability_candidates(game, 1, zidane) == ()
    assert summon_candidates(game, 0, zidane) == (ref_of(game, zidane),)
    assert ability_candidates(game, 0, zidane) == (ref_of(game, zidane),)

    select_permanent(game, zidane)
    enter_character(game, CHEMIST, controller=1)
    assert not zidane.dull

    suppress(game, zidane)
    assert summon_candidates(game, 1, zidane) == (ref_of(game, zidane),)


def test_zidane_cannot_be_blocked_by_cost_four_or_more():
    game = make_game()
    zidane = add_forward(game, 0, "1-071L")
    three = add_forward(game, 1, SAMURAI)  # cost 3
    four = add_forward(game, 1, "1-097H")  # Guy, cost 4 (boundary)
    five = add_forward(game, 1, "1-002R")  # cost 5

    assert game._is_block_legal(zidane, three)
    assert not game._is_block_legal(zidane, four)
    assert not game._is_block_legal(zidane, five)


# ---------------------------------------------------------------------------
# Guy 1-097H
# ---------------------------------------------------------------------------


def test_guy_has_brave():
    assert get_registry().has_keyword("1-097H", "Brave")
    game = make_game()
    guy = add_forward(game, 0, "1-097H")
    assert has_keyword(guy, "Brave", game.state.turn, game)


def test_guy_cannot_become_dull_by_opponent_ability_or_summon():
    game = make_game()
    guy = add_forward(game, 0, "1-097H")
    select_permanent(game, guy)

    enter_character(game, CHEMIST, controller=1)
    assert not guy.dull

    play_summon(game, SHIVA, controller=1)
    assert not guy.dull
    assert guy.frozen  # Freeze is not dulling


def test_guy_resists_opponent_dull_all_but_other_forwards_dull():
    game = make_game()
    guy = add_forward(game, 1, "1-097H")
    other = add_forward(game, 1, SAMURAI)
    orran = Permanent(CARDS.get(ORRAN), entered_turn=0)
    game.state.players[0].backups.append(orran)

    run_lua_effect(game, get_registry().activated(ORRAN).handler, 0, orran)

    assert not guy.dull
    assert other.dull


def test_guy_can_be_dulled_by_own_effects_or_when_suppressed():
    game = make_game()
    guy = add_forward(game, 0, "1-097H")
    select_permanent(game, guy)
    play_summon(game, TITAN, controller=0)
    assert guy.dull

    guy.dull = False
    suppress(game, guy)
    context = LuaEffectContext(game, 1, CARDS.get(SHIVA))
    context._wrap_target(guy).dull()
    assert guy.dull
