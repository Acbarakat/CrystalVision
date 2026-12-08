"""Opus I cast-history / cost slice: Sazh, Snow, Hope, Fang, Firion, Ninja, Tama.

Primitives (per-turn cast history, Card Name Summon cost reduction, generic
"discard 1 card from hand" cost, 《X》 cost, fourth activated ability) are
tested first, then each printed clause drives the real engine.
"""

from dataclasses import replace


from crystalvision.simulation.engine.abilities import (
    describe_activation,
    has_keyword,
    resolve_activation,
)
from crystalvision.simulation.engine.actions import Attack, Payment, PlayCard
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent, Phase

from tests.test_simulation_opus1_pure_lua import (
    activate,
    add_backup,
    add_forward,
    enter_character,
    lua_actions,
    make_backup,
    make_game,
    select_permanent,
)

CARDS = load_card_database("fftcg_data.csv")


def cast(game: Game, code: str, controller: int = 0) -> None:
    """Cast a Summon through the engine's own cast path.

    The copy has no card script, so only the cast itself (history, trigger
    window, stack) happens and the printed Summon effect does not interfere.
    """
    card = replace(CARDS.get(code), code=f"T-CAST-{code}")
    game.cast_summon(game.state.players[controller], card, controller)


def end_turn(game: Game) -> None:
    game._end_turn()


# ---------------------------------------------------------------- cast history
def test_cast_history_is_empty_until_a_summon_is_cast():
    game = make_game()
    assert not game.cast_this_turn(0, "Shiva")
    assert not game.cast_this_turn(0)
    cast(game, "1-038R")
    assert game.cast_this_turn(0, "Shiva")
    assert game.cast_this_turn(0)


def test_cast_history_matches_the_exact_card_name_and_any_printing():
    game = make_game()
    cast(game, "1-190S")  # Bahamut Fury
    assert game.cast_this_turn(0, "Bahamut Fury")
    assert not game.cast_this_turn(0, "Bahamut")
    cast(game, "1-039C")  # a different printing named Shiva
    assert game.cast_this_turn(0, "shiva")


def test_cast_history_is_per_controller():
    game = make_game()
    cast(game, "1-038R", controller=1)
    assert game.cast_this_turn(1, "Shiva")
    assert not game.cast_this_turn(0, "Shiva")


def test_cast_history_is_cleared_when_the_turn_ends():
    game = make_game()
    cast(game, "1-038R")
    end_turn(game)
    assert game.cast_history == []
    assert not game.cast_this_turn(0, "Shiva")
    assert not game.cast_this_turn(1, "Shiva")


def test_playing_a_summon_through_play_card_records_it():
    game = make_game()
    player = game.state.players[0]
    shiva = CARDS.get("1-038R")
    player.hand = [shiva]
    for index in range(3):
        player.backups.append(make_backup("Ice", f"T-ICE-{index}"))
    payment = game.payment_options(0)[0]
    game.apply(PlayCard(0, payment))
    assert game.cast_this_turn(0, "Shiva")
    assert not game.cast_this_turn(0, "Alexander")


# ------------------------------------------------- Summon cost reduction by name
def bahamut_total(game: Game, controller: int = 0) -> int:
    return game.card_payment_spec(CARDS.get("1-018L"), None, controller).required_total


def test_fang_reduces_bahamut_by_two():
    game = make_game()
    assert bahamut_total(game) == 9
    add_forward(game, 0, "1-020R")
    assert bahamut_total(game) == 7


def test_fang_does_not_reduce_other_summons():
    game = make_game()
    add_forward(game, 0, "1-020R")
    fury = game.card_payment_spec(CARDS.get("1-190S"), None, 0).required_total
    assert fury == CARDS.get("1-190S").cost
    shiva = game.card_payment_spec(CARDS.get("1-038R"), None, 0).required_total
    assert shiva == CARDS.get("1-038R").cost


def test_fang_reduction_is_for_its_controller_only_and_needs_fang_on_field():
    game = make_game()
    add_forward(game, 1, "1-020R")
    assert bahamut_total(game, 0) == 9
    assert bahamut_total(game, 1) == 7


def test_fang_reduction_cannot_make_the_cost_zero():
    game = make_game()
    add_forward(game, 0, "1-020R")
    for printed, expected in ((2, 1), (3, 1), (1, 1), (4, 2)):
        card = replace(CARDS.get("1-018L"), cost=printed)
        assert game.card_payment_spec(card, None, 0).required_total == expected


def test_two_fangs_stack_but_still_floor_at_one():
    game = make_game()
    add_forward(game, 0, "1-020R")
    add_forward(game, 0, "1-020R")
    assert bahamut_total(game) == 5
    card = replace(CARDS.get("1-018L"), cost=3)
    assert game.card_payment_spec(card, None, 0).required_total == 1


def test_fang_reduction_applies_to_real_payment():
    game = make_game()
    player = game.state.players[0]
    add_forward(game, 0, "1-020R")
    bahamut = CARDS.get("1-018L")
    player.hand = [bahamut]
    for index in range(7):
        player.backups.append(make_backup("Fire", f"T-FIRE-{index}"))
    seven = Payment(
        backups=tuple(range(7)),
        backup_elements=("Fire",) * 7,
        spent_cp=("Fire",) * 7,
    )
    six = Payment(
        backups=tuple(range(6)),
        backup_elements=("Fire",) * 6,
        spent_cp=("Fire",) * 6,
    )
    assert game.can_pay(bahamut, seven, 0)
    assert not game.can_pay(bahamut, six, 0)


# ------------------------------------------------------------------- Fang attack
def test_fang_gains_first_strike_when_it_attacks_until_end_of_turn():
    game = make_game()
    fang = add_forward(game, 0, "1-020R")
    assert not has_keyword(fang, "First Strike", game.state.turn, game)
    game.apply(Attack(0))
    assert has_keyword(fang, "First Strike", game.state.turn, game)
    end_turn(game)
    assert not has_keyword(fang, "First Strike", game.state.turn, game)


def test_fang_has_no_first_strike_without_attacking():
    game = make_game()
    fang = add_forward(game, 0, "1-020R")
    other = add_forward(game, 0, "1-014C")
    assert not has_keyword(fang, "First Strike", game.state.turn, game)
    game.apply(Attack(1))
    assert not has_keyword(fang, "First Strike", game.state.turn, game)
    assert not has_keyword(other, "First Strike", game.state.turn, game)


# -------------------------------------------------------------------------- Snow
def snow_attack(cast_code: str | None = None, cast_by: int = 0):
    game = make_game()
    snow = add_forward(game, 0, "1-043H")
    own = add_forward(game, 0, "1-014C")
    enemy = add_forward(game, 1, "1-014C")
    other_enemy = add_forward(game, 1, "1-014C")
    select_permanent(game, enemy)
    if cast_code:
        cast(game, cast_code, cast_by)
    game.apply(Attack(0))
    return game, snow, own, enemy, other_enemy


def test_snow_dulls_the_chosen_opposing_forward():
    _game, _snow, own, enemy, other_enemy = snow_attack()
    assert enemy.dull
    assert not enemy.frozen
    assert not own.dull
    assert not other_enemy.dull


def test_snow_also_freezes_it_after_casting_shiva():
    _game, _snow, own, enemy, other_enemy = snow_attack("1-038R")
    assert enemy.dull and enemy.frozen
    assert not other_enemy.frozen
    assert not own.frozen


def test_snow_shiva_by_any_printing_counts_but_other_summons_do_not():
    _g, _s, _o, enemy, _e = snow_attack("1-039C")
    assert enemy.frozen
    _g, _s, _o, enemy, _e = snow_attack("1-061R")
    assert enemy.dull and not enemy.frozen


def test_snow_ignores_an_opponents_shiva():
    _g, _s, _o, enemy, _e = snow_attack("1-038R", cast_by=1)
    assert enemy.dull and not enemy.frozen


def test_snow_shiva_cast_on_an_earlier_turn_does_not_count():
    game = make_game()
    snow = add_forward(game, 0, "1-043H")
    enemy = add_forward(game, 1, "1-014C")
    select_permanent(game, enemy)
    cast(game, "1-038R")
    game.state.turn += 2  # same seat's later turn
    snow.entered_turn = 0
    game.apply(Attack(0))
    assert enemy.dull and not enemy.frozen


def test_snow_with_no_opposing_forward_is_a_no_op():
    game = make_game()
    add_forward(game, 0, "1-043H")
    own = add_forward(game, 0, "1-014C")
    cast(game, "1-038R")
    game.apply(Attack(0))
    assert not own.dull and not own.frozen


def test_snow_trigger_is_attack_only_not_on_other_forwards():
    game = make_game()
    add_forward(game, 0, "1-043H")
    attacker = add_forward(game, 0, "1-014C")
    enemy = add_forward(game, 1, "1-014C")
    select_permanent(game, enemy)
    game.apply(Attack(1))
    assert attacker.dull is False  # Brave Samurai
    assert not enemy.dull


# -------------------------------------------------------------------------- Hope
def hope_setup(backup_count=2):
    game = make_game()
    mine = [add_backup(game, 0, dull=True) for _ in range(backup_count)]
    theirs = add_backup(game, 1, dull=True)
    if mine:
        select_permanent(game, mine[0])
    return game, mine, theirs


def test_hope_activates_only_the_chosen_backup():
    game, mine, theirs = hope_setup()
    enter_character(game, "1-082R", 0)
    assert not mine[0].dull
    assert mine[1].dull
    assert theirs.dull


def test_hope_never_activates_an_opponents_backup():
    game, mine, theirs = hope_setup()
    select_permanent(game, theirs)  # not an offered choice
    enter_character(game, "1-082R", 0)
    assert theirs.dull
    assert [b.dull for b in mine].count(False) <= 1


def test_hope_activates_all_own_backups_after_casting_alexander():
    game, mine, theirs = hope_setup(3)
    cast(game, "1-061R")
    enter_character(game, "1-082R", 0)
    assert all(not backup.dull for backup in mine)
    assert theirs.dull


def test_hope_ignores_an_opponents_alexander_and_other_summons():
    game, mine, _theirs = hope_setup()
    cast(game, "1-061R", controller=1)
    cast(game, "1-038R")
    enter_character(game, "1-082R", 0)
    assert [b.dull for b in mine] == [False, True]


def test_hope_alexander_from_a_previous_turn_does_not_count():
    game, mine, _theirs = hope_setup()
    cast(game, "1-061R")
    end_turn(game)
    end_turn(game)
    for backup in mine:
        backup.dull = True
    select_permanent(game, mine[0])
    enter_character(game, "1-082R", 0)
    assert [b.dull for b in mine] == [False, True]


def test_hope_without_backups_does_nothing():
    game = make_game()
    cast(game, "1-061R")
    hope = enter_character(game, "1-082R", 0)
    assert hope in game.state.players[0].forwards
    assert game.state.players[0].backups == []


# -------------------------------------------------------------------------- Sazh
def sazh_setup():
    game = make_game()
    sazh = add_backup(game, 0, "1-013H")
    target = add_forward(game, 1, "1-014C")
    select_permanent(game, target)
    return game, sazh, target


def test_sazh_deals_2000_and_dulls_and_freezes_itself():
    game, sazh, target = sazh_setup()
    activate(game, sazh)
    assert target.damage == 2000
    assert sazh.dull and sazh.frozen


def test_sazh_deals_4000_after_casting_brynhildr():
    game, sazh, target = sazh_setup()
    cast(game, "1-023R")
    activate(game, sazh)
    assert target.damage == 4000
    assert sazh.frozen


def test_sazh_ignores_other_summons_and_opponents_brynhildr():
    game, sazh, target = sazh_setup()
    cast(game, "1-038R")
    cast(game, "1-023R", controller=1)
    activate(game, sazh)
    assert target.damage == 2000


def test_sazh_brynhildr_from_an_earlier_turn_does_not_count():
    game, sazh, target = sazh_setup()
    cast(game, "1-023R")
    end_turn(game)
    end_turn(game)
    game.state.phase = Phase.MAIN_1
    sazh.dull = False
    activate(game, sazh)
    assert target.damage == 2000


def test_sazh_can_target_its_controllers_forward():
    game, sazh, _target = sazh_setup()
    own = add_forward(game, 0, "1-014C")
    select_permanent(game, own)
    activate(game, sazh)
    assert own.damage == 2000


def test_sazh_requires_an_active_source():
    game, sazh, _target = sazh_setup()
    sazh.dull = True
    assert lua_actions(game, sazh, ":lua-activated") == []


def test_sazh_still_freezes_itself_with_no_forward_to_damage():
    game = make_game()
    sazh = add_backup(game, 0, "1-013H")
    activate(game, sazh)
    assert sazh.dull and sazh.frozen


def test_sazh_does_not_activate_in_its_controllers_next_active_phase():
    game, sazh, _target = sazh_setup()
    activate(game, sazh)
    end_turn(game)  # opponent's turn: the freeze persists
    assert sazh.dull and sazh.frozen
    end_turn(game)  # Sazh's controller: Active Phase skips Sazh
    assert sazh.dull and not sazh.frozen
    end_turn(game)
    end_turn(game)  # the following Active Phase activates it again
    assert not sazh.dull


# ------------------------------------------------------------------------ Firion
def firion_setup(backup_count):
    game = make_game()
    firion = add_forward(game, 0, "1-022R")
    backups = [make_backup("Fire", f"T-FIRE-{i}") for i in range(backup_count)]
    game.state.players[0].backups.extend(backups)
    return game, firion, backups


def test_firion_registers_four_activated_abilities_in_printed_order():
    registry = get_registry()
    ids = [a.id for a in registry.activations("1-022R")]
    assert ids == [
        "1-022R:lua-activated",
        "1-022R:lua-activated2",
        "1-022R:lua-activated3",
        "1-022R:lua-activated4",
    ]
    card = CARDS.get("1-022R")
    effects = [describe_activation(i, card).effect for i in ids]
    assert effects == [
        "Firion gains First Strike until the end of the turn.",
        "Firion gains Brave until the end of the turn.",
        "Choose 1 Forward. Deal it 1000 damage.",
        "Firion gains +1000 power until the end of the turn.",
    ]
    costs = [describe_activation(i, card).cost for i in ids]
    assert costs == ["[1]", "[1]", "[2]", "[2]"]


def test_firion_first_strike_for_one_cp_until_end_of_turn():
    game, firion, backups = firion_setup(1)
    activate(game, firion, ":lua-activated")
    assert backups[0].dull
    assert has_keyword(firion, "First Strike", game.state.turn, game)
    assert not has_keyword(firion, "Brave", game.state.turn, game)
    end_turn(game)
    assert not has_keyword(firion, "First Strike", game.state.turn, game)


def test_firion_brave_for_one_cp_until_end_of_turn():
    game, firion, backups = firion_setup(1)
    activate(game, firion, ":lua-activated2")
    assert backups[0].dull
    assert has_keyword(firion, "Brave", game.state.turn, game)
    assert not has_keyword(firion, "First Strike", game.state.turn, game)
    end_turn(game)
    assert not has_keyword(firion, "Brave", game.state.turn, game)


def test_firion_deals_1000_to_a_chosen_forward_for_two_cp():
    game, firion, backups = firion_setup(2)
    enemy = add_forward(game, 1, "1-014C")
    select_permanent(game, enemy)
    activate(game, firion, ":lua-activated3")
    assert enemy.damage == 1000
    assert all(backup.dull for backup in backups)
    assert not firion.dull


def test_firion_gains_1000_power_for_two_cp_until_end_of_turn():
    game, firion, backups = firion_setup(2)
    base = game.power_of(firion)
    activate(game, firion, ":lua-activated4")
    assert game.power_of(firion) == base + 1000
    assert all(backup.dull for backup in backups)
    end_turn(game)
    assert game.power_of(firion) == base


def test_firion_two_cp_abilities_need_two_cp_and_one_cp_abilities_need_one():
    game, firion, _backups = firion_setup(1)
    add_forward(game, 1, "1-014C")
    assert lua_actions(game, firion, ":lua-activated")
    assert lua_actions(game, firion, ":lua-activated2")
    assert lua_actions(game, firion, ":lua-activated3") == []
    assert lua_actions(game, firion, ":lua-activated4") == []


def test_firion_has_no_activations_without_cp():
    game, firion, _backups = firion_setup(0)
    add_forward(game, 1, "1-014C")
    for suffix in (":lua-activated", ":lua-activated2", ":lua-activated3"):
        assert lua_actions(game, firion, suffix) == []
    assert lua_actions(game, firion, ":lua-activated4") == []


def test_firion_abilities_can_be_repeated_and_stack_power():
    game, firion, _backups = firion_setup(4)
    base = game.power_of(firion)
    activate(game, firion, ":lua-activated4")
    activate(game, firion, ":lua-activated4")
    assert game.power_of(firion) == base + 2000


def test_firion_damage_can_hit_own_forward():
    game, firion, _backups = firion_setup(2)
    select_permanent(game, firion)
    activate(game, firion, ":lua-activated3")
    assert firion.damage == 1000


# ------------------------------------------------------------------------ Ninja
def ninja_setup(hand_codes=("1-014C",), wind=True):
    game = make_game()
    ninja = add_forward(game, 0, "1-078C")
    player = game.state.players[0]
    player.hand = [CARDS.get(code) for code in hand_codes]
    if wind:
        player.backups.append(make_backup("Wind", "T-WIND-1"))
    target = add_forward(game, 1, "1-014C")
    select_permanent(game, target)
    return game, ninja, target


def test_ninja_discards_a_card_pays_wind_and_deals_2000():
    game, ninja, target = ninja_setup(("1-014C", "1-105C"))
    player = game.state.players[0]
    action = lua_actions(game, ninja, ":lua-activated")[0]
    options = game.payment_options_for_action(action)
    assert {option.cost_discard for option in options} == {0, 1}
    payment = next(option for option in options if option.cost_discard == 1)
    resolve_activation(game, replace(action, payment=payment))
    assert target.damage == 2000
    assert [c.code for c in player.hand] == ["1-014C"]
    assert player.break_zone[-1].code == "1-105C"
    assert player.backups[0].dull


def test_ninja_needs_a_card_in_hand_to_discard():
    game, ninja, _target = ninja_setup(hand_codes=())
    assert lua_actions(game, ninja, ":lua-activated") == []


def test_ninja_needs_wind_cp():
    game, ninja, _target = ninja_setup(wind=False)
    assert lua_actions(game, ninja, ":lua-activated") == []
    game.state.players[0].backups.append(make_backup("Fire", "T-FIRE-1"))
    assert lua_actions(game, ninja, ":lua-activated") == []


def test_ninja_cost_discard_cannot_double_as_the_cp_discard():
    # One Wind card in hand and no backups: it cannot both pay 《Wind》 and be
    # the discarded cost card.
    game = make_game()
    ninja = add_forward(game, 0, "1-078C")
    wind_card = replace(CARDS.get("1-014C"), elements=("Wind",))
    game.state.players[0].hand = [wind_card]
    add_forward(game, 1, "1-014C")
    assert lua_actions(game, ninja, ":lua-activated") == []
    game.state.players[0].hand = [wind_card, CARDS.get("1-014C")]
    actions = lua_actions(game, ninja, ":lua-activated")
    assert actions
    for option in game.payment_options_for_action(actions[0]):
        assert option.cost_discard not in option.discards


def test_ninja_any_card_may_be_discarded_including_light_or_dark():
    game, ninja, target = ninja_setup(())
    dark = replace(CARDS.get("1-014C"), elements=("Dark",))
    game.state.players[0].hand = [dark]
    activate(game, ninja)
    assert target.damage == 2000
    assert game.state.players[0].hand == []


def test_ninja_rejects_payments_without_or_with_invalid_cost_discard():
    game, ninja, target = ninja_setup()
    action = lua_actions(game, ninja, ":lua-activated")[0]
    good = game.payment_options_for_action(action)[0]
    for bad in (
        replace(good, cost_discard=None),
        replace(good, cost_discard=5),
        replace(good, cost_discard=-1),
    ):
        assert not game.can_pay_action(action, bad)
    assert game.can_pay_action(action, good)
    assert target.damage == 0


def test_ninja_damages_a_chosen_forward_of_either_player():
    game, ninja, _target = ninja_setup()
    select_permanent(game, ninja)
    activate(game, ninja)
    assert ninja.damage == 2000


# -------------------------------------------------------------------------- Tama
def tama_setup(hand, backups=3):
    game = make_game()
    tama = add_backup(game, 0, "1-111C")
    player = game.state.players[0]
    player.hand = list(hand)
    for index in range(backups):
        player.backups.append(make_backup("Earth", f"T-EARTH-{index}"))
    return game, tama, player


def pay_x(game: Game, tama: Permanent, x: int) -> None:
    action = lua_actions(game, tama, ":lua-activated")[0]
    options = [
        option
        for option in game.payment_options_for_action(action)
        if len(option.spent_cp) == x and not option.discards
    ]
    assert options, f"no payment for X={x}"
    resolve_activation(game, replace(action, payment=options[0]))


def test_tama_x_two_plays_a_cost_two_character_and_breaks_tama():
    fw2 = replace(CARDS.get("1-014C"), code="T-FW2", name="FW2", cost=2)
    game, tama, player = tama_setup([fw2])
    pay_x(game, tama, 2)
    assert [p.card.code for p in player.forwards] == ["T-FW2"]
    assert tama not in player.backups
    assert tama.card in player.break_zone
    assert fw2 not in player.hand


def test_tama_x_bounds_the_cost_of_the_played_character():
    fw3 = replace(CARDS.get("1-014C"), code="T-FW3", name="FW3", cost=3)
    game, tama, player = tama_setup([fw3])
    pay_x(game, tama, 2)
    assert player.forwards == []
    assert fw3 in player.hand
    assert tama.card in player.break_zone  # costs are paid regardless


def test_tama_x_equal_to_cost_is_inclusive_and_plays_backups_and_monsters():
    bk = replace(CARDS.get("1-105C"), code="T-BK", name="BK", cost=2)
    game, tama, player = tama_setup([bk])
    pay_x(game, tama, 2)
    assert [p.card.code for p in player.backups][-1] == "T-BK"


def test_tama_x_zero_plays_a_cost_zero_character_only():
    zero = replace(CARDS.get("1-014C"), code="T-FW0", name="FW0", cost=0)
    one = replace(CARDS.get("1-014C"), code="T-FW1", name="FW1", cost=1)
    game, tama, player = tama_setup([one, zero], backups=0)
    action = lua_actions(game, tama, ":lua-activated")[0]
    options = game.payment_options_for_action(action)
    assert any(len(option.spent_cp) == 0 for option in options)
    pay_x(game, tama, 0)
    assert [p.card.code for p in player.forwards] == ["T-FW0"]
    assert one in player.hand


def test_tama_does_not_play_summons():
    summon = replace(CARDS.get("1-038R"), cost=1)
    game, tama, player = tama_setup([summon])
    pay_x(game, tama, 1)
    assert summon in player.hand
    assert player.forwards == []
    assert tama.card in player.break_zone


def test_tama_with_empty_hand_still_pays_its_cost():
    game, tama, player = tama_setup([])
    pay_x(game, tama, 0)
    assert tama.card in player.break_zone
    assert player.forwards == []


def test_tama_x_options_cover_zero_through_the_highest_hand_cost():
    hand = [replace(CARDS.get("1-014C"), code="T-FW3", name="FW3", cost=3)]
    game, tama, _player = tama_setup(hand)
    action = lua_actions(game, tama, ":lua-activated")[0]
    sizes = {len(o.spent_cp) for o in game.payment_options_for_action(action)}
    assert sizes == {0, 1, 2, 3}


def test_tama_requires_an_active_source_and_may_pay_x_with_any_element():
    game, tama, player = tama_setup([CARDS.get("1-014C")])
    tama.dull = True
    assert lua_actions(game, tama, ":lua-activated") == []
    tama.dull = False
    fire = Payment(backups=(1,), backup_elements=("Earth",), spent_cp=("Earth",))
    action = lua_actions(game, tama, ":lua-activated")[0]
    assert game.can_pay_action(action, fire)
    over = Payment(
        backups=(1, 2),
        backup_elements=("Earth", "Earth"),
        spent_cp=("Earth", "Earth"),
    )
    assert game.can_pay_action(action, over)
    assert not game.can_pay_action(
        action, Payment(spent_cp=("Earth",))
    )  # CP must come from a source


def test_discard_cost_and_x_cost_flags_are_per_ability():
    game = make_game()
    ninja = add_forward(game, 0, "1-078C")
    game.state.players[0].hand = [CARDS.get("1-014C")]
    game.state.players[0].backups.append(make_backup("Wind", "T-WIND-1"))
    add_forward(game, 1, "1-014C")
    spec = game.payment_spec_for_action(lua_actions(game, ninja, ":lua-activated")[0])
    assert spec.discard_cost and not spec.x_cost

    tama = add_backup(game, 0, "1-111C")
    spec = game.payment_spec_for_action(lua_actions(game, tama, ":lua-activated")[0])
    assert spec.x_cost and not spec.discard_cost


def test_cards_default_to_no_discard_or_x_cost_and_empty_payment_is_falsy():
    game = make_game()
    spec = game.card_payment_spec(CARDS.get("1-014C"), None, 0)
    assert not spec.discard_cost and not spec.x_cost
    assert not Payment()
    assert Payment(cost_discard=0)


# ------------------------------------------- printed-keyword detection (shared)
def test_printed_keywords_ignore_keywords_inside_ability_sentences():
    assert CARDS.get("1-014C").has_keyword("Brave")
    assert CARDS.get("1-087C").has_keyword("First Strike")
    for code, words in (
        ("1-020R", ("First Strike",)),
        ("1-022R", ("First Strike", "Brave", "Haste")),
        ("1-094R", ("First Strike",)),
    ):
        for word in words:
            assert not CARDS.get(code).has_keyword(word)
    stacked = replace(CARDS.get("1-014C"), text="Haste First Strike[[br]] Other text")
    assert stacked.has_keyword("Haste") and stacked.has_keyword("First Strike")
    assert not stacked.has_keyword("Brave")
    # Rows wrapped in inline HTML still expose their printed keywords.
    html = CARDS.get("3-114C")
    assert html.has_keyword("Haste") and html.has_keyword("First Strike")
    assert CARDS.get("20-038H").has_keyword("Back Attack")
    assert not CARDS.get("20-038H").has_keyword("Haste")
