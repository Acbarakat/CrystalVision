"""Focused regression coverage for the Opus I mid-complexity card slice."""

from dataclasses import replace

from crystalvision.simulation.engine.abilities import (
    ActivateAbility,
    CardBlocked,
    LuaTarget,
    PermanentRef,
    has_keyword,
    run_lua_effect,
)
from crystalvision.simulation.engine.actions import Attack, Block, PartyAttack, Pass
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent, Step


def _game():
    cards = load_card_database()
    filler = cards.get("1-105C")
    return Game(
        [[filler] * 30, [filler] * 30], seed=2, rules=GameRules(starting_hand=0)
    )


def test_titan_dulls_own_forward_and_prevents_effect_break_this_turn():
    cards = load_card_database()
    game = _game()
    titan = cards.get("1-110C")
    target = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [target]

    run_lua_effect(game, get_registry().handler(titan.code, "play"), 0, titan)
    game.break_permanent(game.state.players[0], target)

    assert target.dull
    assert target in game.state.players[0].forwards
    assert target.card not in game.state.players[0].break_zone


def test_onion_knight_targets_only_damaged_forward():
    cards = load_card_database()
    game = _game()
    undamaged = Permanent(cards.get("1-014C"), entered_turn=0)
    damaged = Permanent(cards.get("1-029C"), entered_turn=0, damage=1000)
    game.state.players[0].forwards = [undamaged, damaged]
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: refs[0]

    run_lua_effect(
        game,
        get_registry().handler("1-125R", "enter_field"),
        0,
        Permanent(cards.get("1-125R")),
    )

    assert undamaged.damage == 0
    assert damaged.damage == 6000


def test_gordon_prevents_exactly_the_next_damage_event():
    cards = load_card_database()
    game = _game()
    gordon = Permanent(cards.get("1-160H"), entered_turn=0)
    game.state.players[0].forwards = [gordon]
    LuaTarget(game, gordon).prevent_next_damage()

    assert game.deal_damage(gordon, 3000) == 0
    assert game.deal_damage(gordon, 1000) == 1000
    assert gordon.damage == 1000


def test_haste_and_first_strike_are_declared_for_assigned_cards():
    registry = get_registry()

    assert registry.has_keyword("1-147C", "First Strike")
    assert registry.has_keyword("1-148C", "Haste")
    assert not registry.has_keyword("1-147C", "Haste")


def test_lulu_and_ovelia_power_auras_apply_only_to_matching_forwards():
    cards = load_card_database()
    game = _game()
    lightning = Permanent(cards.get("1-147C"), entered_turn=0)
    water = Permanent(cards.get("1-165C"), entered_turn=0)
    knight = Permanent(cards.get("1-136C"), entered_turn=0)
    game.state.players[0].forwards = [lightning, water, knight]
    game.state.players[0].backups = [
        Permanent(cards.get("1-150R")),
        Permanent(cards.get("1-156C")),
    ]

    assert game.power_of(lightning) == lightning.card.power + 1000
    assert game.power_of(water) == water.card.power
    assert game.power_of(knight) == knight.card.power + 2000
    assert game.power_of(Permanent(cards.get("1-147C"))) == 6000


def test_ramza_and_tidus_scale_continuously_and_lulu_respects_controller():
    cards = load_card_database()
    game = _game()
    ramza = Permanent(cards.get("1-144R"), entered_turn=0)
    tidus = Permanent(cards.get("1-163L"), entered_turn=0)
    ally = Permanent(cards.get("1-014C"), entered_turn=0)
    enemy = Permanent(cards.get("1-147C"), entered_turn=0)
    game.state.players[0].forwards = [ramza, tidus, ally]
    game.state.players[0].backups = [Permanent(cards.get("1-150R"))]
    game.state.players[1].forwards = [enemy]

    assert game.power_of(ramza) == 7000
    assert game.power_of(tidus) == 9000
    assert game.power_of(ally) == ally.card.power
    assert game.power_of(enemy) == enemy.card.power


def test_woL_aura_adds_power_and_first_strike_to_standard_units_only():
    cards = load_card_database()
    game = _game()
    standard = Permanent(cards.get("1-014C"), entered_turn=0)
    knight = Permanent(cards.get("1-136C"), entered_turn=0)
    wol = Permanent(cards.get("1-155R"), entered_turn=0)
    game.state.players[0].forwards = [standard, knight, wol]

    assert game.power_of(standard) == standard.card.power + 2000
    assert game.power_of(knight) == knight.card.power
    assert has_keyword(standard, "First Strike", game.state.turn, game)


def test_ramza_shout_and_tidus_blitz_ace_apply_their_turn_effects():
    cards = load_card_database()
    game = _game()
    ramza = Permanent(cards.get("1-144R"), entered_turn=0)
    tidus = Permanent(cards.get("1-163L"), entered_turn=0)
    game.state.players[0].forwards = [ramza, tidus]
    game.state.players[0].damage_zone = [cards.get("1-014C"), cards.get("1-029C")]

    run_lua_effect(game, get_registry().activated("1-144R").handler, 0, ramza)
    run_lua_effect(game, get_registry().activated("1-163L").handler, 0, tidus)

    assert game.power_of(ramza) == 7000
    assert has_keyword(ramza, "Haste", game.state.turn, game)
    assert has_keyword(ramza, "First Strike", game.state.turn, game)
    assert has_keyword(tidus, "Brave", game.state.turn, game)
    assert tidus.attack_limit == 2


def test_shantotto_removes_all_forwards_from_game_and_gains_six_elements():
    cards = load_card_database()
    game = _game()
    own_forward = Permanent(cards.get("1-014C"), entered_turn=0)
    enemy_forward = Permanent(cards.get("1-029C"), entered_turn=0)
    shantotto = Permanent(cards.get("1-107L"), entered_turn=0)
    game.state.players[0].forwards = [own_forward, shantotto]
    game.state.players[1].forwards = [enemy_forward]

    assert game.elements_of(shantotto) == (
        "Earth",
        "Fire",
        "Ice",
        "Wind",
        "Lightning",
        "Water",
    )
    run_lua_effect(game, get_registry().handler("1-107L", "enter_field"), 0, shantotto)

    assert not game.state.players[0].forwards
    assert not game.state.players[1].forwards
    assert game.state.players[0].removed_from_game == [own_forward.card, shantotto.card]
    assert game.state.players[1].removed_from_game == [enemy_forward.card]
    assert game.elements_of(shantotto) == ("Earth",)


def test_geomancer_optional_bottom_choice_preserves_the_top_when_declined():
    cards = load_card_database()
    game = _game()
    geomancer = Permanent(cards.get("1-169C"), entered_turn=0)
    first, second = cards.get("1-014C"), cards.get("1-029C")
    game.state.players[0].backups = [geomancer]
    game.state.players[0].deck = [first, second]
    game.optional_selector = lambda *_args: False
    script = get_registry().activated("1-169C")

    run_lua_effect(game, script.handler, 0, geomancer)
    assert game.state.players[0].deck == [first, second]
    game.optional_selector = lambda *_args: True
    run_lua_effect(game, script.handler, 0, geomancer)
    assert game.state.players[0].deck == [second, first]


def test_yuna_replaces_character_break_zone_move_only_when_accepted():
    cards = load_card_database()
    game = _game()
    yuna = Permanent(cards.get("1-176H"), entered_turn=0)
    target = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [yuna, target]
    game.optional_selector = lambda *_args: True
    game.break_permanent(game.state.players[0], target)

    assert target.card not in game.state.players[0].break_zone
    assert target.card in game.state.players[0].removed_from_game

    second_target = Permanent(cards.get("1-029C"), entered_turn=0)
    game.state.players[0].forwards.append(second_target)
    game.optional_selector = lambda *_args: False
    game.break_permanent(game.state.players[0], second_target)
    assert second_target.card in game.state.players[0].break_zone
    assert second_target.card not in game.state.players[0].removed_from_game


def test_opponent_yuna_controls_removal_replacement_for_your_character():
    cards = load_card_database()
    game = _game()
    yuna = Permanent(cards.get("1-176H"), entered_turn=0)
    target = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [target]
    game.state.players[1].backups = [yuna]
    seen = []
    game.optional_selector = lambda _g, chooser, _permanent: (
        seen.append(chooser) or True
    )

    game.break_permanent(game.state.players[0], target)

    assert seen == [1]
    assert target.card not in game.state.players[0].break_zone
    assert target.card in game.state.players[0].removed_from_game


def test_yuna_bounces_a_forward_on_entry():
    cards = load_card_database()
    game = _game()
    yuna = Permanent(cards.get("1-176H"), entered_turn=0)
    target = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [yuna]
    game.state.players[1].forwards = [target]
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: next(
        ref for ref in refs if ref.player == 1
    )

    run_lua_effect(game, get_registry().handler("1-176H", "enter_field"), 0, yuna)

    assert target.card in game.state.players[1].hand
    assert target.card not in game.state.players[1].break_zone


def test_delita_block_trigger_boosts_blocker_and_not_attacker():
    cards = load_card_database()
    game = _game()
    blocker = Permanent(cards.get("1-113C"), entered_turn=0)
    attacker = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [attacker]
    game.state.players[1].forwards = [blocker]
    game.state.turn_player = 0
    game.ability_resolver.collect(game, CardBlocked(1, blocker, attacker))
    game.ability_resolver.resolve_all(game)

    assert blocker.power == blocker.card.power + 2000
    assert attacker.power == attacker.card.power


def test_leila_draws_only_after_its_unblocked_attack_damages_opponent():
    cards = load_card_database()
    game = _game()
    leila = Permanent(cards.get("1-179H"), entered_turn=0)
    game.state.players[0].forwards = [leila]
    game.state.players[0].deck = [cards.get("1-014C")]
    before = len(game.state.players[0].hand)

    game.apply(Attack(0))
    game.apply(Pass())

    assert len(game.state.players[0].hand) == before + 1
    assert game.state.players[1].damage == 1


def test_gilgamesh_can_attack_twice_after_morphing_ability():
    cards = load_card_database()
    game = _game()
    gilgamesh = Permanent(cards.get("1-128R"), entered_turn=0)
    game.state.players[0].forwards = [gilgamesh]
    ability = get_registry().activated("1-128R")
    assert ability is not None
    run_lua_effect(game, ability.handler, 0, gilgamesh)
    game.apply(Attack(0))
    game.apply(Pass())

    assert any(isinstance(action, Attack) for action in game.legal_actions())


def test_opponent_cannot_return_gilgamesh_to_hand():
    cards = load_card_database()
    game = _game()
    gilgamesh = Permanent(cards.get("1-207S"), entered_turn=0)
    game.state.players[0].forwards = [gilgamesh]

    from crystalvision.simulation.engine.abilities import LuaTarget

    LuaTarget(game, gilgamesh, controller=1).return_to_hand()

    assert gilgamesh in game.state.players[0].forwards
    assert gilgamesh.card not in game.state.players[0].hand


def test_serafie_returns_a_forward_from_each_break_zone():
    cards = load_card_database()
    game = _game()
    for player in game.state.players:
        player.hand.clear()
        player.break_zone = [cards.get("1-014C"), cards.get("1-004C")]

    run_lua_effect(
        game, get_registry().handler("1-109R", "enter_field"), 0, cards.get("1-109R")
    )

    assert [
        card.card_type for player in game.state.players for card in player.hand
    ] == ["Forward", "Forward"]
    assert all(len(player.break_zone) == 1 for player in game.state.players)


def test_mustadio_only_breaks_a_dull_forward():
    cards = load_card_database()
    game = _game()
    active = Permanent(cards.get("1-014C"), entered_turn=0)
    dull = Permanent(cards.get("1-029C"), entered_turn=0, dull=True)
    game.state.players[0].forwards = [active]
    game.state.players[1].forwards = [dull]

    run_lua_effect(
        game,
        get_registry().handler("1-118R", "enter_field"),
        0,
        Permanent(cards.get("1-118R")),
    )

    assert active in game.state.players[0].forwards
    assert (
        dull in game.state.players[1].break_zone
        or dull.card in game.state.players[1].break_zone
    )


def test_cloud_of_darkness_puts_unselected_forwards_in_break_zone_without_breaking():
    cards = load_card_database()
    game = _game()
    kept = [Permanent(cards.get("1-014C")), Permanent(cards.get("1-014C"))]
    removed = [Permanent(cards.get("1-029C")), Permanent(cards.get("1-029C"))]
    for index, player in enumerate(game.state.players):
        player.forwards = [kept[index], removed[index]]

    run_lua_effect(
        game,
        get_registry().handler("1-158H", "enter_field"),
        0,
        Permanent(cards.get("1-158H")),
    )

    for index, player in enumerate(game.state.players):
        assert player.forwards == [kept[index]]
        assert removed[index].card in player.break_zone
        assert not any("1-029C breaks" in line for line in game.state.log)


def test_lightning_forced_block_removes_pass_when_legal_blocker_exists():
    cards = load_card_database()
    game = _game()
    lightning = Permanent(cards.get("1-141L"), entered_turn=0)
    blocker = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [lightning]
    game.state.players[1].forwards = [blocker]
    LuaTarget(game, blocker).force_block(LuaTarget(game, lightning))

    game.apply(Attack(0))

    assert game.legal_actions() == [Block(0)]


def test_special_ability_discard_accepts_other_printing_with_same_name():
    cards = load_card_database()
    game = _game()
    cloud = Permanent(cards.get("1-182L"), entered_turn=0)
    game.state.players[0].forwards = [cloud]
    game.state.players[0].backups = [Permanent(cards.get("1-105C"), entered_turn=0)]
    game.state.players[0].hand = [cards.get("1-187S")]

    action = next(
        action
        for action in game.legal_actions()
        if getattr(action, "ability_id", "") == "1-182L:lua-activated"
    )
    payments = game.payment_options_for_action(action)

    assert payments
    assert all(payment.special_discard == 0 for payment in payments)


def test_lulu_can_sacrifice_a_backup_to_deal_5000():
    from dataclasses import replace

    cards = load_card_database()
    game = _game()
    lulu = Permanent(cards.get("1-149H"), entered_turn=0)
    fodder = Permanent(cards.get("1-105C"), entered_turn=0)
    target = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].backups = [lulu, fodder]
    game.state.players[1].forwards = [target]

    action = next(
        action
        for action in game.legal_actions()
        if getattr(action, "ability_id", "") == "1-149H:lua-activated"
    )
    payment = next(
        payment
        for payment in game.payment_options_for_action(action)
        if payment.sacrifice_backup == 1
    )
    game.apply(replace(action, payment=payment))

    assert fodder.card in game.state.players[0].break_zone
    assert lulu in game.state.players[0].backups and lulu.dull
    assert target.damage == 5000


def test_warrior_of_light_grants_first_strike_to_standard_unit_forward_only():
    cards = load_card_database()
    game = _game()
    standard = Permanent(cards.get("1-014C"), entered_turn=0)
    ordinary = Permanent(cards.get("1-001H"), entered_turn=0)
    source = Permanent(cards.get("1-155R"), entered_turn=0)
    game.state.players[0].forwards = [standard, ordinary, source]

    assert has_keyword(standard, "First Strike", game.state.turn, game)
    assert not has_keyword(ordinary, "First Strike", game.state.turn, game)


def test_minwu_prevents_damage_below_power_but_not_equal_power():
    cards = load_card_database()
    game = _game()
    target = Permanent(cards.get("1-014C"), entered_turn=0)
    minwu = Permanent(cards.get("1-171H"), entered_turn=0)
    game.state.players[0].forwards = [target]
    game.state.players[0].backups = [minwu]

    assert game.deal_damage(target, target.power - 1) == 0
    assert target.damage == 0
    assert game.deal_damage(target, target.power) == target.power
    assert target.damage == target.power


def test_cosmos_backup_can_produce_cp_of_any_element():
    cards = load_card_database()
    game = _game()
    game.state.players[0].backups = [
        Permanent(cards.get("1-183H"), entered_turn=0),
        *(Permanent(cards.get("1-105C"), entered_turn=0) for _ in range(3)),
    ]
    game.state.players[0].hand = [cards.get("1-014C")]

    payments = game.payment_options(0)

    assert payments
    assert any("Fire" in payment.backup_elements for payment in payments)


def test_opponent_targeting_must_choose_cecil_over_other_forwards():
    cards = load_card_database()
    game = _game()
    cecil = Permanent(cards.get("1-162R"), entered_turn=0)
    other = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[1].forwards = [other, cecil]
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: refs[0]

    run_lua_effect(
        game, get_registry().handler("1-143C", "play"), 0, cards.get("1-143C")
    )

    assert cecil.damage == 5000
    assert other.damage == 0


def test_opponent_targeting_can_choose_yaag_rosch_backup():
    cards = load_card_database()
    game = _game()
    other = Permanent(cards.get("1-105C"), entered_turn=0)
    yaag = Permanent(cards.get("1-174R"), entered_turn=0)
    game.state.players[1].backups = [other, yaag]
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: refs[0]

    run_lua_effect(
        game,
        get_registry().activated("PR-001").handler,
        0,
        Permanent(cards.get("PR-001"), entered_turn=0),
    )

    assert yaag.card in game.state.players[1].break_zone
    assert other in game.state.players[1].backups


def test_cecil_does_not_redirect_its_own_controller_targeting():
    cards = load_card_database()
    game = _game()
    cecil = Permanent(cards.get("1-162R"), entered_turn=0)
    other = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [cecil, other]
    refs = (
        PermanentRef(0, "forwards", 0),
        PermanentRef(0, "forwards", 1),
    )

    assert game.filter_target_refs(0, refs, None) == refs


def test_cid_raines_delayed_break_makes_opponent_discard():
    cards = load_card_database()
    game = _game()
    cid = Permanent(cards.get("1-192S"), entered_turn=0)
    target = Permanent(cards.get("1-132C"), entered_turn=0, dull=True)
    game.state.players[0].forwards = [cid]
    game.state.players[1].forwards = [target]
    game.state.players[1].hand = [cards.get("1-014C")]

    run_lua_effect(game, get_registry().handler("1-192S", "enter_field"), 0, cid)
    game._apply_rule_processes()

    assert target.card in game.state.players[1].break_zone
    assert not game.state.players[1].hand
    assert game.state.players[1].break_zone[-1] == cards.get("1-014C")


def test_rygdea_delayed_break_dulls_remaining_opponent_forward():
    cards = load_card_database()
    game = _game()
    rygdea = Permanent(cards.get("1-211S"), entered_turn=0)
    weak = Permanent(cards.get("1-132C"), entered_turn=0)
    survivor = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [rygdea]
    game.state.players[1].forwards = [weak, survivor]
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: next(
        ref for ref in refs if ref.player == 1
    )

    run_lua_effect(game, get_registry().handler("1-211S", "enter_field"), 0, rygdea)
    game._apply_rule_processes()

    assert weak.card in game.state.players[1].break_zone
    assert survivor.dull


def test_yuna_summon_trigger_is_optional_once_per_turn_and_controller_only():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    yuna = Permanent(cards.get("1-214S"), entered_turn=0)
    game.state.players[0].forwards = [yuna]
    game.state.players[0].deck = [cards.get("1-014C")] * 10
    summon = cards.get("1-023R")
    before = len(game.state.players[0].hand)

    game.cast_summon(game.state.players[0], summon, 0)
    assert yuna.dull
    assert len(game.state.players[0].hand) == before + 1

    yuna.dull = False
    game.cast_summon(game.state.players[0], summon, 0)
    assert len(game.state.players[0].hand) == before + 1

    yuna.dull = False
    game.state.turn_player = 1
    game.cast_summon(game.state.players[1], summon, 1)
    assert not yuna.dull


def test_lenne_activates_when_opponent_casts_a_summon():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 1
    lenne = Permanent(cards.get("1-215S"), entered_turn=0, dull=True)
    game.state.players[0].backups = [lenne]

    game.cast_summon(game.state.players[1], cards.get("1-023R"), 1)

    assert not lenne.dull


def test_tidus_draws_two_when_yuna_leaves_the_field():
    cards = load_card_database()
    game = _game()
    tidus = Permanent(cards.get("1-213S"), entered_turn=0)
    yuna = Permanent(cards.get("1-176H"), entered_turn=0)
    game.state.players[0].forwards = [tidus, yuna]
    game.state.players[0].deck = [cards.get("1-014C")] * 5

    before = len(game.state.players[0].hand)
    game.break_permanent(game.state.players[0], yuna)

    assert len(game.state.players[0].hand) == before + 2


def test_wakka_attack_scales_with_forward_count_and_status_reels_resets():
    cards = load_card_database()
    game = _game()
    wakka = Permanent(cards.get("1-216S"), entered_turn=0)
    ally = Permanent(cards.get("1-147C"), entered_turn=0)
    game.state.players[0].forwards = [wakka, ally]
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: next(
        ref for ref in refs if ref.player == 0 and ref.index == 1
    )

    run_lua_effect(game, get_registry().handler("1-216S", "attack"), 0, wakka)
    assert game.power_of(ally) == ally.card.power + 2000

    run_lua_effect(game, get_registry().activated("1-216S").handler, 0, wakka)
    assert game.power_of(ally) == 1000
    assert not has_keyword(ally, "First Strike", game.state.turn, game)


def test_rikku_conditional_power_and_target_protection():
    cards = load_card_database()
    game = _game()
    rikku = Permanent(cards.get("1-201S"), entered_turn=0)
    paine = Permanent(cards.get("1-199S"), entered_turn=0)
    yuna = Permanent(cards.get("1-177R"), entered_turn=0)
    game.state.players[0].forwards = [rikku]
    game.state.players[0].backups = [yuna]

    ref = PermanentRef(0, "forwards", 0)
    summon = cards.get("1-143C")
    assert game.power_of(rikku) == 8000
    assert game.filter_target_refs(1, (ref,), summon) == ()
    assert game.filter_target_refs(1, (ref,), None) == (ref,)

    game.state.players[0].forwards.append(paine)
    assert game.power_of(rikku) == 10000
    assert game.filter_target_refs(1, (ref,), None) == ()
    assert game.filter_target_refs(1, (ref,), summon) == ()


def test_emperor_searches_and_plays_another_emperor_dull():
    cards = load_card_database()
    game = _game()
    emperor = Permanent(cards.get("1-185H"), entered_turn=0)
    game.state.players[0].forwards = [emperor]
    game.state.players[0].deck = [cards.get("1-014C"), cards.get("1-185H")]
    game.optional_selector = lambda *_args: True

    game.break_permanent(game.state.players[0], emperor)

    assert [f.card.code for f in game.state.players[0].forwards] == ["1-185H"]
    assert game.state.players[0].forwards[0].dull


def test_onion_knight_returns_to_hand_and_plays_a_same_name_card():
    cards = load_card_database()
    game = _game()
    onion = Permanent(cards.get("1-181H"), entered_turn=0)
    game.state.players[0].forwards = [onion]
    game.state.players[0].hand = [cards.get("1-181H")]
    game.optional_selector = lambda *_args: True

    run_lua_effect(game, get_registry().activated("1-181H").handler, 0, onion)

    assert [f.card.code for f in game.state.players[0].forwards] == ["1-181H"]
    assert len(game.state.players[0].hand) == 1


def test_paine_draws_with_yuna_and_activates_backups_with_rikku():
    cards = load_card_database()
    game = _game()
    paine = Permanent(cards.get("1-199S"), entered_turn=0)
    rikku = Permanent(cards.get("1-201S"), entered_turn=0)
    yuna = Permanent(cards.get("1-177R"), entered_turn=0)
    first = Permanent(cards.get("1-105C"), entered_turn=0, dull=True)
    second = Permanent(cards.get("1-105C"), entered_turn=0, dull=True)
    game.state.players[0].forwards = [paine, rikku]
    game.state.players[0].backups = [yuna, first, second]
    game.state.players[0].deck = [cards.get("1-014C")]

    before = len(game.state.players[0].hand)
    run_lua_effect(game, get_registry().handler("1-199S", "enter_field"), 0, paine)

    assert len(game.state.players[0].hand) == before + 1
    assert not first.dull
    assert not second.dull


def test_golbez_plays_distinct_element_cost_two_forwards_without_auto():
    cards = load_card_database()
    game = _game()
    golbez = Permanent(cards.get("1-135L"), entered_turn=0)
    game.state.players[0].forwards = [golbez]
    game.state.players[0].deck = [
        cards.get("1-167C"),
        cards.get("1-005R"),
        cards.get("1-033C"),
        cards.get("1-069C"),
        cards.get("1-167C"),
    ]
    game.optional_selector = lambda *_args: True
    hand_before = len(game.state.players[0].hand)

    game.break_permanent(game.state.players[0], golbez)

    played = game.state.players[0].forwards
    assert len(played) == 4
    assert len({p.card.element for p in played}) == 4
    assert all(p.auto_abilities_suppressed for p in played)
    assert len(game.state.players[0].hand) == hand_before


def test_exdeath_suppresses_ex_burst_from_its_own_attack_damage():
    cards = load_card_database()
    for use_exdeath in (True, False):
        game = _game()
        game.state.turn_player = 0
        attacker = Permanent(
            cards.get("1-122H") if use_exdeath else cards.get("1-014C"),
            entered_turn=0,
        )
        other = Permanent(cards.get("1-033C"), entered_turn=0)
        game.state.players[0].forwards = [attacker, other]
        game.state.players[1].deck = [cards.get("1-143C")] + [cards.get("1-105C")] * 10
        game.ex_burst_selector = lambda *_args: True
        game.ability_resolver.target_selector = lambda _g, _p, _s, refs: refs[0]

        game.apply(Attack(0))
        game.apply(Pass())

        assert attacker.damage == (0 if use_exdeath else 5000)


def test_cloud_grants_attacking_forward_power_and_lightning_dulls():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    cloud = Permanent(cards.get("1-187S"), entered_turn=0)
    attacker = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [cloud, attacker]

    game.apply(Attack(1))

    assert game.power_of(attacker) == attacker.card.power + 1000

    game = _game()
    game.state.turn_player = 0
    lightning = Permanent(cards.get("1-210S"), entered_turn=0)
    blocker = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [lightning]
    game.state.players[1].forwards = [blocker]

    game.apply(Attack(0))
    game.apply(Pass())

    assert blocker.dull


def test_snow_dulls_a_forward_when_blocking():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    snow = Permanent(cards.get("1-194S"), entered_turn=0)
    attacker = Permanent(cards.get("1-014C"), entered_turn=0)
    bystander = Permanent(cards.get("1-029C"), entered_turn=0)
    game.state.players[0].forwards = [attacker]
    game.state.players[1].forwards = [snow, bystander]
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: next(
        ref for ref in refs if ref.player == 0
    )

    game.ability_resolver.collect(game, CardBlocked(1, snow, attacker))
    game.ability_resolver.resolve_all(game)

    assert attacker.dull


def test_real_category_and_control_cost_reductions():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    game.state.players[0].forwards = [
        Permanent(cards.get("1-029C"), entered_turn=0),  # VII
        Permanent(cards.get("1-199S"), entered_turn=0),  # X
        Permanent(cards.get("1-192S"), entered_turn=0),  # XIII
    ]
    game.state.players[0].backups = [Permanent(cards.get("1-177R"))]

    assert game.card_payment_spec(cards.get("1-187S")).required_total == 5
    assert game.card_payment_spec(cards.get("1-213S")).required_total == 5
    assert game.card_payment_spec(cards.get("1-210S")).required_total == 5
    assert game.card_payment_spec(cards.get("1-170C")).required_total == 1
    assert game.card_payment_spec(cards.get("1-172C")).required_total == 1


def test_ultimecia_dulls_other_forwards_and_freezes_them():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    existing = game.deploy_card(game.state.players[0], cards.get("1-119C"))
    ultimecia = game.deploy_card(game.state.players[0], cards.get("1-152L"))
    later = game.deploy_card(game.state.players[0], cards.get("1-131R"))

    assert existing.dull
    assert later.dull
    assert not ultimecia.dull

    run_lua_effect(game, get_registry().activated("1-152L").handler, 0, ultimecia)

    assert existing.frozen
    assert later.frozen
    assert not ultimecia.frozen


def test_cait_sith_slots_only_hits_active_opposing_forwards_when_deck_card_is_forward():
    cards = load_card_database()
    game = _game()
    cait = Permanent(cards.get("1-131R"), entered_turn=0)
    active = Permanent(cards.get("1-119C"), entered_turn=0)
    dulled = Permanent(cards.get("1-119C"), entered_turn=0, dull=True)
    game.state.players[0].forwards = [cait]
    game.state.players[1].forwards = [active, dulled]
    game.state.players[0].deck = [cards.get("1-119C")] + [cards.get("1-105C")] * 5
    game.ability_resolver.target_selector = lambda *_args: None

    run_lua_effect(game, get_registry().activated("1-131R").handler, 0, cait)

    assert active.damage == 7000
    assert dulled.damage == 0


def test_wakka_water_aura_only_boosts_water_forwards():
    cards = load_card_database()
    game = _game()
    wakka = Permanent(cards.get("1-180R"), entered_turn=0)
    water = Permanent(cards.get("1-151R"), entered_turn=0)
    earth = Permanent(cards.get("1-119C"), entered_turn=0)
    game.state.players[0].backups = [wakka]
    game.state.players[0].forwards = [water, earth]

    assert game.power_of(water) == water.card.power + 1000
    assert game.power_of(earth) == earth.card.power


def test_alma_cost_reduction_requires_ovelIa_on_the_field():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    assert game.card_payment_spec(cards.get("1-153C")).required_total == 3

    game.state.players[0].backups = [Permanent(cards.get("1-156C"))]
    assert game.card_payment_spec(cards.get("1-153C")).required_total == 2


def _find_activation(game, code):
    return next(
        (
            action
            for action in game.legal_actions()
            if isinstance(action, ActivateAbility)
            and action.ability_id.startswith(f"{code}:")
        ),
        None,
    )


def test_delita_entry_breaks_another_character_you_control():
    cards = load_card_database()
    game = _game()
    ally = Permanent(cards.get("1-029C"), entered_turn=0)
    game.state.players[0].forwards = [ally]
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: refs[0]

    delita = game.deploy_card(game.state.players[0], cards.get("1-112R"))

    assert ally not in game.state.players[0].forwards
    assert ally.card in game.state.players[0].break_zone
    assert delita in game.state.players[0].forwards


def test_delita_northswains_strike_is_block_response_only_and_breaks_blocker():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    delita = Permanent(cards.get("1-112R"), entered_turn=0)
    blocker = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [delita]
    game.state.players[1].forwards = [blocker]
    game.state.players[0].backups = [Permanent(cards.get("1-105C"), entered_turn=0)]
    game.state.players[0].hand = [cards.get("1-113C")]  # a card named Delita

    game.apply(Attack(0))
    assert game.state.step is Step.BLOCKER_DECLARATION
    assert _find_activation(game, "1-112R") is None

    game.apply(Block(0))
    assert game.state.step is Step.BLOCK_RESPONSE
    assert game.state.block_response_player == 0
    ability = _find_activation(game, "1-112R")
    assert ability is not None
    payment = game.payment_options_for_action(ability, game.decision_player)[0]
    assert payment.special_discard is not None

    game.apply(replace(ability, payment=payment))

    assert blocker not in game.state.players[1].forwards
    assert blocker.card in game.state.players[1].break_zone
    game.apply(Pass())
    # CR v3.3 10.1.3.2 + 10.1.4.1/.2, FAQ [6-088L]: Delita stays blocked after
    # its blocker is broken, so it deals no damage to the player.
    assert game.state.players[1].damage == 0


def test_delita_northswains_strike_needs_a_same_name_discard():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    delita = Permanent(cards.get("1-112R"), entered_turn=0)
    game.state.players[0].forwards = [delita]
    game.state.players[1].forwards = [Permanent(cards.get("1-014C"), entered_turn=0)]
    game.state.players[0].backups = [Permanent(cards.get("1-105C"), entered_turn=0)]
    game.state.players[0].hand = []

    game.apply(Attack(0))
    game.apply(Block(0))

    # Nobody can respond, so combat resolves and the turn player is back in
    # the Attack Declaration Step (CR 10.1.4.6).
    assert game.state.step is Step.ATTACK_DECLARATION
    assert game.state.players[0].hand == []


def test_vaan_entry_and_party_attack_draw_then_discard():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    game.state.players[0].deck = [cards.get("1-014C")] + [cards.get("1-105C")] * 5
    game.state.players[0].hand = []

    vaan = game.deploy_card(game.state.players[0], cards.get("1-154R"))
    assert len(game.state.players[0].hand) == 1
    vaan.entered_turn = 0

    ally = Permanent(cards.get("1-167C"), entered_turn=0)  # Water
    game.state.players[0].forwards = [vaan, ally]
    game.state.players[0].hand = []
    hand_before = len(game.state.players[0].hand)

    game.apply(PartyAttack((0, 1)))

    assert len(game.state.players[0].hand) == hand_before
    assert len(game.state.players[0].break_zone) == 1


def test_vaan_does_not_draw_and_discard_on_a_solo_attack():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    vaan = Permanent(cards.get("1-154R"), entered_turn=0)
    ally = Permanent(cards.get("1-029C"), entered_turn=0)
    game.state.players[0].forwards = [vaan, ally]
    game.state.players[0].deck = [cards.get("1-105C")] * 5
    game.state.players[0].hand = []

    game.apply(Attack(0))

    assert game.state.players[0].hand == []
    assert game.state.players[0].break_zone == []


def test_knight_party_damage_prevention_only_protects_other_party_members():
    cards = load_card_database()

    protected = _game()
    protected.state.turn_player = 0
    other = Permanent(cards.get("1-167C"), entered_turn=0)  # Water
    knight = Permanent(cards.get("1-165C"), entered_turn=0)
    protected.state.players[0].forwards = [other, knight]
    protected.state.players[1].forwards = [
        Permanent(cards.get("1-147C"), entered_turn=0)
    ]
    protected.apply(PartyAttack((0, 1)))
    protected.apply(Block(0))

    assert other.damage == 0
    assert other in protected.state.players[0].forwards
    assert knight.damage == 0

    unprotected = _game()
    unprotected.state.turn_player = 0
    other = Permanent(cards.get("1-167C"), entered_turn=0)  # Water
    knight = Permanent(cards.get("1-165C"), entered_turn=0)
    unprotected.state.players[0].forwards = [knight, other]
    unprotected.state.players[1].forwards = [
        Permanent(cards.get("1-147C"), entered_turn=0)
    ]
    unprotected.apply(PartyAttack((0, 1)))
    unprotected.apply(Block(0))

    assert knight.damage == 6000
    assert knight not in unprotected.state.players[0].forwards
    assert other.damage == 0


def test_mime_names_an_element_at_attack_phase_start_and_draws_in_a_party():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    mime = Permanent(cards.get("1-173C"), entered_turn=0)
    ally = Permanent(cards.get("1-014C"), entered_turn=0)  # Fire
    game.state.players[0].forwards = [mime, ally]
    game.state.players[0].deck = [cards.get("1-105C")] * 5
    game.state.players[0].hand = []
    game.element_selector = lambda *_args: "Fire"
    party = PartyAttack((0, 1))

    assert party in game.legal_actions()
    assert mime.named_element is None
    game.apply(party)

    assert game.elements_of(mime) == ("Fire",)
    assert len(game.state.players[0].hand) == 1

    solo = _game()
    solo.state.turn_player = 0
    mime = Permanent(cards.get("1-173C"), entered_turn=0)
    solo.state.players[0].forwards = [mime]
    solo.state.players[0].deck = [cards.get("1-105C")] * 5
    solo.state.players[0].hand = []

    solo.apply(Attack(0))

    assert solo.elements_of(mime) == ("Fire",)
    assert solo.state.players[0].hand == []


def test_maqui_grants_first_strike_only_while_a_lightning_forward_attacks():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    attacker = Permanent(cards.get("1-147C"), entered_turn=0)
    maqui = Permanent(cards.get("1-209S"), entered_turn=0)
    game.state.players[0].forwards = [attacker]
    game.state.players[0].backups = [
        maqui,
        Permanent(cards.get("1-121C"), entered_turn=0),
    ]

    game.apply(Attack(0))

    assert game.state.step is Step.ATTACK_RESPONSE
    ability = _find_activation(game, "1-209S")
    assert ability is not None
    payment = game.payment_options_for_action(ability, game.decision_player)[0]
    game.apply(replace(ability, payment=payment))

    # Maqui's ability went on the stack; neither player can respond, so both
    # forfeit priority, it resolves (CR 11.1.7) and the step ends.
    assert maqui.dull
    assert has_keyword(attacker, "First Strike", game.state.turn, game)
    assert game.state.stack == []
    assert game.state.step is Step.BLOCKER_DECLARATION

    dry = _game()
    dry.state.turn_player = 0
    dry.state.players[0].forwards = [Permanent(cards.get("1-014C"), entered_turn=0)]
    dry.state.players[0].backups = [
        Permanent(cards.get("1-209S"), entered_turn=0),
        Permanent(cards.get("1-121C"), entered_turn=0),
    ]

    dry.apply(Attack(0))

    # Red Mage's ordinary 《雷》《ダル》 Haste ability is usable whenever its
    # controller has priority, so the attack response window still opens;
    # Maqui is not offered because no Lightning Forward is attacking.
    assert dry.state.step is Step.ATTACK_RESPONSE
    assert _find_activation(dry, "1-121C") is not None
    assert _find_activation(dry, "1-209S") is None
    dry.apply(Pass())
    assert dry.state.step is Step.BLOCKER_DECLARATION


def test_snow_vendetta_is_only_offered_while_snow_is_blocking():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    snow = Permanent(cards.get("1-194S"), entered_turn=0)
    attacker = Permanent(cards.get("1-014C"), entered_turn=0)
    game.state.players[0].forwards = [attacker]
    game.state.players[1].forwards = [snow]
    game.state.players[1].backups = [Permanent(cards.get("1-031C"), entered_turn=0)]
    game.state.players[1].hand = [cards.get("1-194S")]

    game.apply(Attack(0))
    assert _find_activation(game, "1-194S") is None

    game.apply(Block(0))

    assert game.state.step is Step.BLOCK_RESPONSE
    assert game.state.block_response_player == 1
    ability = _find_activation(game, "1-194S")
    assert ability is not None
    payment = game.payment_options_for_action(ability, game.decision_player)[0]
    game.apply(replace(ability, payment=payment))

    assert game.power_of(snow) == snow.card.power + 2000
    assert has_keyword(snow, "First Strike", game.state.turn, game)
    game.apply(Pass())
    assert attacker not in game.state.players[0].forwards

    other_blocker = _game()
    other_blocker.state.turn_player = 0
    snow = Permanent(cards.get("1-194S"), entered_turn=0)
    other_blocker.state.players[0].forwards = [
        Permanent(cards.get("1-014C"), entered_turn=0)
    ]
    other_blocker.state.players[1].forwards = [
        snow,
        Permanent(cards.get("1-113C"), entered_turn=0),
    ]
    other_blocker.state.players[1].backups = [
        Permanent(cards.get("1-031C"), entered_turn=0)
    ]
    other_blocker.state.players[1].hand = [cards.get("1-194S")]

    other_blocker.apply(Attack(0))
    other_blocker.apply(Block(1))

    assert _find_activation(other_blocker, "1-194S") is None


def test_tidus_attack_power_bonus_applies_only_to_water_forwards():
    cards = load_card_database()
    game = _game()
    game.state.turn_player = 0
    tidus = Permanent(cards.get("1-164R"), entered_turn=0)
    water_ally = Permanent(cards.get("1-154R"), entered_turn=0)
    fire_ally = Permanent(cards.get("1-029C"), entered_turn=0)
    game.state.players[0].forwards = [tidus, water_ally, fire_ally]
    water_before = game.power_of(water_ally)
    fire_before = game.power_of(fire_ally)

    game.apply(Attack(0))

    assert game.power_of(water_ally) == water_before + 1000
    assert game.power_of(fire_ally) == fire_before
