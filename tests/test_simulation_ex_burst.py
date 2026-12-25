"""EX Burst timing and starter-card script coverage."""

from crystalvision.simulation.engine.abilities import (
    CardEnteredField,
    activated_actions,
    has_keyword,
    resolve_activation,
    run_lua_effect,
)
from crystalvision.simulation.engine.cards import Card, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent

CARDS = load_card_database()


def make_game(**kwargs):
    filler = CARDS.get("1-014C")
    return Game(
        [[filler] * 20, [filler] * 20],
        rules=kwargs.pop("rules", GameRules(starting_hand=0)),
        auto_start=False,
        **kwargs,
    )


def add_forward(game, player_index=0, code="1-014C", *, dull=False):
    permanent = Permanent(CARDS.get(code), dull=dull)
    game.state.players[player_index].forwards.append(permanent)
    return permanent


def play_summon(game, code, controller=0):
    card = CARDS.get(code)
    handler = get_registry().handler(code, "play")
    assert handler is not None
    run_lua_effect(game, handler, controller, card)


def enter_character(game, code, controller=0):
    card = CARDS.get(code)
    permanent = Permanent(card, entered_turn=game.state.turn)
    player = game.state.players[controller]
    getattr(
        player,
        {"Forward": "forwards", "Backup": "backups", "Monster": "monsters"}[
            card.card_type
        ],
    ).append(permanent)
    event = CardEnteredField(controller, permanent)
    game.ability_resolver.collect(game, event)
    game.ability_resolver.resolve_all(game)
    return permanent


def test_ex_burst_damage_batch_placement_then_reveal_order_and_optional_choice():
    seen = []
    game = make_game(
        ex_burst_selector=lambda current, player, card: (
            seen.append((card.code, len(current.state.players[player].damage_zone)))
            or True
        )
    )
    defender = game.state.players[1]
    defender.deck = [CARDS.get("1-004C"), CARDS.get("1-190S")]
    target = add_forward(game, 1, "1-014C")

    game._damage_player(1, 2)

    assert seen == [("1-004C", 2), ("1-190S", 2)]
    assert target.damage == 9000
    assert [
        entry.split(" ")[2] for entry in game.state.log if "EX Burst resolves" in entry
    ] == ["1-004C", "1-190S"]

    declined = make_game(ex_burst_selector=lambda *_: False)
    declined.state.players[1].deck = [CARDS.get("1-004C")]
    declined_target = add_forward(declined, 1, "1-014C")
    declined._damage_player(1)
    assert declined_target.damage == 0


def test_non_damage_zone_move_does_not_burst_but_damage_effect_can():
    game = make_game()
    target = add_forward(game, 1, "1-014C")
    ifrit = CARDS.get("1-004C")

    game.put_card_in_damage_zone(1, ifrit)
    assert target.damage == 0
    game.put_card_in_damage_zone(1, ifrit, by_damage=True)
    assert target.damage == 4000


def test_damage_effect_batch_places_all_cards_before_resolving_ex_bursts():
    game = make_game()
    target = add_forward(game, 1, "1-014C")
    seen = []
    game.ex_burst_selector = lambda current, player, card: (
        seen.append((card.code, len(current.state.players[player].damage_zone))) or True
    )
    game.put_cards_in_damage_zone(
        1,
        [CARDS.get("1-004C"), CARDS.get("1-190S")],
        by_damage=True,
    )
    assert seen == [("1-004C", 2), ("1-190S", 2)]
    assert target.damage == 9000


def test_official_lethal_damage_point_bursts_and_showdown_hook_suppresses_it():
    from crystalvision.simulate import _deal_showdown_damage

    showdown_mode = make_game()
    _deal_showdown_damage(showdown_mode)
    assert not showdown_mode.rules.ex_burst_on_lethal_damage

    official = make_game()
    official.state.players[1].damage_zone = [CARDS.get("1-014C")] * 6
    official.state.players[1].deck = [CARDS.get("1-004C")]
    official_target = add_forward(official, 1, "1-014C")
    official._damage_player(1)
    assert official_target.damage == 4000
    assert official.state.winner == 0

    showdown = make_game(
        rules=GameRules(starting_hand=0, ex_burst_on_lethal_damage=False)
    )
    showdown.state.players[1].damage_zone = [CARDS.get("1-014C")] * 6
    showdown.state.players[1].deck = [CARDS.get("1-004C")]
    showdown_target = add_forward(showdown, 1, "1-014C")
    showdown._damage_player(1)
    assert showdown_target.damage == 0
    assert showdown.state.winner == 0


def test_ifrit_golem_and_bahamut_fury_summon_and_ex_effects():
    game = make_game(discard_selector=lambda _game, _player, _hand: 0)
    forward = add_forward(game, code="1-014C")
    play_summon(game, "1-004C")
    assert forward.damage == 4000

    forward.power_bonus = 0
    play_summon(game, "1-106C")
    assert forward.power_bonus == 2000
    game.state.blocker = forward
    forward.power_bonus = 0
    play_summon(game, "1-106C")
    assert forward.power_bonus == 4000
    game.state.blocker = None

    forward.damage = 0
    game.state.players[0].hand = [CARDS.get("1-014C")]
    play_summon(game, "1-190S")
    assert forward.damage == 7000

    forward.damage = 0
    game.discard_selector = lambda *_: None
    play_summon(game, "1-190S")
    assert forward.damage == 5000


def test_bahamut_fury_ex_burst_from_damage_offers_decline_to_discard():
    """Revealed via damage, the optional discard asks the selector to decline."""
    seen = []

    def discard(game, player, hand):
        seen.append((game.discard_optional, game.discard_source.code, len(hand)))
        return 1 if len(seen) == 1 else None  # discard once, then decline

    game = make_game(discard_selector=discard)
    fury = CARDS.get("1-190S")
    assert fury.ex_burst and fury.card_type == "Summon"
    defender = game.state.players[1]
    defender.hand = [CARDS.get("1-014C"), CARDS.get("1-004C")]
    target = add_forward(game, 0, "1-014C")

    defender.deck = [fury] + defender.deck
    game._damage_player(1)
    assert target.damage == 7000  # discarded: 7000
    assert [card.code for card in defender.hand] == ["1-014C"]
    assert defender.break_zone[-1].code == "1-004C"
    assert not game.discard_optional and game.discard_source is None
    assert seen == [(True, "1-190S", 2)]

    target.damage = 0
    defender.deck = [fury] + defender.deck
    game._damage_player(1)
    assert target.damage == 5000  # declined: 5000, hand untouched
    assert len(defender.hand) == 1


def test_mandatory_discard_does_not_flag_optional():
    flags = []
    game = make_game(
        discard_selector=lambda g, _p, _h: flags.append(g.discard_optional) or 0
    )
    game.state.players[1].hand = [CARDS.get("1-014C")]
    game.discard_from_hand(1)
    assert flags == [False]


def test_sylph_leviathan_valefor_and_shiva_effects():
    game = make_game()
    first = add_forward(game, code="1-014C", dull=True)
    second = add_forward(game, code="1-014C")
    play_summon(game, "1-074R")
    assert not first.dull
    assert first.power_bonus == second.power_bonus == 1000

    bounced = add_forward(game, code="1-014C")
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: next(
        (ref for ref in refs if ref.player == 0 and ref.index == 2), None
    )
    play_summon(game, "1-178R")
    assert bounced not in game.state.players[0].forwards
    assert bounced.card in game.state.players[0].hand

    opponent_forward = add_forward(game, 1, "1-014C")
    backup = Permanent(CARDS.get("1-100C"), dull=True)
    game.state.players[0].backups.append(backup)
    yuna = Permanent(CARDS.get("1-177R"))
    game.state.players[0].backups.append(yuna)
    play_summon(game, "1-198S")
    assert opponent_forward.damage == 3000
    assert not backup.dull

    shiva_target = add_forward(game, 1, "1-014C")
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: next(
        (ref for ref in refs if ref.player == 1 and ref.index == 1), None
    )
    play_summon(game, "1-038R")
    assert shiva_target.dull and shiva_target.frozen
    game.state.turn_player = 1
    game.state.turn = 2
    game.state.players[1].deck.append(CARDS.get("1-014C"))
    game._start_turn()
    assert shiva_target.dull
    assert not shiva_target.frozen


def test_zangan_search_static_haste_and_shuyin_filtered_return_on_entry_and_ex():
    game = make_game()
    tifa = Permanent(CARDS.get("1-189S"))
    game.state.players[0].forwards.append(tifa)
    game.state.players[0].deck = [card for card in CARDS if card.name == "Tifa"][:1]
    assert game.state.players[0].deck
    enter_character(game, "1-188S")
    assert game.state.players[0].hand[0].name == "Tifa"
    assert has_keyword(tifa, "Haste", game.state.turn, game)
    enemy_tifa = Permanent(CARDS.get("1-189S"))
    game.state.players[1].forwards.append(enemy_tifa)
    assert not has_keyword(enemy_tifa, "Haste", game.state.turn, game)

    low = add_forward(game, 1, "1-014C")
    high = add_forward(game, 1, "1-014C")
    high.replace_card(
        Card(
            code="TEST-HIGH",
            name="High-cost Forward",
            elements=("Fire",),
            cost=4,
            power=5000,
            card_type="Forward",
        )
    )
    enter_character(game, "1-212S")
    assert low not in game.state.players[1].forwards
    assert high in game.state.players[1].forwards

    # The same card's EX-marked entry ability uses its own Lua hook.
    second_low = add_forward(game, 0, "1-014C")
    game.ability_resolver.target_selector = lambda _g, _p, _s, refs: next(
        (ref for ref in refs if ref.player == 0 and ref.index == 1), None
    )
    assert game._resolve_ex_burst(1, CARDS.get("1-212S"))
    assert second_low not in game.state.players[0].forwards


def test_zangan_and_jihl_ex_effects_and_jihl_special_ability():
    game = make_game()
    tifa = CARDS.get("1-189S")
    game.state.players[0].deck = [tifa]
    assert game._resolve_ex_burst(0, CARDS.get("1-188S"))
    assert game.state.players[0].hand == [tifa]

    first = add_forward(game, code="1-014C")
    second = add_forward(game, code="1-014C")
    third = add_forward(game, code="1-014C")
    jihl = enter_character(game, "1-193S")
    assert first.frozen and second.frozen and not third.frozen
    # A separate EX Burst may also freeze up to two current Forwards.
    for permanent in game.state.players[0].forwards:
        permanent.frozen = False
    assert game._resolve_ex_burst(0, CARDS.get("1-193S"))
    assert first.frozen and second.frozen and not third.frozen

    jihl.frozen = False
    ice_backup = Permanent(Card("TEST-ICE", "Ice Backup", ("Ice",), 2, 0, "Backup"))
    game.state.players[0].backups.append(ice_backup)
    game.state.players[0].hand = [CARDS.get("1-193S")]
    assert not [
        action
        for action in activated_actions(game)
        if action.ability_id == "1-193S:lua-activated"
    ]
    jihl.entered_turn = game.state.turn - 1
    action = next(
        action
        for action in activated_actions(game)
        if action.ability_id == "1-193S:lua-activated"
    )
    from dataclasses import replace

    payment = game.payment_options_for_action(action)[0]
    resolve_activation(game, replace(action, payment=payment))
    assert jihl.dull
    assert ice_backup.dull
    assert CARDS.get("1-193S") in game.state.players[0].break_zone
    assert first.dull and first.frozen
