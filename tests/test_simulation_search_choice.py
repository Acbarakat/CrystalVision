"""Controller choice + fail-to-find for deck searches."""

from __future__ import annotations

import pytest

from crystalvision.simulation.engine.abilities import LuaEffectContext, run_lua_effect
from crystalvision.simulation.engine.cards import Card, load_card_database
from crystalvision.simulation.engine.rules import Game
from crystalvision.simulation.engine.scripting import get_registry

CARDS = load_card_database()


def make_card(code="X", name="X", kind="Forward", cost=1, elements=("Fire",)) -> Card:
    return Card(
        code=code,
        name=name,
        elements=elements,
        cost=cost,
        power=1000,
        card_type=kind,
        job="Knight",
        categories=("VII",),
    )


def make_deck(prefix="X", size=50) -> list[Card]:
    return [make_card(f"{prefix}{i}", f"{prefix}{i}") for i in range(size)]


def make_game(deck: list[Card] | None = None) -> Game:
    game = Game([make_deck(), make_deck("B")], seed=1)
    player = game.active_player()
    player.hand = []
    player.forwards = []
    player.backups = []
    player.monsters = []
    player.break_zone = []
    player.deck = list(deck) if deck is not None else make_deck()
    return game


def run_shipped(code: str, event: str, game: Game, source: Card | None = None) -> None:
    registry = get_registry()
    registry.reload()
    handler = registry.handler(code, event)
    assert handler is not None
    run_lua_effect(game, handler, 0, source or CARDS.get(code))


def test_matching_card_can_be_left_unfound_and_deck_is_shuffled():
    hope = CARDS.get("1-082R")
    other = CARDS.get("1-105C")
    game = make_game([hope, other])
    game.optional_selector = lambda *_args: True
    game.search_choice_selector = lambda *_args: None
    shuffle_calls = []
    original_shuffle = game.rng.shuffle

    def track_shuffle(deck):
        shuffle_calls.append(list(deck))
        return original_shuffle(deck)

    game.rng.shuffle = track_shuffle
    run_shipped("1-079R", "enter_field", game, CARDS.get("1-079R"))

    assert hope not in [card for card in game.state.players[0].hand]
    assert hope in game.state.players[0].deck
    assert other in game.state.players[0].deck
    assert len(shuffle_calls) == 1
    assert any("chooses not to find" in line for line in game.state.log)


def test_controller_chooses_which_proper_matching_card_is_taken():
    first_tifa = replace_code(CARDS.get("1-016C"), code="TIFA-1", name="Tifa")
    second_tifa = replace_code(CARDS.get("1-189S"), code="TIFA-2", name="Tifa")
    other = CARDS.get("1-105C")
    game = make_game([first_tifa, other, second_tifa])
    game.optional_selector = lambda *_args: True

    def choose_second(_game, _controller, _source, choices, requirement, required):
        assert first_tifa in choices
        assert second_tifa in choices
        assert other not in choices
        assert requirement == "Card Name (Tifa)"
        assert required is False
        return second_tifa

    game.search_choice_selector = choose_second
    run_shipped("1-188S", "enter_field", game, CARDS.get("1-188S"))

    assert second_tifa in game.state.players[0].hand
    assert first_tifa in game.state.players[0].deck
    assert second_tifa not in game.state.players[0].deck
    assert other in game.state.players[0].deck


def replace_code(card: Card, **changes):
    from dataclasses import replace

    return replace(card, **changes)


def test_printed_you_may_decline_search_entirely():
    for code, event, matching in (
        ("1-079R", "enter_field", CARDS.get("1-082R")),
        ("1-091R", "enter_field", CARDS.get("1-141L")),
        ("1-188S", "enter_field", CARDS.get("1-016C")),
        ("1-151R", "enter_field", CARDS.get("1-156C")),
    ):
        game = make_game([matching])
        game.optional_selector = lambda *_args: False
        game.search_choice_selector = lambda *_args: matching
        run_shipped(code, event, game, CARDS.get(code))
        assert matching in game.state.players[0].deck
        assert matching not in game.state.players[0].hand


def test_named_alternative_controller_choice_and_fail():
    snow = CARDS.get("1-043H")
    lightning = CARDS.get("1-141L")
    game = make_game([snow, lightning])
    game.optional_selector = lambda *_args: True

    def choose_snow(_game, _controller, _source, choices, _requirement, _required):
        return next(card for card in choices if card.name == "Snow")

    game.search_choice_selector = choose_snow
    run_shipped("1-091R", "enter_field", game, CARDS.get("1-091R"))
    assert snow in game.state.players[0].hand
    assert lightning in game.state.players[0].deck

    decline_game = make_game([snow, lightning])
    decline_game.optional_selector = lambda *_args: True
    decline_game.search_choice_selector = lambda *_args: None
    run_shipped("1-091R", "enter_field", decline_game, CARDS.get("1-091R"))
    assert decline_game.state.players[0].hand == []


def test_search_type_category_and_job_offer_filtered_matching_cards():
    matching = make_card("MATCH", "Matching", kind="Forward", elements=("Fire",))
    wrong_type = make_card("WRONG-TYPE", "Wrong", kind="Backup")
    wrong_job = make_card("WRONG-JOB", "Wrong Job", kind="Forward")
    wrong_job = replace_code(wrong_job, job="Sage")
    wrong_category = make_card("WRONG-CAT", "Wrong Category", kind="Forward")
    wrong_category = replace_code(wrong_category, categories=("X",))
    # Type/category filtering.
    ctx = LuaEffectContext(
        make_game([matching, wrong_type, wrong_category]), 0, matching
    )
    ctx.game.search_choice_selector = (
        lambda _game, _controller, _source, choices, _requirement, _required: choices[0]
    )
    assert ctx.search_card_type("Forward", "VII") is True
    assert matching in ctx.game.state.players[0].hand

    # Job filtering on a separate game.
    job_game = make_game([matching, wrong_type, wrong_job, wrong_category])
    job_ctx = LuaEffectContext(job_game, 0, matching)
    job_game.search_choice_selector = (
        lambda _game, _controller, _source, choices, _requirement, _required: choices[0]
    )
    assert job_ctx.search_card_job("Knight") is True


def test_invalid_search_selection_is_rejected():
    matching = make_card("MATCH", "Matching")
    other = make_card("OTHER", "Other")
    game = make_game([matching, other])
    game.search_choice_selector = lambda *_args: other
    ctx = LuaEffectContext(game, 0, matching)
    with pytest.raises(ValueError, match="offered matching card"):
        ctx.search_card_name("Matching")


def test_required_search_cannot_choose_not_to_find_when_matching_can_be_found():
    matching = make_card("MATCH", "Matching")
    game = make_game([matching])
    game.search_choice_selector = lambda *_args: None
    ctx = LuaEffectContext(game, 0, matching)
    with pytest.raises(ValueError, match="Required search"):
        ctx._take_search_card([matching], "1 card", required=True)


def test_play_card_from_deck_controller_choice_dull_and_fail():
    first = make_card("EMP-1", name="The Emperor", kind="Forward")
    second = make_card("EMP-2", name="The Emperor", kind="Forward")
    other = make_card("OTHER", name="Other", kind="Forward")
    source = CARDS.get("1-185H")
    game = make_game([first, other, second])
    game.search_choice_selector = (
        lambda _game, _controller, _source, choices, _requirement, _required: next(
            card for card in choices if card.code == "EMP-2"
        )
    )
    ctx = LuaEffectContext(game, 0, source)

    assert ctx.play_card_from_deck("The Emperor", dull=True) is True
    field = game.state.players[0].forwards
    played = next(permanent for permanent in field if permanent.card.code == "EMP-2")
    assert played.dull is True
    assert first in game.state.players[0].deck
    assert other in game.state.players[0].deck
    assert all(permanent.card.code != "EMP-1" for permanent in field)

    decline_game = make_game([first, second])
    decline_game.search_choice_selector = lambda *_args: None
    decline_ctx = LuaEffectContext(decline_game, 0, source)
    assert decline_ctx.play_card_from_deck("The Emperor", dull=True) is False
    assert decline_game.state.players[0].forwards == []


def test_golbez_up_to_four_distinct_elements_controller_choice_fewer_and_none():
    source = CARDS.get("1-135L")
    fire_a = make_card("FIRE-A", "Fire A", elements=("Fire",), cost=2)
    fire_b = make_card("FIRE-B", "Fire B", elements=("Fire",), cost=2)
    ice = make_card("ICE", "Ice", elements=("Ice",), cost=2)
    wind = make_card("WIND", "Wind", elements=("Wind",), cost=2)
    earth = make_card("EARTH", "Earth", elements=("Earth",), cost=2)
    wrong_cost = make_card("WRONG-COST", "Wrong", elements=("Lightning",), cost=3)
    wrong_type = make_card(
        "WRONG-TYPE", "Wrong", kind="Backup", elements=("Water",), cost=2
    )
    matching = [fire_a, fire_b, ice, wind, earth, wrong_cost, wrong_type]

    game = make_game(matching)
    offers = []

    def choose_fire_a_then_stop(
        _game, _controller, _source, choices, _requirement, _required
    ):
        offers.append(list(choices))
        if len(offers) == 1:
            return fire_a
        return None

    game.search_choice_selector = choose_fire_a_then_stop
    ctx = LuaEffectContext(game, 0, source)
    played = ctx.search_play_forwards_distinct_elements(2, 4)
    assert len(played) == 1
    assert len(offers) == 2
    field_cards = [p.card for p in game.state.players[0].forwards]
    assert fire_a in field_cards
    assert fire_b in game.state.players[0].deck
    assert fire_b not in field_cards
    assert len(offers[1]) < len(offers[0])
    assert all(card.element != fire_a.element for card in offers[1])
    assert wrong_cost not in offers[0]
    assert wrong_type not in offers[0]

    # Controller can choose four when four distinct printed Elements exist.
    full_game = make_game(matching)
    picks = iter((fire_a, ice, wind, earth))

    def choose_distinct(*_args):
        return next(picks, None)

    full_game.search_choice_selector = choose_distinct
    full_ctx = LuaEffectContext(full_game, 0, source)
    full_result = full_ctx.search_play_forwards_distinct_elements(2, 4)
    assert len(full_result) == 4

    # Controller can choose none even though proper matching cards exist.
    none_game = make_game(matching)
    none_game.search_choice_selector = lambda *_args: None
    none_ctx = LuaEffectContext(none_game, 0, source)
    assert len(none_ctx.search_play_forwards_distinct_elements(2, 4)) == 0
    assert fire_a in none_game.state.players[0].deck
