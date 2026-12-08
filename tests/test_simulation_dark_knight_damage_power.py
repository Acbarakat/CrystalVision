"""1-092C Dark Knight: +1000 power per point of damage its controller has received."""

import csv
from pathlib import Path

import pytest

from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent

CARDS = load_card_database()
CODE = "1-092C"
DECK = Path(__file__).parents[1] / "crystalvision/simulation/decks/2016_FFVII.csv"
PRINTED = "For each point of damage you have received, Dark Knight gains +1000 power."


def make_game():
    filler = CARDS.get("1-014C")
    return Game(
        [[filler] * 20, [filler] * 20],
        rules=GameRules(starting_hand=0),
        auto_start=False,
    )


def put(game, code=CODE, player=0, **kwargs):
    permanent = Permanent(CARDS.get(code), entered_turn=0, **kwargs)
    getattr(game.state.players[player], "forwards").append(permanent)
    return permanent


def test_ff7_deck_contains_the_printed_dark_knight():
    with DECK.open() as handle:
        codes = [row["code"] for row in csv.DictReader(handle)]
    assert CODE in codes
    # The other FF7-adjacent Dark Knights are not in the FF7 deck.
    assert "1-054C" not in codes and "1-055C" not in codes
    card = CARDS.get(CODE)
    assert (card.name, card.card_type, card.power) == ("Dark Knight", "Forward", 3000)
    assert PRINTED in card.text


def test_script_declares_damage_received_grant():
    grants = get_registry().get(CODE).power_grants
    assert [(g.amount, g.scale) for g in grants] == [(1000, "damage_received")]


@pytest.mark.parametrize("points", range(0, 7))
def test_power_scales_per_damage_zone_point(points):
    game = make_game()
    knight = put(game)
    player = game.state.players[0]
    for _ in range(points):
        player.take_damage()
    assert player.damage == points
    assert game.power_of(knight) == 3000 + 1000 * points


def test_real_engine_damage_path_and_recompute():
    game = make_game()
    knight = put(game)
    for expected in range(1, 7):
        game.damage_player(0, 1)
        assert game.power_of(knight) == 3000 + 1000 * expected
    # Damage Zone shrinking lowers power again (dynamic, not cached).
    game.state.players[0].damage_zone.pop()
    assert game.power_of(knight) == 3000 + 1000 * 5


def test_seventh_point_ends_the_game():
    game = make_game()
    put(game)
    for _ in range(7):
        game.damage_player(0, 1)
    assert game.state.players[0].damage == 7
    assert game.over


def test_opponent_damage_and_forward_damage_do_not_count():
    game = make_game()
    knight = put(game)
    for _ in range(3):
        game.state.players[1].take_damage()
    knight.damage = 2000
    assert game.power_of(knight) == 3000


def test_controller_not_owner_and_each_side_sees_own_damage():
    game = make_game()
    mine = put(game, player=0)
    theirs = put(game, player=1)
    game.state.players[0].take_damage()
    for _ in range(3):
        game.state.players[1].take_damage()
    assert game.power_of(mine) == 4000
    assert game.power_of(theirs) == 6000


def test_self_only_other_forwards_unaffected():
    game = make_game()
    knight = put(game)
    other = put(game, "1-014C")
    base = game.power_of(other)
    game.state.players[0].take_damage()
    assert game.power_of(other) == base
    assert game.power_of(knight) == 4000


def test_stacks_with_bonus_and_other_grants_and_damage_on_forward():
    game = make_game()
    knight = put(game, power_bonus=2000, damage=1000)
    put(game, "1-083H")  # +1000 to all Forwards
    game.state.players[0].take_damage()
    game.state.players[0].take_damage()
    assert game.power_of(knight) == 3000 + 2000 + 1000 + 2000
    assert not knight.broken


def test_two_dark_knights_each_scale_and_leaving_is_noop():
    game = make_game()
    a, b = put(game), put(game)
    game.state.players[0].take_damage()
    assert game.power_of(a) == game.power_of(b) == 4000
    forwards = game.state.players[0].forwards
    forwards[:] = [f for f in forwards if f is not b]  # Permanent eq is by value
    assert game.power_of(a) == 4000


def test_render_uses_live_power_of(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pytest.importorskip("pygame")
    from crystalvision.simulation.engine.render import PygameRenderer

    game = make_game()
    knight = put(game)
    renderer = PygameRenderer(game, render_mode="rgb_array", screen_height=400)
    try:
        drawn = []
        original = renderer.inner.blit_text

        def spy(text, *args, **kwargs):
            drawn.append(str(text))
            return original(text, *args, **kwargs)

        monkeypatch.setattr(renderer.inner, "blit_text", spy)
        renderer.render()
        assert "3,000" in drawn
        for points in (1, 4):
            while game.state.players[0].damage < points:
                game.damage_player(0, 1)
            drawn.clear()
            renderer.render()
            expected = f"{game.power_of(knight):,}"
            assert expected == f"{3000 + 1000 * points:,}"
            assert expected in drawn
            assert not any("POWER" in text for text in drawn)
        # Source removal: stale value must disappear.
        forwards = game.state.players[0].forwards
        forwards[:] = [f for f in forwards if f is not knight]
        drawn.clear()
        renderer.render()
        assert "7,000" not in drawn
    finally:
        renderer.close()
