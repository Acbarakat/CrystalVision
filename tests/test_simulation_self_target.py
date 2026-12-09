"""Printed "choose 1 Forward" abilities may choose their own source.

The legacy ``ctx:choose_forward*``/``choose_backup*``/``choose_character``
helpers used to strip the source permanent from the candidates; the printed
text only excludes it for "other than X" wording (``exclude_self``). Each case
below deploys the real card alone, runs the real script handler with a
selector that must be offered the source, and asserts the printed outcome
applies to it.
"""

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import run_lua_effect
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent

CARDS = load_card_database("fftcg_data.csv")


def make_game() -> Game:
    filler = CARDS.get("1-014C")
    game = Game(
        [[filler] * 20, [filler] * 20], seed=7, rules=GameRules(starting_hand=0)
    )
    for player in game.state.players:
        player.hand.clear()
    return game


def run_alone(code: str, event: str | int, *, dull: bool = False):
    """Run one ability of ``code`` alone on the field; return (perm, offered)."""
    game = make_game()
    source = Permanent(CARDS.get(code), dull=dull, entered_turn=0)
    game.state.players[0].forwards = [source]
    offered: list = []

    def choose(current, _controller, _source, refs):
        offered.append([current.resolve_permanent(ref) for ref in refs])
        return refs[0]

    game.ability_resolver.target_selector = choose
    registry = get_registry()
    if isinstance(event, int):
        handler = registry.activations(code)[event].handler
    else:
        handler = registry.handler(code, event)
    run_lua_effect(game, handler, 0, source)
    game._apply_rule_processes()
    return game, source, offered


def assert_offered_self(source, offered):
    assert offered and source in offered[0]


# (code, event | activation index, power-after check description)
def test_red_xiii_enter_buffs_itself_when_alone():
    game, red, offered = run_alone("1-191S", "enter_field")
    assert_offered_self(red, offered)
    assert game.power_of(red) == CARDS.get("1-191S").power + 3000


def test_firion_enter_deals_4000_to_itself():
    game, firion, offered = run_alone("1-021H", "enter_field")
    assert_offered_self(firion, offered)
    assert firion.damage == 4000


@pytest.mark.parametrize(
    ("code", "event", "damage"),
    [
        ("1-084H", 0, 1000),  # Y'shtola Wind ability (power 3000)
        ("1-084H", 1, 2000),  # Y'shtola Dull ability (power 3000)
        ("1-114R", 0, 4000),  # Barret Hammer Blow (power 7000, +4000 itself)
        ("1-187S", 0, 8000),  # Cloud Climhazzard (power 9000)
        ("1-189S", 0, 6000),  # Tifa Waterkick (power 8000), also dulls
        ("1-094R", 0, 6000),  # Vincent Berserk Dance (power 9000)
    ],
)
def test_activated_damage_can_hit_the_source(code, event, damage):
    game, source, offered = run_alone(code, event)
    assert_offered_self(source, offered)
    assert source.damage == damage
    assert source in game.state.players[0].forwards


@pytest.mark.parametrize(
    ("code", "event"),
    [
        ("1-015L", 0),  # Jecht Ultimate Jecht Shot: Break it
        ("1-182L", 1),  # Cloud Omnislash: Break it
        ("1-207S", 1),  # Gilgamesh Divider: Break it
        ("1-127H", 0),  # Kain Dragoon's Pride: Break it
    ],
)
def test_break_abilities_can_break_the_source(code, event):
    game, source, offered = run_alone(code, event)
    assert_offered_self(source, offered)
    assert source.card in game.state.players[0].break_zone


def test_bard_dulls_itself():
    game, bard, offered = run_alone("1-035C", 0)
    assert_offered_self(bard, offered)
    assert bard.dull


def test_delita_alone_breaks_itself_on_enter():
    game, delita, offered = run_alone("1-112R", "enter_field")
    assert_offered_self(delita, offered)
    assert delita.card in game.state.players[0].break_zone


def test_kain_enter_loses_5000_power_on_itself():
    game, kain, offered = run_alone("1-127H", "enter_field")
    assert_offered_self(kain, offered)
    assert game.power_of(kain) == CARDS.get("1-127H").power - 5000


def test_gilgamesh_strongest_sword_can_choose_itself():
    game, gil, offered = run_alone("1-129C", 0)
    assert_offered_self(gil, offered)
    # The removed top card (Samurai) is a Forward, so the chosen Gilgamesh breaks.
    assert gil.card in game.state.players[0].break_zone


def test_snow_block_trigger_dulls_itself():
    game, snow, offered = run_alone("1-194S", "block")
    assert_offered_self(snow, offered)
    assert snow.dull


def test_rygdea_enter_deals_3000_to_itself_when_active():
    game, rygdea, offered = run_alone("1-211S", "enter_field")
    assert_offered_self(rygdea, offered)
    assert rygdea.damage == 3000


def test_laguna_both_abilities_can_choose_a_dull_laguna():
    game, laguna, offered = run_alone("1-058L", "damage_opponent", dull=True)
    assert_offered_self(laguna, offered)
    assert laguna.damage == 7000
    game, laguna, offered = run_alone("1-058L", 0, dull=True)
    assert_offered_self(laguna, offered)
    assert laguna.card in game.state.players[0].break_zone  # 9000 vs power 9000
    # The dull filter still applies: an active Laguna is not a legal target.
    _, active, offered = run_alone("1-058L", 0, dull=False)
    assert not offered


def test_wakka_attack_buff_and_status_reels_can_choose_wakka():
    game, wakka, offered = run_alone("1-216S", "attack")
    assert_offered_self(wakka, offered)
    assert game.power_of(wakka) == CARDS.get("1-216S").power + 1000
    game, wakka, offered = run_alone("1-216S", 0)
    assert_offered_self(wakka, offered)
    assert game.power_of(wakka) == 1000


def test_exclude_self_still_excludes_the_source():
    """ "Other than Aerith" (exclude_self) is unaffected by the central change."""
    game = make_game()
    aerith = Permanent(CARDS.get("1-065C"), entered_turn=0)
    other = Permanent(replace(CARDS.get("1-065C"), code="1-065C-2"), entered_turn=0)
    game.state.players[0].backups = [aerith, other]
    offered: list = []

    def choose(current, _controller, _source, refs):
        offered.append([current.resolve_permanent(ref) for ref in refs])
        return refs[0]

    game.ability_resolver.target_selector = choose
    run_lua_effect(game, get_registry().handler("1-065C", "enter_field"), 0, aerith)
    assert offered == [[other]]
