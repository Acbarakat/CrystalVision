"""Shared play-from-hand helper + Opus I Auron, Gadot and Vaan."""

from __future__ import annotations

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import LuaEffectContext, run_lua_effect
from crystalvision.simulation.engine.actions import Attack, Block, Pass
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent

CARDS = load_card_database()
FILLER = CARDS.get("1-105C")


def _game() -> Game:
    get_registry().reload()
    game = Game(
        [[FILLER] * 30, [FILLER] * 30], seed=2, rules=GameRules(starting_hand=0)
    )
    game.optional_selector = lambda *_args: True
    return game


def card(base, **changes):
    return replace(CARDS.get(base), **changes) if changes else CARDS.get(base)


def fire_backup(name="FB", cost=2):
    return card("1-003C", name=name, code=f"T-{name}", cost=cost)


def ctx(game, source=None, controller=0):
    return LuaEffectContext(game, controller, source or CARDS.get("1-007R"), None)


def codes(cards):
    return [c.code for c in cards]


# ---------------------------------------------------------------- shared API
def test_filters_by_kind_element_cost_name_and_excludes_summons():
    game = _game()
    hand = [
        card("1-026C", code="F-fire1", name="A", cost=1),
        card("1-026C", code="F-fire3", name="B", cost=3),
        card("1-069C", code="F-wind2", name="C", cost=2),
        fire_backup("D"),
        card("1-110C"),  # Summon
    ]
    game.state.players[0].hand = list(hand)
    c = ctx(game)
    assert c.can_play_from_hand("Forward", "Fire", 2)
    assert codes(c._hand_play_candidates("Forward", "Fire", 2)) == ["F-fire1"]
    assert codes(c._hand_play_candidates("Forward", "Fire", 3)) == [
        "F-fire1",
        "F-fire3",
    ]  # inclusive boundary, hand order kept
    assert codes(c._hand_play_candidates("Backup")) == ["T-D"]
    assert codes(c._hand_play_candidates("Forward", "Wind")) == ["F-wind2"]
    assert codes(c._hand_play_candidates("Character")) == [
        "F-fire1",
        "F-fire3",
        "F-wind2",
        "T-D",
    ]
    assert codes(c._hand_play_candidates("Forward", name="b")) == ["F-fire3"]
    assert not c.can_play_from_hand("Forward", "Ice")


def test_play_removes_from_hand_preserves_order_and_dulls():
    game = _game()
    a, b, d = (
        card("1-026C", code="A", name="A"),
        card("1-026C", code="B", name="B"),
        card("1-026C", code="C", name="C"),
    )
    game.state.players[0].hand = [a, b, d]
    assert ctx(game).play_from_hand("Forward", "Fire", 2, True)
    field = game.state.players[0].forwards
    assert [p.card.code for p in field] == ["A"] and field[0].dull
    assert game.state.players[0].hand == [b, d]
    assert field[0].entered_turn == game.state.turn


def test_no_legal_empty_hand_is_noop():
    game = _game()
    c = ctx(game)
    assert c.play_from_hand("Forward", "Fire", 2) is False
    game.state.players[0].hand = [card("1-069C")]
    assert c.play_from_hand("Forward", "Fire", 2) is False
    assert len(game.state.players[0].hand) == 1
    assert not game.state.players[0].forwards


def test_chooser_sees_only_legal_cards_and_illegal_pick_rejected():
    game = _game()
    legal = card("1-026C", code="L", name="L")
    game.state.players[0].hand = [card("1-069C"), legal, fire_backup()]
    seen = []

    def chooser(_g, _p, _s, choices, requirement, required):
        seen.append((codes(choices), required))
        return choices[-1]

    game.search_choice_selector = chooser
    # two legal Fire Forwards so the chooser runs
    other = card("1-026C", code="L2", name="L2")
    game.state.players[0].hand.append(other)
    assert ctx(game).play_from_hand("Forward", "Fire", 2)
    assert seen == [(["L", "L2"], True)]
    assert codes(p.card for p in game.state.players[0].forwards) == ["L2"]

    game.search_choice_selector = lambda _g, _p, _s, _c, *_a: card("1-069C")
    game.state.players[0].hand.append(card("1-026C", code="L3", name="L3"))
    with pytest.raises(ValueError):
        ctx(game).play_from_hand("Forward", "Fire", 2)


def test_optional_chooser_can_decline_and_required_falls_back_to_first():
    game = _game()
    hand = [card("1-026C", code="A", name="A"), card("1-026C", code="B", name="B")]
    game.state.players[0].hand = list(hand)
    game.search_choice_selector = lambda *_args: None
    assert ctx(game).play_from_hand("Forward", "Fire", 2, optional=True) is False
    assert game.state.players[0].hand == hand
    assert ctx(game).play_from_hand("Forward", "Fire", 2) is True
    assert codes(p.card for p in game.state.players[0].forwards) == ["A"]


def test_controller_one_plays_from_own_hand_onto_own_field():
    game = _game()
    game.state.players[0].hand = [card("1-026C")]
    game.state.players[1].hand = [card("1-026C", code="OPP", name="Opp")]
    assert ctx(game, controller=1).play_from_hand("Forward", "Fire", 2)
    assert codes(p.card for p in game.state.players[1].forwards) == ["OPP"]
    assert not game.state.players[0].forwards
    assert len(game.state.players[0].hand) == 1
    assert not game.state.players[1].hand


def test_light_dark_name_limit_applies_to_played_card():
    game = _game()
    light = card("1-026C", elements=("Light",))
    game.state.players[0].forwards = [Permanent(light, entered_turn=0)]
    game.state.players[0].hand = [light]
    ctx(game).play_from_hand("Forward", "Light")
    assert len(game.state.players[0].forwards) < 2  # engine enforces the limit


def test_play_character_from_hand_legacy_name_filter():
    game = _game()
    game.state.players[0].hand = [card("1-026C"), card("1-009C")]
    assert ctx(game).play_character_from_hand("Cloud")
    assert codes(p.card for p in game.state.players[0].forwards) == ["1-009C"]


# -------------------------------------------------------------------- Auron
def _auron_game(hand):
    game = _game()
    auron = Permanent(card("1-001H"), entered_turn=0)
    game.state.players[0].forwards = [auron]
    game.state.players[0].hand = list(hand)
    return game, auron


def test_auron_plays_fire_backup_dull_after_damaging_opponent_once():
    first, second = fire_backup("One"), fire_backup("Two")
    game, _ = _auron_game([card("1-069C"), first, second])
    game.apply(Attack(0))
    game.apply(Pass())
    backups = game.state.players[0].backups
    assert [b.card for b in backups] == [first] and backups[0].dull  # no double fire
    assert game.state.players[1].damage == 1
    assert second in game.state.players[0].hand


@pytest.mark.parametrize(
    "hand",
    [
        [],
        [card("1-069C")],  # Wind Forward
        [card("1-065C")],  # Wind Backup
        [card("1-026C")],  # Fire Forward
        [card("1-110C")],  # Summon
    ],
)
def test_auron_no_legal_card_does_nothing_and_never_asks(hand):
    game, _ = _auron_game(hand)
    asked = []
    game.optional_selector = lambda *_a: asked.append(1) or True
    game.apply(Attack(0))
    game.apply(Pass())
    assert not game.state.players[0].backups and not asked
    assert game.state.players[0].hand == hand


def test_auron_may_decline():
    game, _ = _auron_game([fire_backup()])
    game.optional_selector = lambda *_a: False
    game.apply(Attack(0))
    game.apply(Pass())
    assert not game.state.players[0].backups
    assert len(game.state.players[0].hand) == 1


def test_auron_blocked_attack_does_not_trigger():
    game, _ = _auron_game([fire_backup()])
    game.state.players[1].forwards = [Permanent(card("1-014C"), entered_turn=0)]
    game.apply(Attack(0))
    game.apply(Block(0))
    assert not game.state.players[0].backups


def test_auron_does_not_trigger_when_opponent_damages_its_controller():
    game, _ = _auron_game([fire_backup()])
    game.state.players[1].forwards = [Permanent(card("1-014C"), entered_turn=0)]
    game.state.players[1].hand = [fire_backup("Opp")]
    game.state.turn_player = 1
    game.apply(Attack(0))
    game.apply(Pass())
    assert game.state.players[0].damage == 1
    assert not game.state.players[0].backups and not game.state.players[1].backups


def test_auron_chooser_picks_among_fire_backups_only():
    one, two = fire_backup("One"), fire_backup("Two")
    game, _ = _auron_game([card("1-065C"), one, two])
    seen = []

    def chooser(_g, _p, _s, choices, _r, required):
        seen.append(codes(choices))
        return choices[1]

    game.search_choice_selector = chooser
    game.apply(Attack(0))
    game.apply(Pass())
    assert seen == [["T-One", "T-Two"]]
    assert game.state.players[0].backups[0].card == two


# -------------------------------------------------------------------- Gadot
def _enter_gadot(game, hand=(), own=(), opp=()):
    gadot = Permanent(card("1-007R"), entered_turn=game.state.turn)
    game.state.players[0].forwards = [*own, gadot]
    game.state.players[0].hand = list(hand)
    game.state.players[1].forwards = list(opp)
    run_lua_effect(game, get_registry().handler("1-007R", "enter_field"), 0, gadot)
    return gadot


def test_gadot_plays_fire_forward_cost_two_and_boosts_everyone_incl_new():
    game = _game()
    ally = Permanent(card("1-014C"), entered_turn=0)
    backup = Permanent(card("1-003C"), entered_turn=0)
    enemy = Permanent(card("1-029C"), entered_turn=0)
    game.state.players[0].backups = [backup]
    played = card("1-026C")
    gadot = _enter_gadot(game, [played], own=[ally], opp=[enemy])
    new = next(p for p in game.state.players[0].forwards if p.card is played)
    assert not new.dull
    for forward in (gadot, ally, new):
        assert forward.power_bonus == 1000
    assert enemy.power_bonus == 0 and backup.power_bonus == 0
    assert game.power_of(gadot) == 5000


def test_gadot_boost_expires_at_end_of_turn():
    game = _game()
    gadot = _enter_gadot(game)
    assert gadot.power_bonus == 1000
    game._end_turn()
    assert gadot.power_bonus == 0


def test_gadot_boost_stacks_with_second_gadot_effect():
    game = _game()
    gadot = _enter_gadot(game)
    run_lua_effect(game, get_registry().handler("1-007R", "enter_field"), 0, gadot)
    assert gadot.power_bonus == 2000


@pytest.mark.parametrize(
    "hand",
    [
        [card("1-026C", code="C3", name="C3", cost=3)],  # cost boundary +1
        [card("1-069C")],  # Wind Forward
        [fire_backup()],  # Fire Backup
        [],
    ],
)
def test_gadot_no_legal_card_still_boosts_without_asking(hand):
    game = _game()
    asked = []
    game.optional_selector = lambda *_a: asked.append(1) or True
    gadot = _enter_gadot(game, hand)
    assert not asked and gadot.power_bonus == 1000
    assert game.state.players[0].hand == hand


def test_gadot_cost_two_boundary_and_decline_still_boosts():
    game = _game()
    game.optional_selector = lambda *_a: False
    two = card("1-026C", code="C2", name="C2", cost=2)
    gadot = _enter_gadot(game, [two])
    assert game.state.players[0].hand == [two]
    assert gadot.power_bonus == 1000


# --------------------------------------------------------------------- Vaan
def _vaan_game(hand=(), backups=()):
    game = _game()
    vaan = Permanent(card("1-063H"), entered_turn=0)
    game.state.players[0].forwards = [vaan]
    game.state.players[0].hand = list(hand)
    game.state.players[0].backups = list(backups)
    return game, vaan


def test_vaan_enter_plays_wind_forward_cost_three_or_less():
    game, vaan = _vaan_game([card("1-026C"), card("1-075C")])
    run_lua_effect(game, get_registry().handler("1-063H", "enter_field"), 0, vaan)
    assert codes(p.card for p in game.state.players[0].forwards) == ["1-063H", "1-075C"]
    assert codes(game.state.players[0].hand) == ["1-026C"]


@pytest.mark.parametrize(
    "hand",
    [
        [card("1-085R", cost=4)],  # cost boundary +1 (Wind)
        [card("1-065C")],  # Wind Backup
        [card("1-026C")],  # Fire Forward
        [],
    ],
)
def test_vaan_enter_no_legal_does_nothing(hand):
    game, vaan = _vaan_game(hand)
    asked = []
    game.optional_selector = lambda *_a: asked.append(1) or True
    run_lua_effect(game, get_registry().handler("1-063H", "enter_field"), 0, vaan)
    assert len(game.state.players[0].forwards) == 1 and not asked
    assert game.state.players[0].hand == hand


def test_vaan_attack_activates_up_to_two_own_dull_backups():
    backups = [Permanent(card("1-003C", name=f"B{i}"), dull=True) for i in range(3)]
    opp_backup = Permanent(card("1-003C", name="O"), dull=True)
    game, _ = _vaan_game(backups=backups)
    game.state.players[1].backups = [opp_backup]
    game.apply(Attack(0))
    assert [b.dull for b in backups] == [False, False, True]
    assert opp_backup.dull


def test_vaan_attack_can_stop_early_and_never_offers_chosen_twice():
    backups = [Permanent(card("1-003C", name=f"B{i}"), dull=True) for i in range(3)]
    game, _ = _vaan_game(backups=backups)
    offered = []
    answers = iter([0, None])

    def selector(_g, _c, _s, refs):
        offered.append(len(refs))
        answer = next(answers)
        return None if answer is None else refs[answer]

    game.ability_resolver.target_selector = selector
    game.apply(Attack(0))
    assert offered == [3, 2]
    assert [b.dull for b in backups] == [False, True, True]
    assert game.ability_resolver.target_declinable is False


def test_vaan_attack_with_one_or_no_backup_is_noop_safe():
    game, _ = _vaan_game()
    game.apply(Attack(0))
    only = Permanent(card("1-003C"), dull=True)
    game, _ = _vaan_game(backups=[only])
    game.apply(Attack(0))
    assert not only.dull


def test_vaan_attack_activates_already_active_backup_harmlessly():
    active = Permanent(card("1-003C"), dull=False)
    game, _ = _vaan_game(backups=[active])
    game.apply(Attack(0))
    assert not active.dull


def test_vaan_enter_does_not_activate_backups():
    backup = Permanent(card("1-003C"), dull=True)
    game, vaan = _vaan_game(backups=[backup])
    run_lua_effect(game, get_registry().handler("1-063H", "enter_field"), 0, vaan)
    assert backup.dull
