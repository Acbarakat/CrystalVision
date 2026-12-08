"""Opus I opponent discard / mill / draw effects.

Covers the shared ``discard_from_hand`` / ``mill`` / ``draw_cards`` Lua
helpers, the "chosen by your opponent" trigger, and the cards that use them:
Argath (1-033C), Bard (1-036C), Kuja (1-037H), Sephiroth (1-044R),
Nooj (1-051R), Thief (1-069C / 1-070C) and Rikku (1-089H).
"""

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.abilities import (
    LuaTarget,
    activated_actions,
    has_keyword,
    resolve_activation,
)
from crystalvision.simulation.engine.actions import PlayCard
from crystalvision.simulation.engine.cards import Card
from crystalvision.simulation.engine.state import Permanent

from .test_simulation_opus1_low import (
    CARDS,
    add_backup,
    add_forward,
    enter_character,
    make_card,
    make_game,
    play_summon,
    select_permanent,
)


def cards(prefix: str, count: int, *, ex_burst: bool = False) -> list[Card]:
    # Earth so hand cards never pay the Fire/Ice/Wind costs used below
    return [
        replace(make_card(f"{prefix}-{index}", element="Earth"), ex_burst=ex_burst)
        for index in range(count)
    ]


def backup(element: str, index: int = 1) -> Permanent:
    """A distinct-name 0-cost Backup (same names would hit the unique rule)."""
    code = f"T-{element.upper()}-{index}"
    return Permanent(
        make_card(
            code,
            name=f"{element} Backup {index}",
            card_type="Backup",
            element=element,
            cost=0,
            power=0,
        ),
        entered_turn=0,
    )


def recording_discard_selector(calls: list, pick: int | None = None):
    def selector(_game, player_index, hand):
        calls.append((player_index, tuple(card.code for card in hand)))
        return pick

    return selector


def activate(game, source, suffix: str = ":lua-activated", *, special=False):
    actions = [
        action
        for action in activated_actions(game)
        if action.ability_id.endswith(suffix)
        and game.resolve_permanent(action.source) is source
    ]
    assert actions, f"no {suffix} activation for {source.card.code}"
    options = game.payment_options_for_action(actions[0])
    assert options
    payment = (
        next(option for option in options if option.special_discard is not None)
        if special
        else options[0]
    )
    resolve_activation(game, replace(actions[0], payment=payment))


def codes(zone) -> list[str]:
    return [card.code for card in zone]


# ---------------------------------------------------------------------------
# Argath 1-033C
# ---------------------------------------------------------------------------


def test_argath_played_from_hand_makes_opponent_discard_their_choice():
    calls: list = []
    game = make_game(discard_selector=recording_discard_selector(calls, pick=1))
    active, opponent = game.state.players
    argath = CARDS.get("1-033C")
    active.hand = [argath]
    active.backups = [backup("Ice", 1), backup("Ice", 2)]
    opponent.hand = cards("OPP", 3)

    payment = game.payment_options(0)[0]
    game.apply(PlayCard(0, payment))

    assert [p.card.code for p in active.forwards] == ["1-033C"]
    # the discarding player (the opponent) chooses, exactly once
    assert calls == [(1, ("OPP-0", "OPP-1", "OPP-2"))]
    assert codes(opponent.hand) == ["OPP-0", "OPP-2"]
    assert codes(opponent.break_zone) == ["OPP-1"]
    assert active.hand == []
    assert codes(active.break_zone) == []


def test_argath_headless_discards_first_card_and_empty_hand_is_a_no_op():
    game = make_game()
    opponent = game.state.players[1]
    opponent.hand = cards("OPP", 2)
    enter_character(game, "1-033C", controller=0)
    assert codes(opponent.hand) == ["OPP-1"]
    assert codes(opponent.break_zone) == ["OPP-0"]

    empty = make_game()
    enter_character(empty, "1-033C", controller=0)
    assert empty.state.players[1].break_zone == []
    assert empty.state.winner is None


def test_argath_controlled_by_second_player_targets_first_player():
    game = make_game()
    first, second = game.state.players
    first.hand = cards("P0", 2)
    second.hand = cards("P1", 2)

    enter_character(game, "1-033C", controller=1)

    assert codes(first.break_zone) == ["P0-0"]
    assert len(second.hand) == 2


# ---------------------------------------------------------------------------
# Bard 1-036C
# ---------------------------------------------------------------------------


def test_bard_pays_ice_dull_and_self_break_then_opponent_discards():
    calls: list = []
    game = make_game(discard_selector=recording_discard_selector(calls))
    active, opponent = game.state.players
    bard = add_backup(game, 0, "1-036C")
    active.backups.append(backup("Ice", 1))
    opponent.hand = cards("OPP", 2)

    activate(game, bard)

    assert bard not in active.backups
    assert bard.card in active.break_zone
    assert active.backups[0].dull  # Ice CP paid by the other Backup
    assert calls == [(1, ("OPP-0", "OPP-1"))]
    assert codes(opponent.break_zone) == ["OPP-0"]
    assert codes(opponent.hand) == ["OPP-1"]


def test_bard_needs_ice_cp_and_an_active_bard():
    game = make_game()
    bard = add_backup(game, 0, "1-036C")
    assert not [a for a in activated_actions(game) if a.ability_id.startswith("1-036C")]

    game.state.players[0].backups.append(backup("Ice", 1))
    bard.dull = True
    assert not [a for a in activated_actions(game) if a.ability_id.startswith("1-036C")]


def test_bard_follows_cr_priority_windows():
    """Bard is an ordinary action ability (no timing restriction printed).

    CR 10.1.3: the defender's block declaration gives no priority, so Bard is
    not offered there. CR 10.1.3.6 / 10.1.4.4: players receive priority after
    the block and in Damage Resolution and may use action abilities.
    """
    game = make_game()
    add_backup(game, 0, "1-036C")
    game.state.players[0].backups.append(backup("Ice", 1))

    def bard_actions(window):
        return [
            a
            for a in activated_actions(game, window=window)
            if a.ability_id.startswith("1-036C")
        ]

    assert not bard_actions("blocker_declaration")
    for window in (None, "attack_declaration", "block_response", "damage_response"):
        assert bard_actions(window), window


# ---------------------------------------------------------------------------
# Kuja 1-037H
# ---------------------------------------------------------------------------


def test_kuja_chosen_by_opponent_summon_makes_that_opponent_discard_first():
    game = make_game()
    active, opponent = game.state.players
    kuja = add_forward(game, 1, "1-037H")
    active.hand = cards("P0", 2)
    opponent.hand = cards("P1", 2)
    select_permanent(game, kuja)

    play_summon(game, "1-023R", controller=0)  # Brynhildr: 7000 damage

    assert codes(active.break_zone) == ["P0-0"]
    assert len(active.hand) == 1
    assert len(opponent.hand) == 2
    assert kuja.damage == 7000
    log = game.state.log
    discard_at = next(i for i, line in enumerate(log) if "discards P0-0" in line)
    choose_at = next(i for i, line in enumerate(log) if "chooses" in line)
    assert choose_at < discard_at


def test_kuja_chosen_by_own_summon_does_not_trigger():
    game = make_game()
    kuja = add_forward(game, 0, "1-037H")
    game.state.players[0].hand = cards("P0", 2)
    game.state.players[1].hand = cards("P1", 2)
    select_permanent(game, kuja)

    play_summon(game, "1-023R", controller=0)

    assert game.state.players[0].break_zone == []
    assert game.state.players[1].break_zone == []


def test_kuja_chosen_by_opponent_activated_ability_and_ex_burst():
    game = make_game()
    active = game.state.players[0]
    kuja = add_forward(game, 1, "1-037H")
    active.hand = cards("P0", 3)
    black_mage = add_backup(game, 0, "1-010C")  # Black Mage: choose a Forward
    active.backups.append(backup("Fire", 1))
    select_permanent(game, kuja)

    activate(game, black_mage)

    assert codes(active.break_zone).count("P0-0") == 1
    assert len(active.hand) == 2

    ex_game = make_game()
    ex_kuja = add_forward(ex_game, 1, "1-037H")
    ex_game.state.players[0].hand = cards("P0", 1)
    select_permanent(ex_game, ex_kuja)
    assert ex_game._resolve_ex_burst(0, CARDS.get("1-023R"))
    assert codes(ex_game.state.players[0].break_zone) == ["P0-0"]


def test_kuja_not_chosen_or_suppressed_does_not_trigger():
    game = make_game()
    kuja = add_forward(game, 1, "1-037H")
    other = add_forward(game, 1, "1-014C")
    game.state.players[0].hand = cards("P0", 1)
    select_permanent(game, other)
    play_summon(game, "1-023R", controller=0)
    assert game.state.players[0].hand and kuja.damage == 0

    kuja.abilities_suppressed_turn = game.state.turn
    select_permanent(game, kuja)
    play_summon(game, "1-023R", controller=0)
    assert len(game.state.players[0].hand) == 1


# ---------------------------------------------------------------------------
# Sephiroth 1-044R
# ---------------------------------------------------------------------------


def test_sephiroth_each_player_discards_two_turn_player_first():
    calls: list = []
    game = make_game(discard_selector=recording_discard_selector(calls))
    first, second = game.state.players
    first.hand = cards("P0", 3)
    second.hand = cards("P1", 1)

    sephiroth = enter_character(game, "1-044R", controller=0)

    assert has_keyword(sephiroth, "First Strike", game.state.turn, game)
    assert [player for player, _hand in calls] == [0, 0, 1]
    assert codes(first.hand) == ["P0-2"]
    assert codes(first.break_zone) == ["P0-0", "P0-1"]
    assert second.hand == []  # short hand discards what it has
    assert codes(second.break_zone) == ["P1-0"]


def test_sephiroth_order_follows_turn_player_not_controller():
    calls: list = []
    game = make_game(discard_selector=recording_discard_selector(calls))
    for index, player in enumerate(game.state.players):
        player.hand = cards(f"P{index}", 2)
    game.state.turn_player = 1

    enter_character(game, "1-044R", controller=0)

    assert [player for player, _hand in calls] == [1, 1, 0, 0]
    assert all(player.hand == [] for player in game.state.players)


# ---------------------------------------------------------------------------
# Nooj 1-051R
# ---------------------------------------------------------------------------


def test_nooj_enters_opponent_discards_and_leaving_lets_opponent_draw():
    game = make_game()
    active, opponent = game.state.players
    opponent.hand = cards("OPP", 1)
    opponent.deck = cards("ODECK", 3)
    active_deck = list(active.deck)

    nooj = enter_character(game, "1-051R", controller=0)
    assert codes(opponent.break_zone) == ["OPP-0"]

    game.break_permanent(active, nooj)

    assert codes(opponent.hand) == ["ODECK-0"]
    assert codes(opponent.deck) == ["ODECK-1", "ODECK-2"]
    assert active.deck == active_deck
    assert nooj.card in active.break_zone


def test_nooj_return_to_hand_also_lets_opponent_draw_once():
    game = make_game()
    active, opponent = game.state.players
    nooj = add_forward(game, 0, "1-051R")
    opponent.deck = cards("ODECK", 2)

    LuaTarget(game, nooj, controller=1).return_to_hand()
    game.ability_resolver.resolve_all(game)

    assert codes(opponent.hand) == ["ODECK-0"]
    assert nooj.card in active.hand


def test_nooj_leave_trigger_ignores_other_own_characters_leaving():
    game = make_game()
    active, opponent = game.state.players
    add_forward(game, 0, "1-051R")
    other = add_forward(game, 0, "1-014C")
    opponent.deck = cards("ODECK", 2)

    game.break_permanent(active, other)

    assert opponent.hand == []


def test_nooj_leaving_with_opponent_empty_deck_makes_opponent_lose():
    game = make_game()
    active, opponent = game.state.players
    nooj = add_forward(game, 0, "1-051R")
    opponent.deck = []

    game.break_permanent(active, nooj)

    assert game.state.winner == 0


# ---------------------------------------------------------------------------
# Thief 1-069C / 1-070C
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", ["1-069C", "1-070C"])
def test_thief_mills_only_the_opponent_top_card(code):
    ex_burst_calls: list = []
    game = make_game(
        ex_burst_selector=lambda *args: ex_burst_calls.append(args) or True
    )
    active, opponent = game.state.players
    opponent.deck = cards("ODECK", 3, ex_burst=True)
    active_deck = list(active.deck)

    enter_character(game, code, controller=0)

    assert codes(opponent.break_zone) == ["ODECK-0"]
    assert codes(opponent.deck) == ["ODECK-1", "ODECK-2"]
    assert active.deck == active_deck
    assert active.break_zone == []
    assert ex_burst_calls == []  # milling is not damage: no EX Burst


@pytest.mark.parametrize("code", ["1-069C", "1-070C"])
def test_thief_with_empty_opponent_deck_does_nothing_and_no_loss(code):
    game = make_game()
    game.state.players[1].deck = []

    enter_character(game, code, controller=0)

    assert game.state.players[1].break_zone == []
    assert game.state.winner is None


# ---------------------------------------------------------------------------
# Rikku 1-089H
# ---------------------------------------------------------------------------


def test_rikku_wind_dull_mills_one_opponent_card():
    game = make_game()
    active, opponent = game.state.players
    rikku = add_backup(game, 0, "1-089H")
    active.backups.append(backup("Wind", 1))
    opponent.deck = cards("ODECK", 3)
    hand_before = list(active.hand)

    activate(game, rikku)

    assert rikku.dull
    assert codes(opponent.break_zone) == ["ODECK-0"]
    assert active.hand == hand_before


def test_rikku_mug_needs_special_discard_and_mills_two_then_draws():
    game = make_game()
    active, opponent = game.state.players
    rikku = add_backup(game, 0, "1-089H")
    active.backups.append(backup("Wind", 1))
    opponent.deck = cards("ODECK", 3)
    active.deck = cards("MINE", 2)

    assert not [
        a for a in activated_actions(game) if a.ability_id.endswith(":lua-activated2")
    ]

    active.hand = [CARDS.get("1-089H")]
    activate(game, rikku, ":lua-activated2", special=True)

    assert rikku.dull
    assert codes(active.break_zone) == ["1-089H"]  # Special cost discard
    # top card first, so the old top card is lower in the Break Zone
    assert codes(opponent.break_zone) == ["ODECK-0", "ODECK-1"]
    assert codes(opponent.deck) == ["ODECK-2"]
    assert codes(active.hand) == ["MINE-0"]
    assert opponent.hand == []


def test_rikku_mug_with_short_opponent_deck_mills_what_remains():
    game = make_game()
    active, opponent = game.state.players
    rikku = add_backup(game, 0, "1-089H")
    active.backups.append(backup("Wind", 1))
    active.hand = [CARDS.get("1-089H")]
    opponent.deck = cards("ODECK", 1)
    active.deck = cards("MINE", 1)

    activate(game, rikku, ":lua-activated2", special=True)

    assert codes(opponent.break_zone) == ["ODECK-0"]
    assert opponent.deck == []
    assert codes(active.hand) == ["MINE-0"]
    assert game.state.winner is None


def test_rikku_mug_draw_from_empty_own_deck_loses():
    game = make_game()
    active = game.state.players[0]
    rikku = add_backup(game, 0, "1-089H")
    active.backups.append(backup("Wind", 1))
    active.hand = [CARDS.get("1-089H")]
    active.deck = []

    activate(game, rikku, ":lua-activated2", special=True)

    assert game.state.winner == 1
