"""Regression tests for controller-selected Backup field-limit reduction."""

from __future__ import annotations

import pytest

from crystalvision.simulation.engine.abilities import (
    CardEnteredField,
    CardLeftField,
)
from crystalvision.simulation.engine.actions import Payment, PlayCard
from crystalvision.simulation.engine.cards import Card
from crystalvision.simulation.engine.rules import Game, IllegalAction
from crystalvision.simulation.engine.state import Permanent, PlayerState


def make_card(code: str, kind: str = "Backup", name: str | None = None) -> Card:
    return Card(
        code=code,
        name=name or code,
        elements=("Fire",),
        cost=0,
        power=0,
        card_type=kind,
        multicard=True,
    )


def make_deck(prefix: str, size: int = 50) -> list[Card]:
    return [make_card(f"{prefix}-{index:03}", kind="Forward") for index in range(size)]


def make_game() -> Game:
    return Game([make_deck("A"), make_deck("B")], seed=1)


def backup(code: str) -> Permanent:
    return Permanent(make_card(code), dull=True, entered_turn=0)


def clear_player(game: Game) -> PlayerState:
    player = game.active_player()
    player.hand = []
    player.forwards = []
    player.backups = []
    player.monsters = []
    player.break_zone = []
    return player


def test_normal_play_at_capacity_is_not_legal_until_space_is_made():
    game = make_game()
    player = clear_player(game)
    player.backups = [backup(f"BK{index}") for index in range(5)]
    player.hand = [make_card("BK-NEW")]

    assert not any(
        isinstance(action, PlayCard) and action.hand_index == 0
        for action in game.legal_actions()
    )
    with pytest.raises(IllegalAction, match="Illegal action"):
        game.apply(PlayCard(0, Payment()), player_index=game.state.turn_player)
    assert len(player.backups) == 5
    assert len(player.hand) == 1

    # Once one Backup has been put in Break Zone, normal play is legal.
    game._break(player, player.backups[0])
    game.apply(PlayCard(0, Payment()), player_index=game.state.turn_player)
    remaining_codes = [permanent.card.code for permanent in player.backups]
    assert len(player.backups) == 5
    assert "BK-NEW" in remaining_codes
    assert not player.hand


def test_backup_overflow_controller_chooses_which_backup_breaks():
    game = make_game()
    player = clear_player(game)
    originals = [backup(f"BK{index}") for index in range(5)]
    player.backups = originals
    removed = originals[0]
    new_backup = backup("BK-NEW")
    offered = []

    def choose(_game, player_index, choices):
        offered.append((player_index, [card.card.code for card in choices]))
        return next(card for card in choices if card.card.code == "BK0")

    game.backup_overflow_selector = choose

    # Use effect deployment to exercise the shared non-paid entry path.
    result = game.deploy_card(player, new_backup.card)

    remaining_codes = [permanent.card.code for permanent in player.backups]
    assert len(player.backups) == 5
    assert "BK0" not in remaining_codes
    assert "BK-NEW" in remaining_codes
    assert removed.card.code in [card.code for card in player.break_zone]
    assert result.card.code == "BK-NEW"
    assert result in player.backups
    assert offered[0][1] == ["BK0", "BK1", "BK2", "BK3", "BK4", "BK-NEW"]


@pytest.mark.python_engine
def test_backup_overflow_preserves_enter_and_leave_events():
    game = make_game()
    player = clear_player(game)
    originals = [backup(f"BK{index}") for index in range(5)]
    player.backups = originals
    removed = originals[0]
    events = []
    game.ability_resolver.collect = lambda _game, event: events.append(event)
    game.ability_resolver.resolve_all = lambda _game: None
    game.backup_overflow_selector = lambda _game, _player, choices: next(
        permanent for permanent in choices if permanent.card.code == "BK0"
    )

    new_card = make_card("BK-NEW")
    result = game.deploy_card(player, new_card)

    entered = [
        event
        for event in events
        if isinstance(event, CardEnteredField)
        and event.source.card.code == new_card.code
    ]
    left = [
        event
        for event in events
        if isinstance(event, CardLeftField) and event.source is removed
    ]
    assert result in player.backups
    assert result.card.code == new_card.code
    assert len(entered) == 1
    assert len(left) == 1
    assert left[0].was_backup is True
    assert left[0].broken is True
    assert left[0].zone == "break_zone"
    assert removed.card in player.break_zone
    assert new_card in [permanent.card for permanent in player.backups]


def test_at_four_with_two_placed_reduces_one_extra_to_five():
    game = make_game()
    player = clear_player(game)
    player.backups = [backup(f"BK{index}") for index in range(4)]
    player.backups.extend([backup("BK-NEW-1"), backup("BK-NEW-2")])

    game._enforce_field_limits(player)

    assert len(player.backups) == 5
    assert len(player.break_zone) == 1


def test_backup_overflow_reduces_simultaneous_extras_one_at_a_time():
    game = make_game()
    player = clear_player(game)
    originals = [backup(f"BK{index}") for index in range(5)]
    player.backups = [*originals, backup("BK-NEW-1"), backup("BK-NEW-2")]
    calls: list[int] = []

    def choose_first(_game, _player, choices):
        calls.append(len(choices))
        return choices[0]

    game.backup_overflow_selector = choose_first
    game._enforce_field_limits(player)

    assert len(player.backups) == 5
    assert calls == [7, 6]
    assert len(player.break_zone) == 2
    assert originals[0].card in player.break_zone
    assert originals[1].card in player.break_zone


def test_backup_overflow_excludes_protected_backups_and_does_not_spin():
    game = make_game()
    player = clear_player(game)
    protected = backup("PROTECTED")
    protected.cannot_break_turn = game.state.turn
    player.backups = [protected, *[backup(f"BK{index}") for index in range(4)]]
    player.backups.append(backup("BK-NEW"))

    def choose_first(_game, _player, choices):
        assert all(choice is not protected for choice in choices)
        return choices[0]

    game.backup_overflow_selector = choose_first
    game._enforce_field_limits(player)

    assert len(player.backups) == 5
    assert protected in player.backups
    assert protected not in player.break_zone

    # Pathological all-protected overflow cannot legally reduce. It returns
    # instead of spinning; it is not marked rules-complete.
    blocked_game = make_game()
    blocked_player = clear_player(blocked_game)
    shielded = []
    for index in range(6):
        permanent = backup(f"SHIELDED{index}")
        permanent.cannot_break_turn = blocked_game.state.turn
        shielded.append(permanent)
    blocked_player.backups = shielded
    blocked_game._enforce_field_limits(blocked_player)
    assert len(blocked_player.backups) == 6


def test_backup_overflow_rejects_selection_outside_offered_breakable_backups():
    game = make_game()
    player = clear_player(game)
    player.backups = [backup(f"BK{index}") for index in range(6)]
    game.backup_overflow_selector = lambda _game, _player, _choices: backup("OTHER")

    with pytest.raises(ValueError, match="Backup overflow selection"):
        game._enforce_field_limits(player)
