"""Table presentation and player metrics (issue #114).

Visual only: nothing here may change the game, and the EX Burst odds may
only use information the viewer is allowed to have (own deck: a count).
"""

import random
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from crystalvision.simulation.engine import metrics
from crystalvision.simulation.engine.state import Phase, Step

from .test_simulation_hover_preview import board_game
from .test_simulation_ui import make_card, make_game
from .test_simulation_visibility import (
    SCREEN_HEIGHT,
    frame,
    install_spies,
    make_renderer,
)


@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    yield pytest.importorskip("pygame")


def with_ex_bursts(deck, indexes):
    """Copy of ``deck`` with EX Burst set on exactly the cards at ``indexes``."""
    return [replace(card, ex_burst=n in indexes) for n, card in enumerate(deck)]


def burst_game(own=(0, 1, 2), other=(3, 4)):
    game = board_game()
    for seat, indexes in enumerate((own, other)):
        player = game.state.players[seat]
        player.deck = with_ex_bursts(list(player.deck), set(indexes))
    return game


# ----------------------------------------------------------------------
# Pure metrics
# ----------------------------------------------------------------------
def test_ex_burst_odds_counts_only():
    deck = with_ex_bursts([make_card(f"C{n}") for n in range(40)], {1, 5, 9, 33})
    assert metrics.ex_burst_odds(deck) == (4, 40, 10.0)
    assert metrics.ex_burst_odds([]) == (0, 0, None)
    assert metrics.format_percent(10.0) == "10%"
    assert metrics.format_percent(None) == "-"


def test_ex_burst_odds_ignore_deck_order():
    deck = with_ex_bursts([make_card(f"C{n}") for n in range(30)], {0, 7, 8})
    expected = metrics.ex_burst_odds(deck)
    for seed in range(5):
        shuffled = list(deck)
        random.Random(seed).shuffle(shuffled)
        assert metrics.ex_burst_odds(shuffled) == expected


@pytest.mark.parametrize(
    "seat,viewer,mode,visible",
    [
        (0, 0, "forget", True),
        (1, 0, "forget", False),
        (1, 1, "persist", True),
        (0, 1, "persist", False),
        (1, 0, "all", True),
        (1, None, "all", True),
        (0, None, "forget", False),
    ],
)
def test_ex_burst_visible_only_to_owner_or_in_all_mode(seat, viewer, mode, visible):
    assert metrics.ex_burst_visible(seat, viewer, mode) is visible


def test_seat_metrics_hide_opponent_deck_composition():
    state = burst_game().state
    mine = metrics.seat_metrics(state, 0, viewer=0)
    theirs = metrics.seat_metrics(state, 1, viewer=0)
    assert (mine.ex_in_deck, mine.ex_total) == (3, len(state.players[0].deck))
    assert mine.ex_percent == pytest.approx(100 * 3 / len(state.players[0].deck))
    assert metrics.ex_burst_text(mine) == (
        f"EX 3/{mine.ex_total} {metrics.format_percent(mine.ex_percent)}"
    )
    # Public counts only for the opponent.
    assert theirs.ex_in_deck is theirs.ex_total is theirs.ex_percent is None
    assert metrics.ex_burst_text(theirs) is None
    assert theirs.deck == len(state.players[1].deck)
    assert metrics.seat_metrics(state, 1, viewer=0, reveal_mode="all").ex_in_deck == 2


def test_seat_metrics_zone_counts_damage_and_cp():
    game = board_game()
    player = game.state.players[0]
    player.damage_zone = [make_card(f"D{n}") for n in range(5)]
    player.backups[0].dull = True
    seat = metrics.seat_metrics(game.state, 0, viewer=0, damage_to_lose=7)
    assert (seat.hand, seat.break_zone, seat.damage) == (3, 2, 5)
    assert (seat.damage_left, seat.damage_to_lose) == (2, 7)
    assert (seat.backups_active, seat.backups_total, seat.cp_ready) == (1, 2, 1)
    # Past the limit never goes negative.
    player.damage_zone = [make_card(f"D{n}") for n in range(9)]
    assert metrics.seat_metrics(game.state, 0, viewer=0).damage_left == 0


def test_turn_header_is_consistent_with_phase_tracker_labels():
    game = make_game()
    state = game.state
    state.turn, state.turn_player, state.phase = 4, 1, Phase.MAIN_1
    state.step, state.response_player, state.stack = None, None, []
    assert (
        metrics.turn_header(state)
        == f"Turn 4 - {state.players[1].name}'s turn - Main 1"
    )
    state.phase, state.step = Phase.ATTACK, Step.BLOCKER_DECLARATION
    state.response_player = 0
    header = metrics.turn_header(state)
    assert "Attack / Block" in header
    assert f"priority: {state.players[0].name}" in header
    state.stack = [object(), object()]
    assert header + " - stack 2" == metrics.turn_header(state)
    state.winner = 1
    assert metrics.turn_header(state).endswith(f"{state.players[1].name} wins")
    state.winner, state.draw = None, True
    assert metrics.turn_header(state).endswith("Draw")
    # Same strings the interactive UI's phase chips use.
    from crystalvision.simulation.engine import ui

    assert ui.PHASE_ORDER is metrics.PHASE_ORDER
    assert ui.STEP_LABELS is metrics.STEP_LABELS


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------
def rendered_texts(game, monkeypatch, **kwargs):
    renderer = make_renderer(game, reveal_all=False, **kwargs)
    _codes, _cards, texts = install_spies(renderer.inner, monkeypatch)
    renderer.render()
    return renderer, texts


def test_nameplate_chips_show_owner_ex_odds_only(pg, monkeypatch):
    game = burst_game()
    size = len(game.state.players[0].deck)
    pct = f"{100 * 3 / size:.0f}%"
    renderer, texts = rendered_texts(game, monkeypatch, viewer=0)
    assert f"EX 3/{size} {pct}" in texts
    assert not any(t.startswith("EX ") and t != f"EX 3/{size} {pct}" for t in texts)
    assert "Hand 3" in texts and "Deck %d" % size in texts and "Break 2" in texts
    assert "DMG 1/7 (6 left)" in texts and "CP 2/2" in texts
    renderer.close()


def test_hidden_deck_makeup_and_order_change_no_pixels(pg):
    """Frames carry only counts: the opponent's EX makeup is invisible."""
    reference = frame(make_renderer(burst_game(), reveal_all=False, viewer=0))
    # Opponent's deck: more EX Bursts, different order -> same frame.
    other = burst_game(other=(10, 11, 12, 13, 14, 15))
    other.state.players[1].deck.reverse()
    assert np.array_equal(
        reference, frame(make_renderer(other, reveal_all=False, viewer=0))
    )
    # The owner's own deck order is not shown either...
    own = burst_game()
    own.state.players[0].deck.reverse()
    assert np.array_equal(
        reference, frame(make_renderer(own, reveal_all=False, viewer=0))
    )
    # ...but the owner's EX count is (positive control).
    more = burst_game(own=(0, 1, 2, 3))
    assert not np.array_equal(
        reference, frame(make_renderer(more, reveal_all=False, viewer=0))
    )


def test_reveal_all_shows_both_ex_odds(pg, monkeypatch):
    renderer = make_renderer(burst_game(), reveal_all=True)
    _codes, _cards, texts = install_spies(renderer.inner, monkeypatch)
    renderer.render()
    assert sum(1 for t in texts if t.startswith("EX ")) == 2
    renderer.close()


def test_rendered_metrics_track_the_viewer_seat(pg):
    game = burst_game()
    for viewer in (0, 1):
        renderer = make_renderer(game, reveal_all=False, viewer=viewer)
        renderer.render()
        seats = renderer.inner.last_metrics
        assert [m.seat for m in seats] == [0, 1]
        assert seats[viewer].ex_known and not seats[1 - viewer].ex_known
        renderer.close()


def test_zone_labels_and_counts_are_drawn(pg, monkeypatch):
    game = board_game()
    renderer, texts = rendered_texts(game, monkeypatch, viewer=0)
    for label in ("Hand", "Backups", "Forwards", "Monsters"):
        assert label in texts
    assert "(3)" in texts  # hand count
    assert "2/5" in texts  # Backups of the 5 allowed
    assert "Damage (1)" in texts and "Deck (50)" not in texts
    assert f"Deck ({len(game.state.players[0].deck)})" in texts
    assert "6 to lose" in texts
    renderer.close()


def test_backup_and_damage_limits_follow_game_rules(pg, monkeypatch):
    game = board_game()
    game.rules = replace(game.rules, max_backups=3, damage_to_lose=4)
    renderer, texts = rendered_texts(game, monkeypatch, viewer=0)
    assert "2/3" in texts and "3 to lose" in texts and "DMG 1/4 (3 left)" in texts
    renderer.close()


def test_active_player_side_is_emphasised(pg):
    from crystalvision.simulation.render import ACTIVE_SIDE_COLOR, BG_COLOR

    game = board_game()
    for turn_player in (0, 1):
        game.state.turn_player = turn_player
        renderer = make_renderer(game, reveal_all=False, viewer=0)
        renderer.render()
        screen = renderer.inner.screen
        bottom, top = (700, 1000), (700, 200)  # empty mat, away from any zone
        active, idle = (bottom, top) if turn_player == 0 else (top, bottom)
        assert tuple(screen.get_at(active))[:3] == ACTIVE_SIDE_COLOR
        assert tuple(screen.get_at(idle))[:3] == BG_COLOR
        renderer.close()


def test_large_hand_stays_on_screen_and_hoverable(pg):
    game = board_game()
    count = 22
    game.state.players[0].hand = [make_card(f"BIG-{n}") for n in range(count)]
    renderer = make_renderer(game, reveal_all=False, viewer=0)
    renderer.render()
    inner = renderer.inner
    rects = [r for r, c in inner.card_hit_rects if c.code.startswith("BIG-")]
    assert len(rects) == count
    assert max(r.right for r in rects) <= inner.screen_width
    assert [r.left for r in rects] == sorted(r.left for r in rects)
    # Each card keeps an exposed sliver, and the pointer there picks that card.
    for index, rect in enumerate(rects):
        assert rect.left > 0
        probe = (rect.left + 1, rect.centery)
        picked = inner.card_at(probe)
        assert picked.code == f"BIG-{index}"
    renderer.close()


def test_small_hands_do_not_cram(pg):
    game = board_game()
    renderer = make_renderer(game, reveal_all=False, viewer=0)
    renderer.render()
    inner = renderer.inner
    width = inner.get_card_back(84).get_width()
    assert inner._hand_step(1, width) == width - 12
    assert inner._hand_step(5, width) == width - 12
    assert inner._hand_step(50, width) >= 8
    assert 56 + 49 * inner._hand_step(50, width) + width <= inner.screen_width
    renderer.close()


def test_header_text_shrinks_beside_reserved_widget(pg, monkeypatch):
    game = board_game()
    game.state.stack = []
    renderer = make_renderer(game, reveal_all=False, viewer=0)
    inner = renderer.inner
    sizes = []
    monkeypatch.setattr(
        inner, "blit_text", lambda text, x, y, size=24, color=None: sizes.append(size)
    )
    box = SimpleNamespace(width=inner.screen_width, y=0, height=40)
    inner._draw_header("Turn 1 - A very long status line " * 3, box)
    assert sizes == [min(sizes)] and sizes[0] <= 22
    sizes.clear()
    inner.header_reserve = inner.screen_width - 100  # almost no room left
    inner._draw_header("Turn 1 - A very long status line " * 3, box)
    assert sizes[0] == 12
    renderer.close()


def test_rendering_does_not_touch_the_game(pg):
    game = burst_game()
    before = [
        (
            [c.code for c in p.deck],
            [c.code for c in p.hand],
            len(p.damage_zone),
            len(p.break_zone),
        )
        for p in game.state.players
    ]
    renderer = make_renderer(game, reveal_all=False, viewer=0)
    renderer.render()
    after = [
        (
            [c.code for c in p.deck],
            [c.code for c in p.hand],
            len(p.damage_zone),
            len(p.break_zone),
        )
        for p in game.state.players
    ]
    assert before == after
    assert SCREEN_HEIGHT == renderer.inner.screen_height
    renderer.close()
