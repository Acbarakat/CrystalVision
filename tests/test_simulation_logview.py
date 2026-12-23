"""Tests for the pygame action log panel (``engine.logview``).

The panel is visual only: it reads the (already filtered) log strings and
never changes the game. Parsing, recap and tracking tests need no display;
drawing tests use the dummy SDL video driver.
"""

import pytest

from crystalvision.simulation.engine import logview
from crystalvision.simulation.engine.logview import (
    LogTracker,
    build_recap,
    find_chain,
    parse_entry,
    wrap_text,
)

from .test_simulation_ui import make_card, make_game

NAMES = ("Alice", "Bob")

# A Summon on top of an auto-ability: two stack items, two consequences.
CHAIN = [
    "[turn 4] Alice plays 1-001H Cloud",
    "[turn 4] 1-010C Fire (Summon) is put on the stack",
    "[turn 4] 1-020R Aerith auto-ability is put on the stack",
    "[turn 4] 1-020R Aerith auto-ability resolves",
    "[turn 4] 1-020R Aerith - auto ability: draws 1 card(s)",
    "[turn 4] 1-010C Fire (Summon) resolves",
    "[turn 4] 1-010C Fire - activated ability: deals damage to 1-002H Zack (Forward)",
    "[turn 4] 1-002H Zack breaks",
    "[turn 4] 1-002H Zack is put in the Break Zone",
    "[turn 4] Bob takes 1 damage (3)",
]


class Clock:
    def __init__(self, t=1000):
        self.t = t

    def __call__(self):
        return self.t


def parsed(lines, names=NAMES):
    return [parse_entry(i, raw, names) for i, raw in enumerate(lines)]


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Turn for Alice", logview.TURN),
        ("Bob wins", logview.WIN),
        ("Turn limit reached", logview.WIN),
        ("Alice attacks with 1-001H", logview.ATTACK),
        ("Unblocked attack on Bob", logview.ATTACK),
        ("1-002H Zack (Forward) blocks 1-001H Cloud (Forward)", logview.BLOCK),
        ("No block is declared", logview.BLOCK),
        ("Bob takes 2 damage (4)", logview.DAMAGE),
        ("1-002H Zack breaks", logview.BREAK),
        ("1-010C Fire (Summon) is put on the stack", logview.STACK),
        ("1-010C Fire (Summon) resolves", logview.RESOLVE),
        ("Alice draws 2 card(s)", logview.DRAW),
        ("Alice discards 1-001H Cloud", logview.DISCARD),
        ("Alice plays 1-001H Cloud", logview.PLAY),
        ("1-003H EX Burst resolves", logview.EX_BURST),
        ("1-005H returns to hand", logview.MOVE),
        ("1-020R Aerith - activated ability: activates Aerith", logview.ABILITY),
        ("Something unexpected", logview.INFO),
    ],
)
def test_classify(text, kind):
    assert logview.classify(text) == kind


def test_parse_entry_turn_seat_and_codes():
    entry = parse_entry(
        7, "[turn 12] Bob plays 1-001H Cloud over 11-062R/PR-055", NAMES
    )
    assert (entry.index, entry.turn, entry.seat) == (7, 12, 1)
    assert entry.text == "Bob plays 1-001H Cloud over 11-062R/PR-055"
    assert entry.codes == ("1-001H", "11-062R/PR-055")
    # Names are matched as whole leading words; effects have no seat.
    assert parse_entry(0, "[turn 1] Alicia plays 1-001H", NAMES).seat is None
    assert parse_entry(0, "[turn 1] 1-001H Cloud - x: y", NAMES).seat is None
    assert parse_entry(0, "[turn 1] Turn for Bob", NAMES).seat == 1
    # Unprefixed text still parses.
    assert parse_entry(0, "Alice draws 1 card(s)", NAMES).turn is None


def test_codes_ignore_look_alikes():
    entry = parse_entry(0, "[turn 1] Alice plays the 12-34 of 5-0001", NAMES)
    assert entry.codes == ()


# ----------------------------------------------------------------------
# Recap
# ----------------------------------------------------------------------
def test_find_chain_balances_stack_in_and_out():
    entries = parsed(CHAIN)
    chain = find_chain(entries)
    assert chain == range(1, 10)  # from the first "put on the stack" to the end
    assert find_chain(entries, stack_depth=1) is None  # still resolving
    assert find_chain(parsed(CHAIN[:2])) is None  # nothing resolved yet
    assert find_chain([]) is None


def test_find_chain_does_not_swallow_earlier_chains():
    earlier = [
        "[turn 3] 1-001H Cloud auto-ability is put on the stack",
        "[turn 3] 1-001H Cloud auto-ability resolves",
    ]
    entries = parsed(earlier + CHAIN)
    assert find_chain(entries).start == len(earlier) + 1


def test_build_recap_lists_items_effects_and_totals():
    entries = parsed(CHAIN)
    recap = build_recap(entries[1:])
    assert recap.title == "What just happened - 2 stack items resolved"
    assert recap.lines[0] == "1-020R Aerith auto-ability"
    assert "  auto ability: draws 1 card(s)" in recap.lines
    assert "1-010C Fire (Summon)" in recap.lines
    assert recap.summary == "2 resolved / 1 break / 1 damage to players / 1 card drawn"
    assert (recap.first, recap.last) == (1, 9)


def test_small_stacks_are_not_recapped():
    single = parsed(
        [
            "[turn 1] 1-001H Cloud auto-ability is put on the stack",
            "[turn 1] 1-001H Cloud auto-ability resolves",
            "[turn 1] 1-001H Cloud - auto ability: draws 1 card(s)",
        ]
    )
    assert build_recap(single) is None
    assert build_recap(parsed(["[turn 1] Alice plays 1-001H Cloud"])) is None
    # One item with enough consequences is still "big".
    busy = parsed(
        [
            "[turn 1] 1-010C Fire (Summon) is put on the stack",
            "[turn 1] 1-010C Fire (Summon) resolves",
            "[turn 1] 1-010C Fire - activated ability: deals damage to 1-002H Zack",
            "[turn 1] 1-002H Zack breaks",
            "[turn 1] 1-002H Zack is put in the Break Zone",
        ]
    )
    assert build_recap(busy) is not None


# ----------------------------------------------------------------------
# Tracker: highlight + recap lifetime
# ----------------------------------------------------------------------
def test_tracker_ingests_incrementally_and_highlights_latest_event():
    clock = Clock()
    tracker = LogTracker(clock)
    log = ["[turn 1] Turn for Alice"]
    assert [e.index for e in tracker.update(log, NAMES)] == [0]
    assert tracker.update(log, NAMES) == []  # idempotent per frame

    clock.t += 100
    log += ["[turn 1] Alice draws 1 card(s)", "[turn 1] Alice plays 1-001H Cloud"]
    assert [e.index for e in tracker.update(log, NAMES)] == [1, 2]
    assert tracker.latest() == 2
    # The whole event batch is tinted, then fades once nothing animates.
    assert tracker.tint(1) == pytest.approx(1.0, abs=0.1)
    assert tracker.tint(0) == 0.0
    clock.t += logview.NEW_MS
    assert tracker.tint(1) == 0.0
    # ... but it holds while an animation is still running.
    assert tracker.tint(1, animating=True) == 1.0


def test_tracker_first_ingest_is_history_not_an_event():
    tracker = LogTracker(Clock())
    tracker.update(CHAIN, NAMES)
    assert tracker.batch_first == tracker.batch_last == len(CHAIN) - 1
    assert tracker.recap is None


def test_tracker_builds_recap_once_the_stack_is_empty():
    clock = Clock()
    tracker = LogTracker(clock)
    log = [CHAIN[0]]
    tracker.update(log, NAMES)
    for line in CHAIN[1:6]:
        log.append(line)
        tracker.update(log, NAMES, stack_depth=1)  # mid-resolution
    assert tracker.recap_active() is None
    for line in CHAIN[6:]:
        log.append(line)
    tracker.update(log, NAMES, stack_depth=0)
    recap = tracker.recap_active()
    assert recap is not None and "2 stack items" in recap.title

    # Not rebuilt for the same chain, and it expires.
    tracker.dismiss_recap()
    tracker.update(log, NAMES, stack_depth=0)
    assert tracker.recap_active() is None
    assert tracker.show_recap() is True
    assert tracker.recap_active() is recap
    clock.t += logview.RECAP_MS + 1
    assert tracker.recap_active() is None


def test_tracker_recap_survives_chain_split_across_frames():
    # The whole chain can arrive between two frames (a fast agent).
    tracker = LogTracker(Clock())
    log = [CHAIN[0]]
    tracker.update(log, NAMES)
    tracker.update(log + CHAIN[1:], NAMES, stack_depth=0)
    assert tracker.recap_active() is not None


def test_tracker_resets_when_the_log_shrinks():
    tracker = LogTracker(Clock())
    tracker.update(CHAIN, NAMES)
    tracker.update(["[turn 1] Alice draws 1 card(s)"], NAMES)
    assert [e.text for e in tracker.entries] == ["Alice draws 1 card(s)"]


def test_show_recap_without_one_is_a_noop():
    assert LogTracker(Clock()).show_recap() is False


# ----------------------------------------------------------------------
# Layout helpers
# ----------------------------------------------------------------------
class FakeFont:
    def size(self, text):
        return (len(text) * 8, 16)


def test_wrap_text_wraps_truncates_and_splits_long_words():
    font = FakeFont()
    assert wrap_text(font, "aa bb cc dd", 40, 5) == ["aa bb", "cc dd"]
    assert wrap_text(font, "", 40, 2) == [""]
    long = wrap_text(font, "x" * 30, 80, 5)
    assert all(font.size(line)[0] <= 80 for line in long) and "".join(long) == "x" * 30
    clipped = wrap_text(font, "word " * 20, 80, 2)
    assert len(clipped) == 2 and clipped[-1].endswith("...")
    assert font.size(clipped[-1])[0] <= 80


@pytest.mark.parametrize("height", [600, 900, 1200, 1600])
def test_panel_rect_stays_in_window_clear_of_centre_bar_and_piles(height):
    width = height * 9 // 5
    for collapsed in (False, True):
        x, y, w, h = logview.panel_rect_for(width, height, collapsed, 40)
        assert x >= 0 and y >= 0 and x + w <= width and y + h <= height
        assert y >= height // 2 + 28 or collapsed
        if not collapsed and height >= 900:
            # Below the bottom player's Deck / Break pile labels.
            assert y >= height - 376
    expanded = logview.panel_rect_for(width, height, False)
    assert expanded[3] <= logview.LOG_MAX_HEIGHT + logview.MARGIN


def test_panel_avoids_the_centred_action_panel():
    x, _y, w, _h = logview.panel_rect_for(1620, 900, False, 0, avoid_width=900)
    assert x >= (1620 + 900) // 2  # right of the action panel's edge
    assert w >= logview.LOG_MIN_WIDTH


# ----------------------------------------------------------------------
# Window integration (dummy video driver)
# ----------------------------------------------------------------------
@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    return pytest.importorskip("pygame")


def make_ui(pg, height=1000, **kwargs):
    from crystalvision.simulation.engine.agents import RandomAgent
    from crystalvision.simulation.engine.ui import PygameUI

    game = make_game()
    game.active_player().hand = [make_card("HAND", cost=0)]
    return PygameUI(
        game,
        choice_agent=RandomAgent(seed=1),
        ai_delay_ms=0,
        end_delay_ms=0,
        screen_height=height,
        **kwargs,
    )


@pytest.fixture
def ui(pg):
    instance = make_ui(pg)
    instance.log_panel.tracker._clock = Clock()
    yield instance
    pg.quit()


def record(ui, *lines):
    for line in lines:
        ui.game.state.record(line)


def test_draw_places_panel_in_free_corner(ui):
    ui._draw(None)
    panel = ui.log_panel
    width, height = ui.renderer.inner.screen.get_size()
    assert panel.rect is not None
    assert pg_rect_inside(panel.rect, width, height)
    assert panel.rect.bottom <= height and panel.rect.right <= width
    # Clear of the player name plates (bottom-left) and the centre bar.
    assert panel.rect.left > 900 and panel.rect.top > height // 2


def pg_rect_inside(rect, width, height):
    return (
        rect.left >= 0
        and rect.top >= 0
        and rect.right <= width
        and rect.bottom <= height
    )


def test_log_follows_the_game_and_highlights_newest(ui):
    ui._draw(None)
    first = len(ui.log_panel.tracker.entries)
    record(ui, "Alice attacks with 1-001H", "Bob takes 1 damage (1)")
    ui._draw(None)
    tracker = ui.log_panel.tracker
    assert len(tracker.entries) == first + 2
    assert tracker.latest() == len(ui.game.state.log) - 1
    assert tracker.entries[-1].kind == logview.DAMAGE


def test_log_shows_only_filtered_entries(ui):
    # Hidden-information wording is rewritten exactly like the old log.
    record(ui, "Alice - Search: chooses not to find")
    ui._draw(None)
    assert ui.log_panel.tracker.entries[-1].text.endswith("finds no card")
    assert not any(
        "chooses not to find" in e.text for e in ui.log_panel.tracker.entries
    )


def test_recap_pins_after_a_big_stack_and_can_be_dismissed(ui, pg):
    ui._draw(None)
    record(ui, *[line.split("] ", 1)[1] for line in CHAIN[1:5]])
    ui.game.state.stack.append(object())  # still resolving
    ui._draw(None)
    assert ui.log_panel.recap_rect is None
    ui.game.state.stack.clear()
    record(ui, *[line.split("] ", 1)[1] for line in CHAIN[5:]])
    ui._draw(None)
    panel = ui.log_panel
    assert panel.recap_rect is not None and panel.rect.contains(panel.recap_rect)

    click = pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=panel.recap_rect.center)
    assert ui._process_event(click, [object()]) == (False, None)
    ui._draw(None)
    assert panel.recap_rect is None
    # R brings it back.
    ui._process_event(pg.event.Event(pg.KEYDOWN, key=pg.K_r), [object()])
    ui._draw(None)
    assert panel.recap_rect is not None


def test_wheel_scrolls_log_only_over_the_panel(ui, pg):
    ui._draw(None)
    record(ui, *[f"Alice draws {n} card(s)" for n in range(1, 60)])
    ui._draw(None)
    panel = ui.log_panel
    actions = [object(), object()]

    ui.renderer.hover_pos = panel.rect.center
    wheel = pg.event.Event(pg.MOUSEWHEEL, x=0, y=1)
    assert ui._process_event(wheel, actions) == (False, None)
    assert panel.scroll > 0 and ui.scroll == 0
    ui._draw(None)
    assert panel.scroll <= panel._total  # clamped on draw

    ui._process_event(pg.event.Event(pg.MOUSEWHEEL, x=0, y=-50), actions)
    assert panel.scroll == 0 and panel.unseen == 0

    # Elsewhere the wheel still drives the action list.
    ui.renderer.hover_pos = (5, 5)
    ui._process_event(wheel, actions)
    assert panel.scroll == 0


def test_new_entries_do_not_yank_a_scrolled_back_log(ui, pg):
    ui._draw(None)
    record(ui, *[f"Alice draws {n} card(s)" for n in range(1, 60)])
    ui._draw(None)
    panel = ui.log_panel
    panel.scroll_by(200)
    ui._draw(None)
    record(ui, "Alice draws 9 card(s)")
    ui._draw(None)
    assert panel.scroll > 0 and panel.unseen == 1
    panel.follow_latest()
    ui._draw(None)
    assert panel.scroll == 0 and panel.unseen == 0


def test_toggle_key_and_header_click_collapse_the_panel(ui, pg):
    ui._draw(None)
    panel = ui.log_panel
    full_height = panel.rect.height
    ui._process_event(pg.event.Event(pg.KEYDOWN, key=pg.K_l), [object()])
    ui._draw(None)
    assert panel.collapsed is True and panel.rect.height < full_height / 2

    click = pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=panel.header_rect.center)
    assert ui._process_event(click, [object()]) == (False, None)
    ui._draw(None)
    assert panel.collapsed is False and panel.rect.height == full_height


def test_clicking_the_log_never_picks_an_action(ui, pg):
    ui._draw(None)
    actions = [object(), object()]
    ui.row_rects = [ui.log_panel.rect, ui.log_panel.rect]  # even if rows overlap
    click = pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=ui.log_panel.rect.center)
    assert ui._process_event(click, actions) == (False, None)


def test_action_panel_over_the_log_keeps_input(ui, pg):
    ui._draw(None)
    panel = ui.log_panel
    cover = pg.Rect(panel.rect)  # another overlay on top of the log
    ui.overlay_rects.append(cover)
    ui.renderer.hover_pos = panel.rect.center
    assert ui._over_log(panel.rect.center) is False
    ui.overlay_rects.pop()
    assert ui._over_log(panel.rect.center) is True


def test_small_windows_default_to_a_collapsed_strip(pg):
    ui = make_ui(pg, height=700)
    try:
        record(ui, "Alice draws 1 card(s)")
        ui._draw(None)
        panel = ui.log_panel
        assert panel.is_collapsed(700) and panel.rect.height < 90
        ui.log_panel.toggle(700)  # the user can still open it
        ui._draw(None)
        assert panel.rect.height > 200
    finally:
        pg.quit()


def test_thumbnails_only_for_cards_that_have_art(ui, pg, tmp_path):
    inner = ui.renderer.inner
    art = pg.Surface((142, 197))
    art.fill((90, 30, 30))
    pg.image.save(art, str(tmp_path / "1-001H_eg.jpg"))
    inner.__dict__["card_image_dir"] = str(tmp_path)  # cached_property override
    ui._draw(None)
    record(ui, "Alice plays 1-001H Cloud and 1-999H Nobody")
    ui._draw(None)
    panel = ui.log_panel
    row = panel._rows[panel.tracker.entries[-1].index]
    assert row.thumbs == ["1-001H"]  # no art for 1-999H: text only
    assert row.height >= logview.THUMB_HEIGHT


def test_icons_draw_for_every_kind(pg):
    surface = pg.Surface((40, 40))
    for kind in logview.KIND_COLORS:
        surface.fill((0, 0, 0))
        logview.draw_kind_icon(
            pg, surface, kind, pg.Rect(10, 10, 18, 18), logview.KIND_COLORS[kind]
        )
        assert surface.get_bounding_rect().width > 0, kind


def test_drawing_the_log_never_changes_the_game(ui):
    ui._draw(None)
    before = list(ui.game.state.log)
    record(ui, *[line.split("] ", 1)[1] for line in CHAIN])
    expected = before + list(ui.game.state.log[len(before) :])
    ui._draw(None)
    assert ui.game.state.log == expected


def test_cards_under_the_log_are_not_hoverable(ui):
    ui._draw(None)
    rect = ui.log_panel.rect
    ui.renderer.inner.card_hit_rects.append(
        (rect.inflate(-10, -10), make_card("UNDER"))
    )
    assert ui._covered(rect.center)
    assert ui._hovered_card_at(rect.center) is None
    assert not ui._covered((5, 5))
