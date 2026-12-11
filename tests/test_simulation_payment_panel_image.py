"""Card image and details in the interactive payment picker.

``PygameUI._payment_picker`` lists the Backups and Hand cards that can pay.
The highlighted source card now gets its image (full artwork, same renderer
path as the hover preview and the selected-action detail) plus its printed
text and applied effects in a side column. These tests cover the image
source and selection tracking, the printed-vs-active text, reveal gating
(forget / persist / all, face-down) and small screens.
"""

from dataclasses import replace

import numpy as np
import pytest

from crystalvision.simulation.engine.actions import PlayCard
from crystalvision.simulation.engine.state import Permanent

from .test_simulation_hover_preview import (
    _checker,
    apply_from,
    board_game,
    lebreau_card,
)
from .test_simulation_interactive_detail_image import (
    SCREEN_HEIGHT,
    FaceDownCard,
    _point_art,
    _solid,
)
from .test_simulation_ui import make_card

LEBREAU_ROW = "+1000 Power - Lebreau (1-030R) | Always (while Lebreau is in play)"


@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    yield pytest.importorskip("pygame")


def make_ui(game=None, screen_height=SCREEN_HEIGHT, **kwargs):
    from crystalvision.simulation.engine.ui import PygameUI

    return PygameUI(
        game or board_game(),
        choice_agent=None,
        ai_delay_ms=0,
        end_delay_ms=0,
        screen_height=screen_height,
        **kwargs,
    )


@pytest.fixture
def ui(pg):
    instance = make_ui()
    yield instance
    instance.renderer.pygame.quit()


class FrameTexts(list):
    def __init__(self):
        super().__init__()
        self.last = []


def spy_on(ui):
    """Record inspection-image lookups and every markup string drawn.

    ``texts`` is cumulative; ``texts.last`` holds only the latest frame.
    """
    inner = ui.renderer.inner
    codes, texts = [], FrameTexts()
    image = inner.get_inspection_card_image
    markup = inner.render_fftcg_markup

    def spy_image(code, *args, **kwargs):
        codes.append(code)
        return image(code, *args, **kwargs)

    def spy_markup(text, *args, **kwargs):
        texts.append(text)
        texts.last.append(text)
        return markup(text, *args, **kwargs)

    side = ui._payment_side

    def spy_side(*args, **kwargs):
        texts.last.clear()  # a new picker frame starts
        return side(*args, **kwargs)

    ui._payment_side = spy_side

    inner.get_inspection_card_image = spy_image
    inner.render_fftcg_markup = spy_markup
    return codes, texts


def run_picker(ui, pg, keys, action=None):
    """Post ``keys`` then Esc and run the picker; the last draw is kept."""
    pg.event.clear()
    for key in (*keys, pg.K_ESCAPE):
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=key))
    assert ui._payment_picker(action or PlayCard(0)) is None


def center_rgb(ui):
    return ui.renderer.inner.screen.get_at(ui.last_payment_image_rect.center)[:3]


# ----------------------------------------------------------------------
# Image source, selection and spent-CP stage
# ----------------------------------------------------------------------
def test_payment_image_scales_from_full_artwork_for_the_highlighted_source(
    ui, pg, tmp_path, monkeypatch
):
    inner = ui.renderer.inner
    thumb_dir, img_dir = _point_art(inner, tmp_path)
    pg.image.save(_checker(pg, 179, 250), str(thumb_dir / "ABK-0_eg.jpg"))
    pg.image.save(_checker(pg, 429, 600), str(img_dir / "ABK-0_eg.jpg"))
    ui.game.state.turn_player = 0

    seen = []
    original = pg.transform.smoothscale

    def spy(surface, size, *args, **kwargs):
        seen.append(surface.get_size())
        return original(surface, size, *args, **kwargs)

    monkeypatch.setattr(pg.transform, "smoothscale", spy)
    run_picker(ui, pg, [])  # row 0 is Backup 1 = ABK-0

    rect = ui.last_payment_image_rect
    assert rect is not None and rect.height > 90  # enlarged past board size
    assert inner.screen.get_rect().contains(rect)
    assert (429, 600) in seen and (179, 250) not in seen
    got = pg.surfarray.array3d(inner.screen.subsurface(rect)).astype(int)
    full = pg.image.load(str(img_dir / "ABK-0_eg.jpg"))
    direct = pg.surfarray.array3d(original(full, rect.size)).astype(int)
    thumb = pg.image.load(str(thumb_dir / "ABK-0_eg.jpg"))
    upscaled = pg.surfarray.array3d(original(thumb, rect.size)).astype(int)
    inset = (slice(2, -2), slice(2, -2))
    assert np.abs(got[inset] - direct[inset]).mean() < 1
    assert (
        np.abs(got[inset] - direct[inset]).mean()
        < np.abs(got[inset] - upscaled[inset]).mean()
    )


def test_payment_image_follows_selection_and_the_spent_cp_stage(ui, pg, tmp_path):
    inner = ui.renderer.inner
    _thumb_dir, img_dir = _point_art(inner, tmp_path)
    colors = {
        "ABK-0": (220, 10, 10),
        "ABK-1": (10, 200, 10),
        "AH-1": (10, 10, 220),
    }
    for code, color in colors.items():
        pg.image.save(_solid(pg, 429, 600, color), str(img_dir / f"{code}_eg.jpg"))
    ui.game.state.turn_player = 0
    codes, _texts = spy_on(ui)

    run_picker(ui, pg, [])
    red, green, blue = center_rgb(ui)
    assert red > 150 and green < 100 and blue < 100

    run_picker(ui, pg, [pg.K_DOWN])
    red, green, blue = center_rgb(ui)
    assert green > 150 and red < 100 and blue < 100

    run_picker(ui, pg, [pg.K_DOWN, pg.K_DOWN])  # first discardable Hand card
    red, green, blue = center_rgb(ui)
    assert blue > 150 and red < 100 and green < 100
    assert "AH-1" in codes

    # Select Backup 2, continue: the CP token's image is its source card's.
    run_picker(ui, pg, [pg.K_DOWN, pg.K_SPACE, pg.K_RETURN])
    red, green, blue = center_rgb(ui)
    assert green > 150 and red < 100 and blue < 100

    # Image rows never cover the clickable rows.
    assert all(
        not rect.colliderect(ui.last_payment_image_rect)
        for _index, rect in ui.payment_row_rects
    )


# ----------------------------------------------------------------------
# Printed and applied details
# ----------------------------------------------------------------------
def test_payment_details_show_printed_and_applied_effects_once(ui, pg):
    game = ui.game
    game.state.turn_player = 0
    player = game.state.players[0]
    printed = replace(
        make_card("PRN-BK", card_type="Backup"), text="Printed backup clause"
    )
    backup = Permanent(printed)
    player.backups = [backup, Permanent(lebreau_card())]
    # Draw the board once so the engine's applied-effects provider is live.
    ui._draw([PlayCard(0)])
    target = apply_from(game, player.backups[1])._wrap_target(backup)
    target.gain_power(2000)
    target.grant_keyword("Haste")
    _codes, texts = spy_on(ui)

    run_picker(ui, pg, [])  # Backup 1 with two active effects
    body = next(text for text in texts.last if "Printed backup clause" in text)
    printed_part, _sep, active_part = body.partition("Effects applied:")
    assert printed_part.count("Printed backup clause") == 1
    assert "Card" not in printed_part  # applied rows are not printed text
    assert "+2000 Power - Lebreau (1-030R) | Until end of turn" in active_part
    assert "Haste - Lebreau (1-030R) | Until end of turn" in active_part
    assert sum("Printed backup clause" in text for text in texts.last) == 1

    # A hand card has no applied effects, only its printed text.
    texts.clear()
    texts.last.clear()
    run_picker(ui, pg, [pg.K_DOWN, pg.K_DOWN])
    assert texts.last and not any("Effects applied:" in t for t in texts.last)
    assert any("(no effect text)" in text for text in texts.last)

    # The effect source leaving the field keeps the temporary effect but no
    # longer names the source (same rule as the hover preview).
    player.backups.remove(player.backups[1])
    texts.last.clear()
    run_picker(ui, pg, [])
    body = next(text for text in texts.last if "Printed backup clause" in text)
    assert body.count("Printed backup clause") == 1
    assert "Lebreau" not in body
    assert "+2000 Power - Hidden source | Until end of turn" in body

    # The temporary effects expire with the turn.
    game._end_turn()
    game.state.turn_player = 0
    texts.last.clear()
    run_picker(ui, pg, [])
    assert texts.last and not any("Effects applied:" in t for t in texts.last)
    assert any("Printed backup clause" in t for t in texts.last)
    assert ui.last_payment_image_rect is not None


# ----------------------------------------------------------------------
# Reveal gating
# ----------------------------------------------------------------------
def opponent_seat_picker(mode, extra=None):
    """UI for viewer 0 while seat 1 (opponent) pays."""
    game = board_game()
    game.state.turn_player = 1
    if extra:
        extra(game)
    return game, make_ui(game, reveal_mode=mode)


@pytest.mark.parametrize("mode", ["forget", "persist"])
def test_payment_image_hides_the_opponents_hand_but_not_public_backups(pg, mode):
    game, ui = opponent_seat_picker(mode)
    try:
        codes, texts = spy_on(ui)
        run_picker(ui, pg, [])  # opponent Backup 1 (public, face up)
        assert ui.last_payment_image_rect is not None
        assert "BBK-0" in codes
        for hidden_row in ([pg.K_DOWN] * 2, [pg.K_DOWN] * 3):
            codes.clear()
            texts.clear()
            run_picker(ui, pg, hidden_row)
            assert ui.last_payment_image_rect is None
            assert not any(code.startswith("BH-") for code in codes)
            joined = " ".join(texts)
            assert "BH-" not in joined and "Card BH-" not in joined
        assert not any(c.code in codes for c in game.state.players[1].deck)
    finally:
        ui.renderer.pygame.quit()


def test_payment_image_shows_only_hand_cards_the_viewer_saw_under_persist(pg):
    def reveal(game):
        seen = game.state.players[1].hand[1]
        game.reveal_cards(1, "hand", (0,), [seen])

    game, ui = opponent_seat_picker("persist", reveal)
    try:
        codes, _texts = spy_on(ui)
        run_picker(ui, pg, [pg.K_DOWN] * 2)  # BH-1, revealed to the viewer
        assert ui.last_payment_image_rect is not None and "BH-1" in codes
        codes.clear()
        run_picker(ui, pg, [pg.K_DOWN] * 3)  # BH-2, never revealed
        assert ui.last_payment_image_rect is None and "BH-2" not in codes
    finally:
        ui.renderer.pygame.quit()


def test_payment_image_reveal_all_is_the_explicit_opt_in(pg):
    game, ui = opponent_seat_picker("all")
    try:
        codes, _texts = spy_on(ui)
        run_picker(ui, pg, [pg.K_DOWN] * 2)
        assert ui.last_payment_image_rect is not None and "BH-1" in codes
        assert not any(c.code in codes for c in game.state.players[1].deck)
    finally:
        ui.renderer.pygame.quit()


@pytest.mark.parametrize("mode", ["forget", "persist", "all"])
def test_payment_image_never_drawn_for_a_face_down_card(pg, mode):
    def face_down(game):
        game.state.players[0].backups = [
            Permanent(FaceDownCard("FD-1", "Face Down", ("Fire",), 1, 0, "Backup")),
            Permanent(make_card("UP-1", card_type="Backup")),
        ]

    game = board_game()
    game.state.turn_player = 0
    face_down(game)
    ui = make_ui(game, reveal_mode=mode)
    try:
        codes, texts = spy_on(ui)
        run_picker(ui, pg, [])
        assert ui.last_payment_image_rect is None
        assert "FD-1" not in codes and "Face Down" not in " ".join(texts)
        run_picker(ui, pg, [pg.K_DOWN])  # a face-up card still gets its image
        assert ui.last_payment_image_rect is not None and "UP-1" in codes
    finally:
        ui.renderer.pygame.quit()


# ----------------------------------------------------------------------
# Small screens
# ----------------------------------------------------------------------
@pytest.mark.parametrize("height", [480, 500])
def test_payment_image_fits_small_screens_without_overflow(pg, height):
    ui = make_ui(screen_height=height)
    try:
        ui.game.state.turn_player = 0
        _codes, texts = spy_on(ui)
        run_picker(ui, pg, [])
        rect = ui.last_payment_image_rect
        assert rect is not None and rect.height >= 60
        screen = ui.renderer.inner.screen
        assert screen.get_rect().contains(rect)
        # Inside the panel and clear of its error/hint lines and the rows.
        visible_rows = max(1, min(24, (height - 250) // 26))
        panel_bottom = 48 + min(height - 96, 130 + visible_rows * 26)
        assert rect.bottom <= panel_bottom - 76 and rect.top >= 48
        assert all(
            not row.colliderect(rect) and screen.get_rect().contains(row)
            for _index, row in ui.payment_row_rects
        )
        assert texts
    finally:
        ui.renderer.pygame.quit()


def test_payment_picker_drops_the_image_when_the_panel_is_too_small(pg):
    ui = make_ui(screen_height=300)
    try:
        ui.game.state.turn_player = 0
        codes, _texts = spy_on(ui)
        run_picker(ui, pg, [])
        assert ui.last_payment_image_rect is None
        assert codes == []
        assert ui.payment_row_rects  # the picker itself still works
    finally:
        ui.renderer.pygame.quit()
