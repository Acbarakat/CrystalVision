"""Interactive-window detail image for the selected card.

The hover preview already showed an enlarged card image; the ``PygameUI``
selected-action detail panel showed printed text plus the applied-effects
lines but no image. These tests cover that panel: full-resolution source
scaling and fallbacks, printed-vs-active effects, updates on selection /
effect removal / expiry, and reveal gating.
"""

from dataclasses import dataclass, replace

import numpy as np
import pytest

from crystalvision.simulation.engine.actions import Attack, Pass, PlayCard
from crystalvision.simulation.engine.cards import Card
from crystalvision.simulation.engine.state import Permanent

from .test_simulation_hover_preview import (
    _checker,
    apply_from,
    board_game,
    lebreau_card,
)
from .test_simulation_ui import make_card

SCREEN_HEIGHT = 1200
LEBREAU_ROW = "+1000 Power - Lebreau (1-030R) | Always (while Lebreau is in play)"


@dataclass(frozen=True)
class FaceDownCard(Card):
    face_down: bool = True


@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    yield pytest.importorskip("pygame")


@pytest.fixture
def ui(pg):
    from crystalvision.simulation.engine.ui import PygameUI

    instance = PygameUI(
        board_game(),
        choice_agent=None,
        ai_delay_ms=0,
        end_delay_ms=0,
        screen_height=SCREEN_HEIGHT,
    )
    yield instance
    instance.renderer.pygame.quit()


def _point_art(inner, tmp_path):
    """Point the renderer at empty local art dirs under ``tmp_path``."""
    (tmp_path / "thumb").mkdir(exist_ok=True)
    (tmp_path / "img").mkdir(exist_ok=True)
    inner.__dict__["card_image_dir"] = str(tmp_path / "thumb")
    inner.__dict__["full_card_image_dir"] = str(tmp_path / "img")
    return tmp_path / "thumb", tmp_path / "img"


def _solid(pg, width, height, color):
    surface = pg.Surface((width, height))
    surface.fill(color)
    return surface


def _detail_body(ui, actions):
    """Selected-detail body; a draw first installs the effects provider."""
    ui._draw(actions)
    _header, body = ui._selected_detail(actions)
    return body


# ----------------------------------------------------------------------
# Image source, scaling and active effects in the detail panel
# ----------------------------------------------------------------------
def test_detail_image_scales_from_full_artwork_and_lists_active_effects(
    ui, pg, tmp_path, monkeypatch
):
    inner = ui.renderer.inner
    thumb_dir, img_dir = _point_art(inner, tmp_path)
    pg.image.save(_checker(pg, 179, 250), str(thumb_dir / "AFW-0_eg.jpg"))
    pg.image.save(_checker(pg, 429, 600), str(img_dir / "AFW-0_eg.jpg"))

    game = ui.game
    game.state.turn_player = 0
    game.state.players[0].backups.append(Permanent(lebreau_card()))

    seen = []
    original = pg.transform.smoothscale

    def spy(surface, size, *args, **kwargs):
        seen.append(surface.get_size())
        return original(surface, size, *args, **kwargs)

    monkeypatch.setattr(pg.transform, "smoothscale", spy)
    ui.selected = 0
    ui._draw([Attack(0)])

    rect = ui.last_detail_image_rect
    assert rect is not None and rect.height > 90  # enlarged past board size
    assert inner.screen.get_rect().contains(rect)
    assert ui.overlay_rects[0].contains(rect)
    # Scaled from the full-resolution artwork, never upscaled from the thumb.
    assert (429, 600) in seen and (179, 250) not in seen
    got = pg.surfarray.array3d(inner.screen.subsurface(rect)).astype(int)
    full = pg.image.load(str(img_dir / "AFW-0_eg.jpg"))
    direct = pg.surfarray.array3d(original(full, rect.size)).astype(int)
    thumb = pg.image.load(str(thumb_dir / "AFW-0_eg.jpg"))
    upscaled = pg.surfarray.array3d(original(thumb, rect.size)).astype(int)
    inset = (slice(2, -2), slice(2, -2))
    assert np.abs(got[inset] - direct[inset]).mean() < 1
    assert (
        np.abs(got[inset] - direct[inset]).mean()
        < np.abs(got[inset] - upscaled[inset]).mean()
    )

    _header, body = ui._selected_detail([Attack(0)])
    assert "Effects applied:" in body
    assert body.count(LEBREAU_ROW) == 1
    assert "(no effect text)" in body.split("Effects applied:")[0]


def test_detail_image_and_effects_update_on_selection_removal_and_expiry(
    ui, pg, tmp_path
):
    inner = ui.renderer.inner
    thumb_dir, img_dir = _point_art(inner, tmp_path)
    pg.image.save(_solid(pg, 429, 600, (220, 10, 10)), str(img_dir / "AFW-0_eg.jpg"))
    pg.image.save(_solid(pg, 429, 600, (10, 200, 10)), str(img_dir / "AFW-1_eg.jpg"))

    game = ui.game
    game.state.turn_player = 0
    lebreau = Permanent(lebreau_card())
    game.state.players[0].backups.append(lebreau)
    actions = [Attack(0), Attack(1), Pass()]

    ui.selected = 0
    body = _detail_body(ui, actions)
    assert LEBREAU_ROW in body
    red, _green, _blue, *_ = inner.screen.get_at(ui.last_detail_image_rect.center)
    assert red > 150

    # Keyboard selection moves the detail (and its image) to the next card.
    ui._process_event(pg.event.Event(pg.KEYDOWN, key=pg.K_DOWN), actions)
    assert ui.selected == 1
    body = _detail_body(ui, actions)
    assert LEBREAU_ROW in body
    _red, green, _blue, *_ = inner.screen.get_at(ui.last_detail_image_rect.center)
    assert green > 150

    # Removing the source removes its applied-effect row, not the image.
    game.state.players[0].backups.remove(lebreau)
    body = _detail_body(ui, actions)
    assert "Effects applied:" not in body
    assert ui.last_detail_image_rect is not None

    # A temporary effect shows, then expires at end of turn.
    forward = game.state.players[0].forwards[1]
    source = game.state.players[0].backups[0]
    target = apply_from(game, source)._wrap_target(forward)
    target.gain_power(2000)
    target.grant_keyword("Haste")
    body = _detail_body(ui, actions)
    assert "+2000 Power - Card ABK-0 (ABK-0) | Until end of turn" in body
    assert "Haste - Card ABK-0 (ABK-0) | Until end of turn" in body

    game._end_turn()
    game.state.turn_player = 0  # keep rendering the human seat's detail
    body = _detail_body(ui, actions)
    assert "Effects applied:" not in body
    assert ui.last_detail_image_rect is not None

    # An action with no card shows no detail image at all.
    ui.selected = 2
    ui._draw(actions)
    assert ui.last_detail_image_rect is None


def test_detail_image_placeholder_and_thumbnail_fallback(ui, pg, tmp_path):
    inner = ui.renderer.inner
    thumb_dir, _img_dir = _point_art(inner, tmp_path)
    pg.image.save(
        _solid(pg, 179, 250, (10, 10, 220)), str(thumb_dir / "THUMB-1_eg.jpg")
    )

    game = ui.game
    game.state.turn_player = 0
    game.state.players[0].hand = [make_card("THUMB-1"), make_card("NOART-1")]

    ui.selected = 0
    ui._draw([PlayCard(0), PlayCard(1)])
    rect = ui.last_detail_image_rect
    assert rect is not None and rect.height > 90
    _red, _green, blue, *_ = inner.screen.get_at(rect.center)
    assert blue > 150  # only the thumbnail exists: it is the fallback

    ui.selected = 1
    ui._draw([PlayCard(0), PlayCard(1)])
    rect = ui.last_detail_image_rect
    assert rect is not None
    # No artwork anywhere: the placeholder is drawn natively at that size.
    assert rect.width == int(179 * rect.height / 250)
    assert inner.screen.get_at(rect.center)[:3] == (55, 55, 70)


def test_detail_image_printed_text_is_not_duplicated_as_active(ui):
    game = ui.game
    game.state.turn_player = 0
    printed = replace(make_card("PRN-1"), text="Haste printed clause")
    game.state.players[0].forwards = [Permanent(printed)]
    game.state.players[0].backups.append(Permanent(lebreau_card()))

    body = _detail_body(ui, [Attack(0)])
    printed_part, _sep, active_part = body.partition("Effects applied:")
    assert printed_part.count("Haste printed clause") == 1
    assert "Lebreau" not in printed_part
    assert active_part.count(LEBREAU_ROW) == 1
    assert "Haste" not in active_part  # printed keyword is not an applied row
    assert ui.last_detail_image_rect is not None


# ----------------------------------------------------------------------
# Reveal gating
# ----------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["forget", "persist"])
def test_detail_image_follows_decider_gate_in_forget_and_persist(pg, mode):
    from crystalvision.simulation.engine.ui import PygameUI

    game = board_game()
    game.state.turn_player = 1  # opponent seat decides
    instance = PygameUI(
        game,
        choice_agent=None,
        ai_delay_ms=0,
        end_delay_ms=0,
        screen_height=SCREEN_HEIGHT,
        reveal_mode=mode,
    )
    try:
        codes = []
        original = instance.renderer.inner.get_inspection_card_image

        def spy(code, *args, **kwargs):
            codes.append(code)
            return original(code, *args, **kwargs)

        instance.renderer.inner.get_inspection_card_image = spy
        instance._draw([PlayCard(0)])
        assert instance.last_detail_image_rect is None
        assert instance._selected_detail([PlayCard(0)]) is None
        assert "BH-0" not in codes

        # The deciding (human) seat's own card does get its image.
        game.state.turn_player = 0
        instance._draw([PlayCard(0)])
        assert instance.last_detail_image_rect is not None
        assert "AH-0" in codes
    finally:
        instance.renderer.pygame.quit()


def test_detail_image_never_looked_up_for_face_down_card(ui):
    game = ui.game
    game.state.turn_player = 0
    game.state.players[0].forwards = [
        Permanent(FaceDownCard("FD-1", "Face Down", ("Fire",), 1, 1000, "Forward"))
    ]
    codes = []
    original = ui.renderer.inner.get_inspection_card_image

    def spy(code, *args, **kwargs):
        codes.append(code)
        return original(code, *args, **kwargs)

    ui.renderer.inner.get_inspection_card_image = spy
    ui.selected = 0
    ui._draw([Attack(0)])
    assert ui.last_detail_image_rect is None
    assert "FD-1" not in codes


def test_detail_image_fits_small_screens(pg):
    from crystalvision.simulation.engine.ui import PygameUI

    instance = PygameUI(
        board_game(),
        choice_agent=None,
        ai_delay_ms=0,
        end_delay_ms=0,
        screen_height=480,
    )
    try:
        instance.game.state.turn_player = 0
        instance.selected = 0
        instance._draw([Attack(0)])
        rect = instance.last_detail_image_rect
        assert rect is not None and rect.height > 90
        assert instance.renderer.inner.screen.get_rect().contains(rect)
        assert instance.overlay_rects[0].contains(rect)
    finally:
        instance.renderer.pygame.quit()
