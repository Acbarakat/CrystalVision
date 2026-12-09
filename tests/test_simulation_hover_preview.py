"""Tests for the Pygame hover card preview (issue #20)."""

from dataclasses import replace

import pytest

from crystalvision.simulation.engine.actions import Pass, PlayCard
from crystalvision.simulation.engine.state import Permanent

from .test_simulation_ui import make_card, make_game

SCREEN_HEIGHT = 1200


@pytest.fixture
def pg(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    yield pygame


def board_game():
    """Deterministic board with every inspectable zone populated."""
    game = make_game()
    for index, player in enumerate(game.state.players):
        tag = "AB"[index]
        player.hand = [make_card(f"{tag}H-{n}") for n in range(3)]
        player.backups = [
            Permanent(make_card(f"{tag}BK-{n}", card_type="Backup")) for n in range(2)
        ]
        player.forwards = [Permanent(make_card(f"{tag}FW-{n}")) for n in range(2)]
        player.monsters = [Permanent(make_card(f"{tag}MO-0", card_type="Monster"))]
        player.damage_zone = [make_card(f"{tag}DM-0")]
        player.break_zone = [make_card(f"{tag}BR-0"), make_card(f"{tag}BR-1")]
    return game


@pytest.fixture
def renderer(pg):
    from crystalvision.simulation.engine.render import PygameRenderer

    game = board_game()
    # Explicit reveal_all=True: these tests cover hover mechanics on both
    # players' hands; visibility itself is covered by the issue #19 tests.
    instance = PygameRenderer(
        game, render_mode="rgb_array", screen_height=SCREEN_HEIGHT, reveal_all=True
    )
    yield instance
    instance.close()


def rects_by_code(inner):
    return {card.code: rect for rect, card in inner.card_hit_rects}


def frame(renderer, hover_pos=None):
    return renderer.render(hover_pos=hover_pos).copy()


# ----------------------------------------------------------------------
# blit_card rect recording
# ----------------------------------------------------------------------
def test_blit_card_returns_width_and_records_rect_only_with_card(renderer, pg):
    inner = renderer.inner
    inner.clear_hover()
    card = make_card("REC")

    width = inner.blit_card("REC", 10, 20, 84)
    assert width == inner.get_scaled_card_image("REC", 84).get_width()
    assert inner.card_hit_rects == []

    rect = inner.blit_card_rect("REC", 10, 20, 84, card)
    assert isinstance(rect, pg.Rect)
    assert rect == pg.Rect(10, 20, width, 84)
    assert inner.card_hit_rects == [(rect, card)]

    assert inner.blit_card("REC", 100, 20, 54, card) == rect_width_for(inner, 54)
    assert inner.card_hit_rects[-1][0].topleft == (100, 20)


def rect_width_for(inner, height):
    return inner.get_scaled_card_image("REC", height).get_width()


def test_render_records_every_revealed_zone_for_both_players(renderer):
    renderer.render()
    codes = rects_by_code(renderer.inner)
    for tag in "AB":
        for code in (
            f"{tag}H-0",
            f"{tag}H-2",
            f"{tag}BK-0",
            f"{tag}BK-1",
            f"{tag}FW-0",
            f"{tag}FW-1",
            f"{tag}MO-0",
            f"{tag}DM-0",
            f"{tag}BR-1",  # top of the Break Zone is the one drawn
        ):
            assert code in codes, code
        # Only the drawn Break Zone card is inspectable.
        assert f"{tag}BR-0" not in codes
    # The deck is hidden: never recorded even though its top is drawn.
    deck_codes = {
        card.code for player in renderer.game.state.players for card in player.deck
    }
    assert not deck_codes & codes.keys()


# ----------------------------------------------------------------------
# Hit testing
# ----------------------------------------------------------------------
def test_card_at_edges_overlap_adjacent_and_empty_space(renderer):
    renderer.render()
    inner = renderer.inner
    codes = rects_by_code(inner)

    # Empty table space.
    assert inner.card_at((inner.screen_width - 5, SCREEN_HEIGHT // 2 + 200)) is None
    assert inner.card_at(None) is None

    # Edges: top-left corner is inside, right/bottom edges are exclusive.
    forward = codes["AFW-0"]
    assert inner.card_at(forward.topleft).code == "AFW-0"
    assert inner.card_at((forward.right - 1, forward.bottom - 1)).code == "AFW-0"
    assert inner.card_at((forward.right, forward.centery)) is None  # 6px gap
    # Adjacent Forward is a different card.
    neighbour = codes["AFW-1"]
    assert neighbour.left > forward.right
    assert inner.card_at(neighbour.center).code == "AFW-1"

    # Overlapping hand cards: the later (topmost) card wins.
    first, second = codes["AH-0"], codes["AH-1"]
    overlap = (second.left + 1, second.centery)
    assert first.collidepoint(overlap) and second.collidepoint(overlap)
    assert inner.card_at(overlap).code == "AH-1"
    assert inner.card_at((first.left + 1, first.centery)).code == "AH-0"

    # Both player rows map to their own player's cards.
    assert inner.card_at(codes["BFW-0"].center).code == "BFW-0"
    assert inner.card_at(codes["BH-0"].center).code == "BH-0"


# ----------------------------------------------------------------------
# Rendering trace + sizing
# ----------------------------------------------------------------------
def test_hover_requests_larger_image_only_for_hovered_card(renderer, monkeypatch):
    inner = renderer.inner
    renderer.render()
    target = rects_by_code(inner)["BMO-0"]
    calls = []
    original = inner.get_scaled_card_image

    def spy(code, height):
        calls.append((code, height))
        return original(code, height)

    monkeypatch.setattr(inner, "get_scaled_card_image", spy)
    renderer.render()
    assert calls and max(height for _code, height in calls) <= 90

    calls.clear()
    renderer.render(hover_pos=target.center)
    preview_height = inner.default_preview_height()
    large = [call for call in calls if call[1] > 90]
    assert large == [("BMO-0", preview_height)]
    assert renderer.hover_card_code == "BMO-0"

    overlay = inner.last_preview_rect
    assert inner.screen.get_rect().contains(overlay)
    assert not overlay.collidepoint(target.center)  # cursor stays visible
    assert overlay.height > 90 * 2


def test_preview_aspect_ratio_width_and_no_shared_surface_mutation(renderer, pg):
    inner = renderer.inner
    renderer.render()
    card = make_card("AFW-0")
    height = inner.default_preview_height()
    cached = inner.get_scaled_card_image(card.code, height)
    before = pg.image.tobytes(cached, "RGB")
    source = inner.get_card_source(card.code)

    overlay = inner.render_hover_preview(card, (5, 5))

    assert pg.image.tobytes(cached, "RGB") == before
    assert cached.get_height() == height
    expected_width = int(source.get_width() * height / source.get_height())
    assert cached.get_width() == expected_width
    assert overlay.width >= expected_width
    assert height > 90


def test_preview_fits_small_screens(pg):
    from crystalvision.simulation.engine.render import PygameRenderer

    renderer = PygameRenderer(board_game(), render_mode="rgb_array", screen_height=400)
    try:
        renderer.inner.preview_height = 5000  # oversized request is clamped
        renderer.render()
        target = rects_by_code(renderer.inner)["AH-1"]
        renderer.render(hover_pos=target.center)
        overlay = renderer.inner.last_preview_rect
        assert renderer.inner.screen.get_rect().contains(overlay)
        assert overlay.height > 84
    finally:
        renderer.close()


# ----------------------------------------------------------------------
# Pixels
# ----------------------------------------------------------------------
def test_no_hover_output_unchanged_and_hover_draws_overlay(renderer):
    import numpy as np

    plain = frame(renderer)
    renderer.render()
    empty = (renderer.inner.screen_width - 5, SCREEN_HEIGHT // 2 + 200)
    assert np.array_equal(plain, frame(renderer, hover_pos=empty))
    assert renderer.inner.last_preview_rect is None

    target = rects_by_code(renderer.inner)["AFW-0"]
    hovered = frame(renderer, hover_pos=target.center)
    assert not np.array_equal(plain, hovered)
    # Moving off clears the preview again.
    assert np.array_equal(plain, frame(renderer, hover_pos=empty))


def test_different_cards_produce_different_previews(renderer):
    import numpy as np

    inner = renderer.inner
    renderer.render()
    first = make_card("PREV-ONE")
    second = make_card("PREV-TWO")
    inner.render_game(renderer.game.state)
    rect_one = inner.render_hover_preview(first, None)
    shot_one = renderer.pygame.surfarray.array3d(inner.screen.subsurface(rect_one))
    inner.render_game(renderer.game.state)
    rect_two = inner.render_hover_preview(second, None)
    shot_two = renderer.pygame.surfarray.array3d(inner.screen.subsurface(rect_two))
    assert rect_one == rect_two
    assert not np.array_equal(shot_one, shot_two)


def test_placeholder_is_enlarged_and_artwork_is_used(renderer, pg, tmp_path):
    inner = renderer.inner
    height = inner.default_preview_height()
    placeholder = inner.get_scaled_card_image("NO-ART", height)
    assert placeholder.get_height() == height > 84
    assert (
        placeholder.get_width() > inner.get_scaled_card_image("NO-ART", 84).get_width()
    )

    art = pg.Surface((142, 197))
    art.fill((200, 10, 10))
    pg.image.save(art, str(tmp_path / "ART-1_eg.jpg"))
    inner.__dict__["card_image_dir"] = str(tmp_path)
    enlarged = inner.get_scaled_card_image("ART-1", height)
    assert enlarged.get_height() == height
    assert enlarged.get_width() == int(142 * height / 197)
    red, green, _blue, *_ = enlarged.get_at((enlarged.get_width() // 2, height // 2))
    assert red > 150 and green < 60


def _checker(pg, width, height, step=2):
    surface = pg.Surface((width, height))
    for y in range(0, height, step):
        for x in range(0, width, step):
            on = (x // step + y // step) % 2
            surface.fill((255, 255, 255) if on else (0, 0, 0), (x, y, step, step))
    return surface


def test_preview_scales_from_full_resolution_not_thumbnail(renderer, pg, tmp_path):
    import numpy as np

    inner = renderer.inner
    (tmp_path / "thumb").mkdir()
    (tmp_path / "img").mkdir()
    pg.image.save(_checker(pg, 179, 250), str(tmp_path / "thumb" / "ART_eg.jpg"))
    pg.image.save(_checker(pg, 429, 600), str(tmp_path / "img" / "ART_eg.jpg"))
    inner.__dict__["card_image_dir"] = str(tmp_path / "thumb")
    inner.__dict__["full_card_image_dir"] = str(tmp_path / "img")
    height = inner.default_preview_height()

    seen = []
    original = pg.transform.smoothscale

    def spy(surface, size, *args, **kwargs):
        seen.append(surface.get_size())
        return original(surface, size, *args, **kwargs)

    pg.transform.smoothscale = spy
    try:
        preview = inner.get_scaled_card_image("ART", height)
    finally:
        pg.transform.smoothscale = original
    assert (429, 600) in seen and (179, 250) not in seen
    assert preview.get_height() == height

    full = pg.image.load(str(tmp_path / "img" / "ART_eg.jpg"))
    thumb = pg.image.load(str(tmp_path / "thumb" / "ART_eg.jpg"))
    got = pg.surfarray.array3d(preview).astype(int)
    direct = pg.surfarray.array3d(original(full, preview.get_size())).astype(int)
    upscaled = pg.surfarray.array3d(original(thumb, preview.get_size())).astype(int)
    assert np.abs(got - direct).mean() < np.abs(got - upscaled).mean()
    assert np.abs(got - direct).mean() < 1


def test_placeholder_preview_is_drawn_at_preview_size(renderer, pg):
    inner = renderer.inner
    height = inner.default_preview_height()
    calls = []
    original = pg.transform.smoothscale
    pg.transform.smoothscale = lambda *a, **k: calls.append(a) or original(*a, **k)
    try:
        preview = inner.get_scaled_card_image("NO-ART-2", height)
    finally:
        pg.transform.smoothscale = original
    assert preview.get_height() == height
    assert preview.get_width() == int(179 * height / 250)
    assert not calls  # drawn natively, not an upscaled 179x250 placeholder
    assert inner.get_card_source("NO-ART-2").get_size() == (179, 250)


def test_unicode_names_empty_hands_and_field(renderer):
    game = renderer.game
    for player in game.state.players:
        player.hand = []
        player.backups = []
        player.forwards = []
        player.monsters = []
    renderer.render(hover_pos=(200, 200))
    assert renderer.hover_card is None
    assert renderer.inner.last_preview_rect is None

    card = replace(
        make_card("UNI-1"), name="クラウド Cloud", text="《火》《1》 テキスト"
    )
    game.state.players[0].forwards = [Permanent(card)]
    renderer.render()
    target = rects_by_code(renderer.inner)["UNI-1"]
    renderer.render(hover_pos=target.center)
    assert renderer.hover_card is card
    assert renderer.inner.last_preview_rect is not None


# ----------------------------------------------------------------------
# Stale rects, resize, hidden information
# ----------------------------------------------------------------------
def test_removed_card_cannot_stay_hovered(renderer):
    renderer.render()
    target = rects_by_code(renderer.inner)["AFW-1"]
    renderer.render(hover_pos=target.center)
    assert renderer.hover_card_code == "AFW-1"

    renderer.game.state.players[0].forwards.pop()
    renderer.render(hover_pos=target.center)
    assert renderer.hover_card is None
    assert "AFW-1" not in rects_by_code(renderer.inner)
    assert renderer.inner.last_preview_rect is None


def test_resize_clears_rects_and_hover(renderer):
    renderer.render()
    target = rects_by_code(renderer.inner)["AH-0"]
    renderer.hover_pos = target.center
    renderer.render(hover_pos=target.center)
    assert renderer.hover_card is not None

    renderer.resize(600)
    assert renderer.inner.card_hit_rects == []
    assert renderer.hover_pos is None and renderer.hover_card is None
    frame_after = renderer.render()
    assert frame_after.shape[0] == 600
    assert renderer.inner.screen.get_height() == 600
    for rect, _card in renderer.inner.card_hit_rects:
        assert renderer.inner.screen.get_rect().contains(rect)


def test_hidden_cards_have_no_hover_identity(renderer, monkeypatch):
    import numpy as np

    inner = renderer.inner
    inner.reveal_all = False
    inner.viewer = 0
    renderer.render()
    codes = rects_by_code(inner)
    assert "AH-0" in codes  # viewer's own hand
    assert not any(code.startswith("BH-") for code in codes)  # opponent hand
    assert "BFW-0" in codes  # public field stays inspectable

    queried = []
    original = inner.get_scaled_card_image

    def spy(code, height):
        queried.append((code, height))
        return original(code, height)

    monkeypatch.setattr(inner, "get_scaled_card_image", spy)
    game = renderer.game
    plain = frame(renderer)
    # Hover the opponent hand and the decks: nothing is enlarged.
    deck_x = inner.screen_width - 300 + 10
    hidden_positions = [
        (60, 80),  # opponent hand
        (deck_x, 392 + 20),  # opponent deck top
        (deck_x, SCREEN_HEIGHT - 392 - 60 + 20),  # viewer deck top
    ]
    for pos in hidden_positions:
        queried.clear()
        assert np.array_equal(plain, frame(renderer, hover_pos=pos))
        assert renderer.hover_card is None
        assert all(height <= 90 for _code, height in queried)

    # Changing hidden (not drawn) card fields does not change hover output.
    before = frame(renderer, hover_pos=hidden_positions[1])
    for player in game.state.players:
        player.deck[1] = replace(player.deck[1], code="SECRET", name="Secret")
    after = frame(renderer, hover_pos=hidden_positions[1])
    assert np.array_equal(before, after)
    assert not any(code == "SECRET" for code, _height in queried)


def test_rgb_array_ignores_physical_pointer(renderer):
    renderer.render()
    target = rects_by_code(renderer.inner)["AFW-0"]
    renderer.hover_pos = target.center
    renderer.render()
    assert renderer.inner.last_preview_rect is None
    assert renderer.hover_card is None


def test_existing_render_game_callers_still_work(renderer):
    renderer.inner.render_game(renderer.game.state)
    renderer.inner.render_game(renderer.game.state, renderer.game.power_of)
    assert renderer.inner.last_preview_rect is None


def test_human_renderer_tracks_mouse_motion(pg):
    from crystalvision.simulation.engine.render import PygameRenderer

    renderer = PygameRenderer(board_game(), render_mode="human", screen_height=800)
    try:
        renderer.render()
        target = rects_by_code(renderer.inner)["AFW-0"]
        pg.event.clear()
        pg.event.post(
            pg.event.Event(
                pg.MOUSEMOTION, pos=target.center, rel=(0, 0), buttons=(0, 0, 0)
            )
        )
        assert renderer.handle_events() is True
        assert renderer.hover_pos == target.center
        renderer.render()
        assert renderer.hover_card_code == "AFW-0"
        assert renderer.inner.last_preview_rect is not None

        pg.event.post(pg.event.Event(pg.WINDOWLEAVE))
        assert renderer.handle_events() is True
        assert renderer.hover_pos is None
        renderer.render()
        assert renderer.hover_card is None
    finally:
        renderer.close()


# ----------------------------------------------------------------------
# PygameUI wiring
# ----------------------------------------------------------------------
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


def motion(pg, pos):
    return pg.event.Event(pg.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(0, 0, 0))


def test_ui_hover_never_selects_or_acts(ui, pg, monkeypatch):
    actions = [Pass(), PlayCard(0)]
    ui._draw()
    target = rects_by_code(ui.renderer.inner)["AH-2"]

    def forbidden(*_args, **_kwargs):
        raise AssertionError("hover must not trigger game actions")

    monkeypatch.setattr(ui.game, "apply", forbidden)
    monkeypatch.setattr(ui, "_payment_picker", forbidden)
    ui.selected = 1
    assert ui._process_event(motion(pg, target.center), actions) == (False, None)
    assert ui.selected == 1
    assert ui.hover_card_code == "AH-2"
    assert ui.hover_pos == target.center

    ui._draw()
    assert ui.renderer.inner.last_preview_rect is not None
    assert ui.hover_card_code == "AH-2"

    # Moving to empty space clears the hover.
    empty = (ui.renderer.inner.screen_width - 5, SCREEN_HEIGHT // 2 + 200)
    assert ui._process_event(motion(pg, empty), actions) == (False, None)
    assert ui.hover_card is None
    ui._draw()
    assert ui.renderer.inner.last_preview_rect is None
    assert ui.selected == 1


def test_ui_row_hover_and_card_hover_both_processed(ui, pg):
    actions = [Pass(), PlayCard(0)]
    ui._draw()
    target = rects_by_code(ui.renderer.inner)["AFW-0"]
    # A row rect overlapping the card position: both are handled.
    ui.row_rects = [None, pg.Rect(target.topleft, (10, 10))]
    ui.selected = 0
    ui._process_event(motion(pg, target.topleft), actions)
    assert ui.selected == 1
    assert ui.hover_card_code == "AFW-0"

    # Without row_rects the hover still works and selection stays put.
    ui.row_rects = []
    ui._process_event(motion(pg, target.center), actions)
    assert ui.selected == 1
    assert ui.hover_card_code == "AFW-0"


def test_ui_action_panel_occludes_cards_and_preview_drawn_last(ui, pg, monkeypatch):
    actions = [Pass()] * 40
    ui._draw(actions)
    panel = ui.overlay_rects[0]
    covered = [
        (code, rect)
        for code, rect in rects_by_code(ui.renderer.inner).items()
        if panel.collidepoint(rect.center)
    ]
    uncovered = [
        (code, rect)
        for code, rect in rects_by_code(ui.renderer.inner).items()
        if not panel.colliderect(rect)
    ]
    assert uncovered
    if covered:
        ui._process_event(motion(pg, covered[0][1].center), actions)
        assert ui.hover_card is None

    code, rect = uncovered[0]
    selected = ui.selected
    ui._process_event(motion(pg, rect.center), actions)
    assert ui.hover_card_code == code
    assert ui.selected == selected or ui.row_rects[ui.selected].collidepoint(
        rect.center
    )

    order = []
    original_panel = ui._draw_action_panel
    original_preview = ui.renderer.inner.render_hover_preview
    monkeypatch.setattr(
        ui,
        "_draw_action_panel",
        lambda acts: order.append("panel") or original_panel(acts),
    )
    monkeypatch.setattr(
        ui.renderer.inner,
        "render_hover_preview",
        lambda card, pos: order.append(("preview", card.code))
        or original_preview(card, pos),
    )
    ui._draw(actions)
    assert order == ["panel", ("preview", code)]


def test_ui_click_selection_unchanged(ui, pg):
    actions = [Pass(), PlayCard(0)]
    ui._draw(actions)
    rect = ui.row_rects[1]
    event = pg.event.Event(pg.MOUSEBUTTONDOWN, pos=rect.center, button=1)
    assert ui._process_event(event, actions) == (False, actions[1])
    assert ui.selected == 1


def test_ui_mulligan_dialogue_supports_hover(pg, monkeypatch):
    from crystalvision.simulation.engine.rules import Game
    from crystalvision.simulation.engine.ui import PygameUI

    from .test_simulation_ui import make_deck

    game = Game([make_deck("A"), make_deck("B")], seed=1, auto_start=False)
    ui = PygameUI(game, choice_agent=None, ai_delay_ms=0, end_delay_ms=0)
    try:
        player = game.state.players[0]
        ui._draw_mulligan_dialogue(player, "Opening hand")
        panel = ui.overlay_rects[0]
        hand_card = player.hand[0]
        rect = rects_by_code(ui.renderer.inner)[hand_card.code]
        assert not panel.colliderect(rect)

        events = iter(
            [
                motion(pg, panel.center),
                motion(pg, rect.center),
                pg.event.Event(pg.KEYDOWN, key=pg.K_RETURN),
            ]
        )
        seen = []
        original = ui._draw_mulligan_dialogue

        def redraw(*args):
            original(*args)
            seen.append(ui.hover_card_code)

        monkeypatch.setattr(ui, "_draw_mulligan_dialogue", redraw)
        monkeypatch.setattr(pg.event, "wait", lambda: next(events))
        assert ui._choose_mulligan(0) is False  # keep; hover took no action
        assert seen == [hand_card.code]
        assert ui.renderer.inner.last_preview_rect is not None
    finally:
        ui.renderer.pygame.quit()


def test_ui_wait_redraws_on_pointer_motion(ui, pg, monkeypatch):
    ui._draw()
    target = rects_by_code(ui.renderer.inner)["BBK-0"]
    draws = []
    monkeypatch.setattr(ui, "_draw", lambda *a: draws.append(ui.hover_card_code))

    def handle_events():
        ui.renderer.hover_pos = target.center
        return True

    monkeypatch.setattr(ui.renderer, "handle_events", handle_events)

    class Clock:
        def tick(self, _fps):
            return 1000

    monkeypatch.setattr(ui.renderer, "clock", Clock())
    assert ui._wait(10) is True
    assert draws == ["BBK-0"]


# ----------------------------------------------------------------------
# Applied effects (issue #69)
# ----------------------------------------------------------------------
LEBREAU_ROW = "+1000 Power — Lebreau (1-030R) · Always (while Lebreau is in play)"


def lebreau_card():
    from crystalvision.simulation.engine.cards import load_card_database

    return load_card_database().get("1-030R")


def apply_from(game, source, controller=0):
    from crystalvision.simulation.engine.abilities import LuaEffectContext

    return LuaEffectContext(game, controller, source)


def hover(renderer, code):
    """Hover a point of ``code``'s rect that no later-drawn card covers."""
    renderer.render()
    inner = renderer.inner
    target = rects_by_code(inner)[code]
    pos = next(
        (x, y)
        for y in range(target.top, target.bottom, 4)
        for x in range(target.left, target.right, 4)
        if getattr(inner.card_at((x, y)), "code", None) == code
    )
    renderer.render(hover_pos=pos)
    assert renderer.hover_card_code == code
    return inner


def test_hover_lists_lebreau_effect_and_drops_it_when_lebreau_leaves(renderer):
    game = renderer.game
    lebreau = Permanent(lebreau_card())
    game.state.players[0].backups.append(lebreau)

    inner = hover(renderer, "AFW-0")  # make_card Forwards are Fire
    assert inner.last_effect_lines == ["Power 1000 printed +1000 = 2000", LEBREAU_ROW]
    with_effects = inner.last_preview_rect.copy()
    # Backups never receive Forward power grants: no section.
    hover(renderer, "ABK-0")
    assert inner.last_effect_lines == []

    game.state.players[0].backups.remove(lebreau)
    inner = hover(renderer, "AFW-0")
    assert inner.last_effect_lines == []
    assert game.power_of(game.state.players[0].forwards[0]) == 1000
    assert inner.last_preview_rect.height < with_effects.height


def test_hover_effects_work_for_both_players(renderer):
    game = renderer.game
    game.state.players[1].backups.append(Permanent(lebreau_card()))
    assert hover(renderer, "BFW-1").last_effect_lines[-1] == LEBREAU_ROW
    assert hover(renderer, "AFW-1").last_effect_lines == []


def test_no_effects_hover_and_no_hover_pixels_identical_with_provider(renderer):
    import numpy as np

    inner, game = renderer.inner, renderer.game

    def shot(hover_pos, provider):
        inner.render_game(game.state, game.power_of, hover_pos, provider)
        return renderer.pygame.surfarray.array3d(inner.screen).copy()

    # No hover: the provider never changes the board.
    assert np.array_equal(shot(None, None), shot(None, game.applied_effects))
    renderer.render()
    target = rects_by_code(inner)["AFW-0"].center
    # A permanent without effects: the subsection is omitted entirely.
    assert np.array_equal(shot(target, None), shot(target, game.applied_effects))
    assert inner.last_effect_lines == []

    game.state.players[0].backups.append(Permanent(lebreau_card()))
    plain = shot(None, game.applied_effects)
    assert not np.array_equal(shot(target, game.applied_effects), plain)
    empty = (inner.screen_width - 5, SCREEN_HEIGHT // 2 + 200)
    assert np.array_equal(plain, shot(empty, game.applied_effects))
    assert inner.last_effect_lines == []


def test_expired_effect_leaves_no_stale_row(renderer):
    game = renderer.game
    forward = game.state.players[0].forwards[0]
    source = game.state.players[0].backups[0]
    target = apply_from(game, source)._wrap_target(forward)
    target.gain_power(2000)
    target.grant_keyword("Haste")
    lines = hover(renderer, "AFW-0").last_effect_lines
    assert "+2000 Power — Card ABK-0 (ABK-0) · Until end of turn" in lines
    assert "Haste — Card ABK-0 (ABK-0) · Until end of turn" in lines

    game._end_turn()
    assert hover(renderer, "AFW-0").last_effect_lines == []


def test_many_effects_are_capped_and_fit_small_screen(pg):
    from crystalvision.simulation.engine.render import PygameRenderer

    renderer = PygameRenderer(board_game(), render_mode="rgb_array", screen_height=500)
    try:
        game = renderer.game
        forward = game.state.players[0].forwards[0]
        for n in range(30):
            apply_from(game, make_card(f"SRC-{n}"))._wrap_target(forward).gain_power(
                100
            )
        inner = hover(renderer, "AFW-0")
        overlay = inner.last_preview_rect
        assert inner.screen.get_rect().contains(overlay)
        lines = inner.last_effect_lines
        assert lines[0] == "Power 1000 printed +3000 = 4000"
        assert lines[-1].endswith(" more")
        shown = len(lines) - 2  # summary and the "+N more" line
        assert shown + int(lines[-1].split()[0]) == 30
        assert len(lines) - 1 <= inner.max_effect_rows

        # Even a huge preview request leaves room for the section.
        inner.preview_height = 5000
        inner = hover(renderer, "AFW-0")
        assert inner.screen.get_rect().contains(inner.last_preview_rect)
        assert inner.last_effect_lines[-1].endswith(" more")
    finally:
        renderer.close()


def test_placeholder_card_with_unicode_source_lists_effects(renderer):
    game = renderer.game
    card = replace(make_card("NOART-UNI"), name="クラウド Cloud")
    forward = Permanent(card)
    game.state.players[0].forwards = [forward]
    source = replace(make_card("SRC-UNI", card_type="Backup"), name="ティファ Tifa")
    game.state.players[0].backups = [Permanent(source)]
    apply_from(game, source)._wrap_target(forward).grant_keyword("Brave")
    inner = hover(renderer, "NOART-UNI")
    assert inner.last_preview_rect is not None
    assert inner.last_effect_lines == [
        "Brave — ティファ Tifa (SRC-UNI) · Until end of turn"
    ]


def test_effect_source_hidden_unless_viewer_may_see_it(renderer):
    game = renderer.game
    inner = renderer.inner
    inner.reveal_all = False
    inner.viewer = 0
    secret = game.state.players[1].hand[0]  # opponent hand: hidden
    forward = game.state.players[0].forwards[0]
    apply_from(game, secret, controller=1)._wrap_target(forward).gain_power(-1000)

    lines = hover(renderer, "AFW-0").last_effect_lines
    assert lines[-1] == "-1000 Power — Hidden source · Until end of turn"
    assert not any(secret.code in line or secret.name in line for line in lines)

    # Once the source is in a public zone it may be named.
    game.state.players[1].hand.remove(secret)
    game.state.players[1].break_zone.append(secret)
    lines = hover(renderer, "AFW-0").last_effect_lines
    assert lines[-1] == (
        f"-1000 Power — {secret.name} ({secret.code}) · Until end of turn"
    )

    # Reveal-all (explicit) names a source in either hand.
    game.state.players[1].break_zone.remove(secret)
    game.state.players[1].hand.append(secret)
    inner.reveal_all = True
    assert secret.code in hover(renderer, "AFW-0").last_effect_lines[-1]


def test_ui_hover_and_selected_detail_share_effect_rows(ui, pg):
    from crystalvision.simulation.engine.actions import Attack

    game = ui.game
    game.state.players[0].backups.append(Permanent(lebreau_card()))
    ui._draw()
    target = rects_by_code(ui.renderer.inner)["AFW-0"]
    ui._process_event(motion(pg, target.center), [Pass()])
    ui._draw()
    assert LEBREAU_ROW in ui.renderer.inner.last_effect_lines

    game.state.turn_player = 0
    actions = [Attack(0)]
    ui.selected = 0
    _header, body = ui._selected_detail(actions)
    assert "Effects applied:" in body
    assert "+1000 Power - Lebreau (1-030R) | Always (while Lebreau is in play)" in body
