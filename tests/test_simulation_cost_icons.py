"""Cost icons for the Pygame renderer."""

from __future__ import annotations

from pathlib import Path

import pygame
import pytest

from crystalvision.simulation.engine.cards import Card
from crystalvision.simulation.render import FFTCGRender

ELEMENTS = ("Fire", "Ice", "Wind", "Earth", "Lightning", "Water", "Light", "Dark")
ASSET_DIR = Path(__file__).parents[1] / "crystalvision/simulation/assets/markup"


def make_card(code="X", cost=3, elements=("Fire",)) -> Card:
    return Card(
        code=code,
        name="Cost Card",
        elements=elements,
        cost=cost,
        power=1000,
        card_type="Forward",
    )


@pytest.fixture
def renderer(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.font.init()
    render = FFTCGRender(400, render_mode="rgb_array")
    try:
        yield render
    finally:
        pygame.quit()


@pytest.mark.parametrize("element", ELEMENTS)
def test_element_cost_icon_assets_exist_and_scale(renderer, element):
    asset = ASSET_DIR / f"{element}.png"
    assert asset.is_file()
    assert asset.stat().st_size > 0

    source = renderer.get_markup_icon(element)
    assert source is not None
    original_size = source.get_size()
    original_rect = source.get_rect()
    scaled = renderer.get_scaled_markup_icon(element, 17)
    assert scaled is not None
    assert scaled.get_size() == (17, 17)
    assert source.get_size() == original_size
    assert source.get_rect() == original_rect


def test_render_card_cost_icons_number_elements_zero_and_multielement(
    renderer, monkeypatch
):
    rendered_text: list[str] = []
    icon_calls: list[tuple[str, int]] = []

    class FakeFont:
        def render(self, text, _antialias, _color):
            rendered_text.append(str(text))
            return pygame.Surface((8, 12))

    def fake_icon(name, size):
        icon_calls.append((name, size))
        return pygame.Surface((size, size))

    monkeypatch.setattr(renderer, "get_font", lambda *_args, **_kwargs: FakeFont())
    monkeypatch.setattr(renderer, "get_scaled_markup_icon", fake_icon)

    width = renderer.render_card_cost_icons(
        make_card(cost=4, elements=("Fire", "Ice")), 10, 10, 84
    )
    assert width > 0
    assert rendered_text.count("4") == 1
    icon_size = icon_calls[0][1]
    assert ("Fire", icon_size) in icon_calls
    assert ("Ice", icon_size) in icon_calls
    assert len(icon_calls) == 2

    rendered_text.clear()
    icon_calls.clear()
    renderer.render_card_cost_icons(make_card(cost=0, elements=("Dark",)), 0, 0, 60)
    assert "0" in rendered_text
    assert ("Dark", icon_calls[0][1]) in icon_calls


def test_missing_icon_falls_back_to_element_text(renderer, monkeypatch):
    rendered_text: list[str] = []

    class FakeFont:
        def render(self, text, _antialias, _color):
            rendered_text.append(str(text))
            return pygame.Surface((8, 12))

    monkeypatch.setattr(renderer, "get_font", lambda *_args, **_kwargs: FakeFont())
    monkeypatch.setattr(renderer, "get_scaled_markup_icon", lambda *_args: None)

    renderer.render_card_cost_icons(make_card(cost=2, elements=("Fire",)), 0, 0, 80)
    assert "2" in rendered_text
    assert "F" in rendered_text  # element-letter fallback, no exception


def test_actually_render_cost_badge_pixels(renderer):
    renderer.screen.fill((0, 0, 0))
    before = pygame.image.tobytes(renderer.screen, "RGBA")
    renderer.render_card_cost_icons(
        make_card(cost=3, elements=("Fire", "Wind")), 4, 4, 84
    )
    after = pygame.image.tobytes(renderer.screen, "RGBA")
    assert after != before


def test_render_fftcg_markup_generated_icons_when_pngs_missing(renderer, monkeypatch):
    monkeypatch.setattr(renderer, "get_scaled_markup_icon", lambda *_args: None)
    renderer.screen.fill((0, 0, 0))
    before = pygame.image.tobytes(renderer.screen, "RGBA")
    renderer.render_fftcg_markup(
        "《1》《X》《一般》《LB》《ダル》《S》《C》", 4, 4, 300
    )
    after = pygame.image.tobytes(renderer.screen, "RGBA")
    assert after != before


def test_render_fftcg_markup_real_pixels(renderer):
    renderer.screen.fill((0, 0, 0))
    before = pygame.image.tobytes(renderer.screen, "RGBA")
    renderer.render_fftcg_markup(
        "《火》《ダル》《S》《C》[[br]]Printed ability", 4, 4, 300
    )
    after = pygame.image.tobytes(renderer.screen, "RGBA")
    assert after != before


def test_render_fftcg_markup_inline_icons_markup_wrapping_and_style(
    renderer, monkeypatch
):
    rendered_text: list[str] = []
    rendered_colors: list[tuple] = []
    icon_calls: list[tuple[str | None, int]] = []

    class FakeFont:
        def render(self, text, _antialias, color):
            rendered_text.append(str(text))
            rendered_colors.append(tuple(color))
            return pygame.Surface((max(1, len(str(text)) * 4), 12))

        def size(self, _text):
            return (4, 12)

        def get_height(self):
            return 12

    monkeypatch.setattr(renderer, "get_font", lambda *_args, **_kwargs: FakeFont())
    monkeypatch.setattr(
        renderer,
        "get_scaled_markup_icon",
        lambda name, size: (
            icon_calls.append((name, size)) or pygame.Surface((size, size))
        ),
    )

    markup = (
        "[[ex]]EX BURST[[/]] "
        + " ".join(
            [
                "《火》",
                "《氷》",
                "《風》",
                "《土》",
                "《雷》",
                "《水》",
                "《光》",
                "《闇》",
            ]
        )
        + "《1》《X》《ダル》《S》《C》《一般》《LB》"
        + "[[s]]Celestial Stasis[[/]] "
        + "[[i]]Card Name (Auron)[[/]] [[b]]bold[[/]] "
        + "[[br]]wrapped words which are rendered inline"
    )
    rendered_height = renderer.render_fftcg_markup(
        markup,
        10,
        10,
        max_width=180,
        size=16,
        color=(1, 2, 3),
    )

    joined = "\n".join(rendered_text)
    assert rendered_height > 0
    for raw in ("[[", "]]", "《火》", "《ダル》", "《S》", "《C》"):
        assert raw not in joined
    for rendered in (
        "EX",
        "BURST",
        "Celestial",
        "Stasis",
        "Card",
        "Name",
        "(Auron)",
        "bold",
    ):
        assert rendered in rendered_text
    assert "CP" not in joined
    assert "Generic" not in joined
    assert "Limit Break" not in joined
    assert "1" in rendered_text
    assert "X" in rendered_text
    assert "LB" in rendered_text
    assert rendered_colors
    assert (1, 2, 3) in rendered_colors
    assert (30, 30, 35) in rendered_colors  # generated icon inner rendering
    icon_names = {name for name, _size in icon_calls}
    assert {
        "Fire",
        "Ice",
        "Wind",
        "Earth",
        "Lightning",
        "Water",
        "Light",
        "Dark",
        "Dull",
        "Special",
        "Crystal",
    }.issubset(icon_names - {None})
    assert all(size == 20 for _name, size in icon_calls)
