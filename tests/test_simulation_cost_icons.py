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
