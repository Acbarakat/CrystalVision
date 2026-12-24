"""Pygame board rendering for the basic FFTCG engine.

This is a thin driver around
:class:`crystalvision.simulation.render.FFTCGRender`, which owns the actual
board drawing (card images with a placeholder fallback, zones and field
rows). It supports the PettingZoo-style render modes ``"human"`` (a window)
and ``"rgb_array"`` (an off-screen surface returned as a numpy array), which
makes it usable headlessly and in the AEC environment.

``reveal_mode`` picks what ``viewer=i`` (seat 0 unless given) sees (FFTCG
CR ver.3.3 §§7.6-7.13; see ``crystalvision.simulation.render.card_visible``):
"forget" (default) shows only what seat ``i`` may see now, "persist" also
keeps showing Hand cards seat ``i`` legally saw, and both are safe to show
that player. "all" (``reveal_all=True``) is the explicit debug/hotseat
opt-in that shows both hands and leaks private information.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .rules import Game

RENDER_MODES = ("human", "rgb_array")


def _rgb_frame(surfarray, surface):
    """``surface`` as a ``[height, width, RGB]`` array of its own.

    The same pixels as ``surfarray.array3d`` (rows first), which converts one
    pixel at a time and took most of the time of a frame; copying the three
    colour planes takes a few percent of that.
    """
    import numpy as np

    try:
        pixels = surfarray.pixels3d(surface)
    except ValueError:  # not a 24 or 32 bit surface: no view of its pixels
        return np.transpose(surfarray.array3d(surface), axes=(1, 0, 2))
    pixels = pixels.transpose(1, 0, 2)
    frame = np.empty(pixels.shape, dtype=np.uint8)
    for channel in range(3):
        frame[..., channel] = pixels[..., channel]
    return frame


class PygameRenderer:
    """Draw a :class:`~crystalvision.simulation.engine.rules.Game` board."""

    def __init__(
        self,
        game: "Game",
        render_mode: str = "human",
        screen_height: int = 1200,
        caption: str = "FFTCG 1v1",
        hover_preview: bool = True,
        preview_height: int | None = None,
        reveal_all: bool | None = None,
        viewer: int | None = 0,
        reveal_mode: str | None = None,
        animations: bool | None = None,
    ) -> None:
        if render_mode not in RENDER_MODES:
            raise ValueError(f"render_mode must be one of {RENDER_MODES}")

        import pygame

        from ..render import FFTCGRender

        self.pygame = pygame
        self.game = game
        self.render_mode = render_mode

        # pygame.init() does not create a display; only "human" mode does,
        # so "rgb_array" works headlessly.
        pygame.init()
        if render_mode == "human":
            pygame.display.set_caption(caption)
            self.clock = pygame.time.Clock()
        else:
            self.clock = None

        self.inner = FFTCGRender(
            screen_height,
            render_mode=render_mode,
            reveal_all=reveal_all,
            viewer=viewer,
            reveal_mode=reveal_mode,
        )
        # Visual effects (``engine.fx``): attack motion, auras, particles,
        # banners. On by default for the window only, so ``rgb_array`` frames
        # stay deterministic and unchanged; ``animations=True`` opts in and
        # ``CRYSTALVISION_ANIMATIONS=0`` turns the default off.
        if animations is None:
            animations = (
                render_mode == "human"
                and os.environ.get("CRYSTALVISION_ANIMATIONS", "1") != "0"
            )
        self.inner.rules = getattr(game, "rules", None)
        self.fx = None
        if animations:
            from .fx import FxDirector

            self.fx = FxDirector(game)
        self.inner.fx = self.fx
        self.inner.hover_preview = hover_preview
        self.inner.preview_height = preview_height
        # Physical pointer position, tracked from MOUSEMOTION in human mode.
        self.hover_pos: tuple[int, int] | None = None
        self.hover_card = None

    @property
    def hover_card_code(self) -> str | None:
        return getattr(self.hover_card, "code", None)

    def render(self, hover_pos=None):
        """Draw the board; return an RGB array in ``rgb_array`` mode.

        In human mode the tracked pointer position drives the hover preview.
        ``rgb_array`` ignores the physical pointer; pass ``hover_pos``
        explicitly to render a preview there.
        """
        if hover_pos is None and self.render_mode == "human":
            hover_pos = self.hover_pos
        if self.fx is not None:
            self.fx.observe(self.game)
        self.inner.render_game(
            self.game.state,
            self.game.power_of,
            hover_pos,
            applied_effects=self.game.applied_effects,
        )
        if self.fx is not None:
            self.fx.paint_overlay(self.inner)
        self.hover_card = (
            self.inner.card_at(hover_pos) if self.inner.hover_preview else None
        )

        if self.render_mode == "human":
            self.pygame.display.flip()
            return None

        return _rgb_frame(self.pygame.surfarray, self.inner.screen)

    def handle_events(self) -> bool:
        """Return False when the window should close (no-op off-screen)."""
        if self.render_mode != "human":
            return True
        for event in self.pygame.event.get():
            if event.type == self.pygame.QUIT:
                return False
            if event.type == self.pygame.MOUSEMOTION:
                self.hover_pos = tuple(event.pos)
            elif event.type == getattr(self.pygame, "WINDOWLEAVE", None):
                self.clear_hover()
            if event.type == self.pygame.KEYDOWN and event.key in (
                self.pygame.K_ESCAPE,
                self.pygame.K_q,
            ):
                return False
        return True

    def clear_hover(self) -> None:
        """Forget the pointer position and hovered card."""
        self.hover_pos = None
        self.hover_card = None

    def resize(self, screen_height: int) -> None:
        """Resize the board; clears hover state and recorded hit rects."""
        self.inner.resize(screen_height)
        self.clear_hover()

    def tick(self, fps: int = 30) -> None:
        if self.clock is not None:
            self.clock.tick(fps)

    def close(self) -> None:
        self.pygame.quit()
