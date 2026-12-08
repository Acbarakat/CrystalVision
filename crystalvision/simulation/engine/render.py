"""Pygame board rendering for the basic FFTCG engine.

This is a thin driver around
:class:`crystalvision.simulation.render.FFTCGRender`, which owns the actual
board drawing (card images with a placeholder fallback, zones and field
rows). It supports the PettingZoo-style render modes ``"human"`` (a window)
and ``"rgb_array"`` (an off-screen surface returned as a numpy array), which
makes it usable headlessly and in the AEC environment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .rules import Game

RENDER_MODES = ("human", "rgb_array")


class PygameRenderer:
    """Draw a :class:`~crystalvision.simulation.engine.rules.Game` board."""

    def __init__(
        self,
        game: "Game",
        render_mode: str = "human",
        screen_height: int = 1200,
        caption: str = "FFTCG 1v1",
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

        self.inner = FFTCGRender(screen_height, render_mode=render_mode)

    def render(self):
        """Draw the board; return an RGB array in ``rgb_array`` mode."""
        import numpy as np

        self.inner.render_game(self.game.state, self.game.power_of)

        if self.render_mode == "human":
            self.pygame.display.flip()
            return None

        array = self.pygame.surfarray.array3d(self.inner.screen)
        return np.transpose(array, axes=(1, 0, 2))

    def handle_events(self) -> bool:
        """Return False when the window should close (no-op off-screen)."""
        if self.render_mode != "human":
            return True
        for event in self.pygame.event.get():
            if event.type == self.pygame.QUIT:
                return False
            if event.type == self.pygame.KEYDOWN and event.key in (
                self.pygame.K_ESCAPE,
                self.pygame.K_q,
            ):
                return False
        return True

    def tick(self, fps: int = 30) -> None:
        if self.clock is not None:
            self.clock.tick(fps)

    def close(self) -> None:
        self.pygame.quit()
