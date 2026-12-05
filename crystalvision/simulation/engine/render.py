"""Optional pygame board renderer for the basic FFTCG engine.

Pygame is imported lazily so the engine stays usable without the simulation
dependency group installed. Card images are not drawn yet (the local image
dataset is gitignored); each permanent is shown as a coloured tile with its
code, name, power, damage and dull state.

Supports the PettingZoo-style render modes ``"human"`` (a window) and
``"rgb_array"`` (an off-screen surface returned as a numpy array), which is
what makes it usable headlessly and in the AEC environment.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .rules import Game
    from .state import Permanent

BACKGROUND = (24, 24, 32)
PANEL = (40, 40, 52)
TEXT = (235, 235, 240)
MUTED = (130, 130, 145)
ACCENT = (230, 190, 80)
DAMAGE = (220, 80, 80)

RENDER_MODES = ("human", "rgb_array")

ELEMENT_COLORS = {
    "Fire": (205, 80, 65),
    "Ice": (95, 165, 210),
    "Wind": (90, 175, 120),
    "Earth": (170, 130, 70),
    "Lightning": (190, 150, 220),
    "Water": (70, 120, 200),
    "Light": (225, 215, 170),
    "Dark": (105, 85, 130),
}


class PygameRenderer:
    """Draw a :class:`~crystalvision.simulation.engine.rules.Game` board."""

    def __init__(
        self,
        game: "Game",
        render_mode: str = "human",
        size: tuple[int, int] = (1200, 800),
        caption: str = "FFTCG Simulation",
    ) -> None:
        if render_mode not in RENDER_MODES:
            raise ValueError(f"render_mode must be one of {RENDER_MODES}")

        import pygame

        self.pygame = pygame
        self.game = game
        self.render_mode = render_mode
        self.size = size

        pygame.init()
        if render_mode == "human":
            self.screen = pygame.display.set_mode(size)
            pygame.display.set_caption(caption)
            self.clock = pygame.time.Clock()
        else:
            self.screen = pygame.Surface(size)
            self.clock = None

        self.font = pygame.font.Font(None, 26)
        self.small = pygame.font.Font(None, 20)
        self.tiny = pygame.font.Font(None, 16)

    # ------------------------------------------------------------------
    def _text(self, text: object, pos: tuple[int, int], color=TEXT, font=None):
        surface = (font or self.font).render(str(text), True, color)
        self.screen.blit(surface, pos)

    def _permanent(self, permanent: "Permanent", rect) -> None:
        pygame = self.pygame
        color = ELEMENT_COLORS.get(permanent.card.element, (90, 90, 110))
        if permanent.dull:
            color = tuple(channel // 2 for channel in color)

        pygame.draw.rect(self.screen, color, rect, border_radius=4)
        pygame.draw.rect(self.screen, (15, 15, 20), rect, 1, border_radius=4)

        self._text(permanent.card.code, (rect.x + 4, rect.y + 3), font=self.tiny)
        name = permanent.card.name
        if len(name) > 15:
            name = name[:14] + "."
        self._text(name, (rect.x + 4, rect.y + 19), font=self.tiny)

        if permanent.card.is_forward:
            self._text(
                f"P {permanent.power}",
                (rect.x + 4, rect.bottom - 17),
                font=self.tiny,
            )
            if permanent.damage:
                self._text(
                    f"D {permanent.damage}",
                    (rect.right - 30, rect.bottom - 17),
                    DAMAGE,
                    self.tiny,
                )
        if permanent.dull:
            self._text("dull", (rect.right - 26, rect.y + 3), MUTED, self.tiny)

    def draw(self) -> None:
        pygame = self.pygame
        state = self.game.state
        self.screen.fill(BACKGROUND)

        header = f"Turn {state.turn}  |  {state.phase.value}"
        if state.step is not None:
            header += f"  |  {state.step.value}"
        self._text(header, (16, 12))

        if self.game.over:
            result = (
                "Draw" if state.draw else f"{state.players[state.winner].name} wins"
            )
            self._text(result, (16, 42), ACCENT)

        for index, player in enumerate(state.players):
            x = 20 + index * 590
            panel = pygame.Rect(x, 70, 570, 710)
            pygame.draw.rect(self.screen, PANEL, panel, border_radius=8)

            marker = "  <- turn" if index == state.turn_player else ""
            self._text(f"{player.name}{marker}", (x + 10, 80), ACCENT)
            self._text(
                f"hand {len(player.hand)}   deck {len(player.deck)}   "
                f"damage {player.damage}   break {len(player.break_zone)}",
                (x + 10, 108),
                font=self.small,
            )

            self._text("Backups", (x + 10, 138), font=self.small)
            for offset, backup in enumerate(player.backups[:5]):
                self._permanent(
                    backup, pygame.Rect(x + 10 + offset * 110, 158, 102, 62)
                )

            self._text("Forwards", (x + 10, 232), font=self.small)
            for offset, forward in enumerate(player.forwards[:6]):
                self._permanent(forward, pygame.Rect(x + 10 + offset * 92, 252, 84, 90))

            self._text("Monsters", (x + 10, 354), font=self.small)
            for offset, monster in enumerate(player.monsters[:6]):
                self._permanent(monster, pygame.Rect(x + 10 + offset * 92, 374, 84, 70))

            self._text("Hand", (x + 10, 456), font=self.small)
            for offset, card in enumerate(player.hand[:8]):
                self._text(
                    f"{card.code} {card.name[:18]}",
                    (x + 10, 478 + offset * 18),
                    font=self.tiny,
                )

            self._text("Break zone", (x + 10, 640), font=self.small)
            break_codes = ", ".join(card.code for card in player.break_zone[-6:])
            self._text(break_codes or "-", (x + 10, 662), MUTED, self.tiny)

    def render(self):
        """Draw the board; return an RGB array in ``rgb_array`` mode."""
        import numpy as np

        self.draw()
        if self.render_mode == "human":
            self.pygame.display.flip()
            return None

        array = self.pygame.surfarray.array3d(self.screen)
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
