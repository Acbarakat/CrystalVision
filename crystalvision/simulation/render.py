import os
import re
from functools import cached_property, cache
from typing import Tuple, Dict, Any, Protocol

import pygame
import numpy as np
import pandas as pd
from pettingzoo.classic.rlcard_envs.rlcard_utils import (
    calculate_height,
    calculate_offset,
    calculate_width,
    get_font,
    get_image,
)


class CardView(Protocol):
    """Read-only view of a card needed for rendering."""

    code: str
    name: str
    power: int


class PermanentView(Protocol):
    """Read-only view of a field permanent needed for rendering."""

    card: CardView
    dull: bool
    power: int
    damage: int


class PlayerView(Protocol):
    """Read-only view of a player needed for rendering."""

    name: str
    hand: list
    deck: list
    damage_zone: list
    break_zone: list
    forwards: list
    backups: list
    monsters: list

    @property
    def damage(self) -> int: ...


class GameStateView(Protocol):
    """Read-only view of the game state needed for rendering."""

    players: list
    turn: int
    turn_player: int
    phase: Any
    step: Any
    winner: int | None
    draw: bool


class FFTCGRender:
    """Pygame renderer for FFTCG game states.

    Consumes a small read-only view (``GameStateView``) rather than importing
    any engine or environment internals. Cached surfaces are treated as
    immutable: callers always receive scaled copies.
    """

    def __init__(self, screen_height: int, render_mode: str) -> None:
        self.screen_height = screen_height
        self.render_mode = render_mode
        # Fonts are needed for placeholders and labels; this does not
        # create a display, so rgb_array stays headless.
        pygame.font.init()

    def __repr__(self) -> str:
        return (
            f"<FFTCGRender (size: {self.screen_height}x{self.screen_width}, "
            f"render_mode: {self.render_mode})>"
        )

    @cached_property
    def screen(self) -> pygame.Surface:
        if self.render_mode == "human":
            screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            pygame.display.set_caption("FFTCG 1v1")
            return screen
        return pygame.Surface((self.screen_width, self.screen_height))

    @cached_property
    def screen_width(self) -> int:
        return int(self.screen_height * (1 / 20) + 3.5 * (self.screen_height * 1 / 2))

    @cached_property
    def tile_size(self) -> int:
        # Setup dimensions for card size and setup for colors
        return self.screen_height * 2 // 10

    def draw_borders(self, x, y, width, height, bw, color):
        pygame.draw.line(
            self.screen, color, (x - bw // 2 + 1, y), (x + width + bw // 2, y), bw
        )
        pygame.draw.line(
            self.screen,
            color,
            (x - bw // 2 + 1, y + height),
            (x + width + bw // 2, y + height),
            bw,
        )
        pygame.draw.line(
            self.screen, color, (x, y - bw // 2 + 1), (x, y + height + bw // 2), bw
        )
        pygame.draw.line(
            self.screen,
            color,
            (x + width, y - bw // 2 + 1),
            (x + width, y + height + bw // 2),
            bw,
        )

    def render(self, player1_state: Dict[str, Any], player2_state: Dict[str, Any]):
        bg_color = (7, 99, 36)
        white = (255, 255, 255)
        self.screen.fill(bg_color)

        # center divider
        pygame.draw.line(
            self.screen,
            white,
            (0, self.screen_height // 2),
            (self.screen_width, self.screen_height // 2),
        )

        self.render_player1(player1_state)
        self.render_player2(player2_state)

    def render_player1(self, state: Dict[str, Any]):
        # print(state)
        self.render_player_title(0, f"Player 1 - {state['deck'].attrs['name']}")
        self.render_player_hand(0, state["hand"])
        self.render_player_deck(0, state["deck"])
        self.render_player_damage_zone(0, state["damage_zone"])
        self.render_player_break_zone(0, state["break_zone"])

    def render_player2(self, state: Dict[str, Any]):
        self.render_player_title(1, f"Player 2 - {state['deck'].attrs['name']}")
        self.render_player_hand(1, state["hand"])
        self.render_player_deck(1, state["deck"])
        self.render_player_damage_zone(1, state["damage_zone"])
        self.render_player_break_zone(1, state["break_zone"])

    @cache
    def get_font(self, font_name: str, font_size: int) -> pygame.font.Font:
        return get_font(font_name, font_size)

    @property
    def possible_agents(self):
        return ["player1", "player2"]

    def render_player_title(
        self, i: int, title: str, color: Tuple[int] = (255, 255, 255)
    ):
        # Load and blit text for player name
        font = self.get_font(os.path.join("font", "Minecraft.ttf"), 36)
        text = font.render(title, True, color)
        textRect = text.get_rect()
        offset = calculate_height(
            self.screen_height,
            4,
            1 if i % 2 == 1 else 3,
            self.tile_size,
            -(22 / 20) if i % 2 == 1 else (23 / 20),
        )

        textRect.center = (
            (
                self.screen_width
                / (np.ceil(len(self.possible_agents) / 2) + 1)
                * np.ceil((i + 1) / 2)
            ),
            offset,
        )

        self.screen.blit(text, textRect)

    @cached_property
    def card_image_dir(self) -> str:
        return os.path.join(os.path.dirname(__file__), "..", "..", "data", "thumb")

    @cache
    def get_card_source(self, card_code: str) -> pygame.Surface:
        """Load and cache the unscaled card image (or a placeholder).

        The returned surface is shared and must be treated as immutable.
        """
        card_path = os.path.join(self.card_image_dir, f"{card_code}_eg.jpg")
        if os.path.exists(card_path):
            try:
                return get_image(card_path)
            except (FileNotFoundError, OSError, pygame.error):
                pass
        # The image dataset is local-only; use a stable-size placeholder.
        return self.get_placeholder_image(card_code)

    def get_card_image(self, card_code: str) -> pygame.Surface:
        """Return a scaled copy of the card image."""
        return pygame.transform.scale(
            self.get_card_source(card_code),
            (int(self.tile_size * (142 / 197)), int(self.tile_size)),
        )

    @cache
    def get_placeholder_image(self, card_code: str) -> pygame.Surface:
        surface = pygame.Surface((179, 250))
        surface.fill((55, 55, 70))
        pygame.draw.rect(surface, (220, 220, 230), surface.get_rect(), 4)
        font = self.get_font(os.path.join("font", "Minecraft.ttf"), 32)
        text = font.render(card_code, True, (235, 235, 240))
        surface.blit(text, text.get_rect(center=(surface.get_width() // 2, 60)))
        return surface

    def render_player_hand(self, i: int, hand: pd.DataFrame, tile_scale: int = 31):
        for j, card in hand.iterrows():
            card_img = self.get_card_image(card["code"])
            # Players with even id go above public cards
            offset = calculate_height(
                self.screen_height,
                4,
                1 if i % 2 == 1 else 3,
                self.tile_size,
                -1 if i % 2 == 1 else 0,
            )

            self.screen.blit(
                card_img,
                (
                    (
                        calculate_width(
                            self.possible_agents,
                            self.screen_width,
                            i,
                            self.tile_size,
                            tile_scale=tile_scale,
                        )
                        - calculate_offset(hand, j, self.tile_size)
                    ),
                    offset,
                ),
            )

    def render_player_deck(
        self,
        i: int,
        deck: pd.DataFrame,
        tile_scale: int = 31,
        color: Tuple[int] = (255, 255, 255),
    ):
        # TODO: Render a box if deck is empty
        card_img = self.get_card_image(deck.iloc[0]["code"])
        offset = calculate_height(
            self.screen_height,
            4,
            1 if i % 2 == 1 else 3,
            self.tile_size,
            # 0 if i % 2 == 1 else -1
            (2 / 20) if i % 2 == 1 else -(23 / 20),
        )
        base = calculate_width(
            self.possible_agents,
            self.screen_width,
            i,
            self.tile_size,
            tile_scale=tile_scale,
        )

        self.screen.blit(
            card_img,
            (
                (
                    base
                    - calculate_offset(
                        self.possible_agents, -4 if i % 2 == 1 else 5, self.tile_size
                    )
                ),
                offset,
            ),
        )

        font = self.get_font(os.path.join("font", "Minecraft.ttf"), 24)
        text = font.render(f"Deck ({deck.shape[0]})", True, color)
        textRect = text.get_rect()

        offset = calculate_height(
            self.screen_height,
            4,
            1 if i % 2 == 1 else 3,
            self.tile_size,
            # 0 if i % 2 == 1 else -1
            (1 / 20) if i % 2 == 1 else -(1.5 / 20),
        )
        textRect.center = (
            (
                base
                - calculate_offset(
                    self.possible_agents, -3.55 if i % 2 == 1 else 5.45, self.tile_size
                )
            ),
            offset,
        )

        self.screen.blit(text, textRect)

    def render_player_break_zone(
        self,
        i: int,
        break_zone: pd.DataFrame,
        tile_scale: int = 31,
        color: Tuple[int] = (255, 255, 255),
    ):
        # TODO: Render a box if deck is empty
        card_img = None
        if not break_zone.empty:
            card_img = self.get_card_image(break_zone.iloc[0]["code"])

        offset = calculate_height(
            self.screen_height,
            4,
            1 if i % 2 == 1 else 3,
            self.tile_size,
            -(22 / 20) if i % 2 == 1 else (1 / 20),
        )
        base = calculate_width(
            self.possible_agents,
            self.screen_width,
            i,
            self.tile_size,
            tile_scale=tile_scale,
        )

        x = base - calculate_offset(
            self.possible_agents, -4 if i % 2 == 1 else 5, self.tile_size
        )

        if card_img:
            self.screen.blit(
                card_img,
                (
                    x,
                    offset,
                ),
            )
        else:
            # TODO: Get height and width dynamically
            self.draw_borders(x, offset, 172, 240, 5, color)

        font = self.get_font(os.path.join("font", "Minecraft.ttf"), 24)
        text = font.render(f"Break Zone ({break_zone.shape[0]})", True, color)
        textRect = text.get_rect()

        offset = calculate_height(
            self.screen_height,
            4,
            1 if i % 2 == 1 else 3,
            self.tile_size,
            -(23.5 / 20) if i % 2 == 1 else (23 / 20),
        )
        textRect.center = (
            (
                base
                - calculate_offset(
                    self.possible_agents, -3.55 if i % 2 == 1 else 5.45, self.tile_size
                )
            ),
            offset,
        )

        self.screen.blit(text, textRect)

    def render_player_damage_zone(
        self,
        i: int,
        damage_zone: pd.DataFrame,
        tile_scale: int = 31,
        color: Tuple[int] = (255, 255, 255),
    ):
        base = calculate_width(
            self.possible_agents,
            self.screen_width,
            i,
            self.tile_size,
            tile_scale=tile_scale,
        )

        for j in range(7):
            card_img = None
            j = j if i % 2 == 1 else -j
            if abs(j) < damage_zone.shape[0]:
                card_img = self.get_card_image(damage_zone.iloc[j]["code"])
                card_img = pygame.transform.rotate(card_img, 90)

            offset = calculate_height(
                self.screen_height,
                4,
                1 if i % 2 != 1 else 3,
                self.tile_size,
                (j - 3) * 0.25,
            )

            x = base - calculate_offset(
                self.possible_agents, -4 if i % 2 == 1 else 5, self.tile_size
            )

            if card_img:
                self.screen.blit(
                    card_img,
                    (
                        x,
                        offset,
                    ),
                )
            else:
                # TODO: Get height and width dynamically
                self.draw_borders(x, offset, 240, 172, 5, color)

        font = self.get_font(os.path.join("font", "Minecraft.ttf"), 24)
        text = font.render(f"Damage Zone ({damage_zone.shape[0]})", True, color)
        textRect = text.get_rect()

        offset = calculate_height(
            self.screen_height,
            4,
            1 if i % 2 == 1 else 3,
            self.tile_size,
            -(23.5 / 20) if i % 2 != 1 else (23 / 20),
        )
        textRect.center = (
            (
                base
                - calculate_offset(
                    self.possible_agents, -3.55 if i % 2 != 1 else 5.45, self.tile_size
                )
            ),
            offset,
        )

        self.screen.blit(text, textRect)

    # ------------------------------------------------------------------
    # Basic engine rendering (crystalvision.simulation.engine)
    # ------------------------------------------------------------------
    def blit_text(
        self,
        text: str,
        x: int,
        y: int,
        size: int = 24,
        color: Tuple[int] = (255, 255, 255),
    ) -> None:
        font = self.get_font(os.path.join("font", "Minecraft.ttf"), size)
        self.screen.blit(font.render(str(text), True, color), (x, y))

    def blit_card(self, card_code: str, x: int, y: int, height: int) -> int:
        """Draw a card image scaled to ``height``; return its width."""
        img = self.get_scaled_card_image(card_code, height)
        self.screen.blit(img, (x, y))
        return img.get_width()

    @cached_property
    def markup_icon_dir(self) -> str:
        return os.path.join(os.path.dirname(__file__), "assets", "markup")

    @cache
    def get_markup_icon(self, name: str) -> pygame.Surface | None:
        """Load an immutable FFTCG markup/element icon; missing artwork is safe."""
        icon_path = os.path.join(self.markup_icon_dir, f"{name}.png")
        if not os.path.exists(icon_path):
            return None
        try:
            return pygame.image.load(icon_path)
        except (OSError, pygame.error):
            return None

    @cache
    def get_scaled_markup_icon(self, name: str, size: int) -> pygame.Surface | None:
        """Return a scaled copy of a markup icon, or ``None`` if unavailable."""
        image = self.get_markup_icon(name)
        if image is None:
            return None
        return pygame.transform.smoothscale(image, (max(1, size), max(1, size)))

    def render_fftcg_markup(
        self,
        text: str,
        x: int,
        y: int,
        max_width: int,
        size: int = 16,
        color: Tuple[int] = (210, 210, 215),
    ) -> int:
        """Render FFTCG printed markup with inline icons + wrapping."""
        screen = self.screen
        font = self.get_font(os.path.join("font", "Minecraft.ttf"), size)
        line_height = font.get_height() + 3
        origin_x = x
        max_x = x + max_width
        cursor_x = x
        cursor_y = y
        space_width = max(1, font.size(" ")[0])
        icon_size = size + 4

        elements = {
            "火": "Fire",
            "氷": "Ice",
            "風": "Wind",
            "土": "Earth",
            "雷": "Lightning",
            "水": "Water",
            "光": "Light",
            "闇": "Dark",
            "Fire": "Fire",
            "Ice": "Ice",
            "Wind": "Wind",
            "Earth": "Earth",
            "Lightning": "Lightning",
            "Water": "Water",
            "Light": "Light",
            "Dark": "Dark",
        }
        printed = str(text or "")

        def newline() -> None:
            nonlocal cursor_x, cursor_y
            cursor_x = origin_x
            cursor_y += line_height

        def render_icon(
            name: str | None,
            fallback: str,
            generated_icon: pygame.Surface | None = None,
        ) -> None:
            nonlocal cursor_x, cursor_y
            if cursor_x + icon_size > max_x:
                newline()
            icon = self.get_scaled_markup_icon(name, icon_size) if name else None
            if icon is None:
                icon = generated_icon
            if icon is not None:
                screen.blit(icon, (cursor_x, cursor_y))
            else:
                fallback_surface = font.render(fallback[:4], True, color)
                screen.blit(
                    fallback_surface,
                    (
                        cursor_x,
                        cursor_y
                        + max(0, (icon_size - fallback_surface.get_height()) // 2),
                    ),
                )
            cursor_x += icon_size + 2

        def generated_label_icon(label: str) -> pygame.Surface:
            generated = pygame.Surface((icon_size, icon_size), pygame.SRCALPHA)
            inset = 1
            pygame.draw.rect(
                generated,
                (245, 220, 150, 255),
                (inset, inset, icon_size - 2, icon_size - 2),
                border_radius=4,
            )
            pygame.draw.rect(
                generated,
                (75, 55, 35, 255),
                (inset, inset, icon_size - 2, icon_size - 2),
                1,
                border_radius=4,
            )
            label_surface = font.render(label, True, (30, 30, 35))
            max_label_size = max(1, icon_size - 4)
            scale = min(
                1.0,
                max_label_size / max(1, label_surface.get_width()),
                max_label_size / max(1, label_surface.get_height()),
            )
            if scale < 1.0:
                label_surface = pygame.transform.smoothscale(
                    label_surface,
                    (
                        max(1, int(label_surface.get_width() * scale)),
                        max(1, int(label_surface.get_height() * scale)),
                    ),
                )
            generated.blit(
                label_surface,
                (
                    max(0, (icon_size - label_surface.get_width()) // 2),
                    max(0, (icon_size - label_surface.get_height()) // 2),
                ),
            )
            return generated

        def generated_generic_icon() -> pygame.Surface:
            generated = pygame.Surface((icon_size, icon_size), pygame.SRCALPHA)
            card_width = max(5, icon_size // 2)
            card_height = max(5, icon_size * 3 // 5)
            card_width = min(card_width, icon_size - 2)
            card_height = min(card_height, icon_size - 2)
            for left, top in (
                (icon_size // 4, 0),
                (icon_size // 8, icon_size // 5),
                (0, icon_size * 2 // 5),
            ):
                rect = pygame.Rect(left, top, card_width, card_height)
                rect.clamp_ip(pygame.Rect(0, 0, icon_size, icon_size))
                pygame.draw.rect(generated, (35, 45, 60, 255), rect)
                pygame.draw.rect(generated, (245, 220, 150, 255), rect, 1)
            return generated

        def render_word(word: str) -> None:
            nonlocal cursor_x, cursor_y
            if not word:
                return
            surface = font.render(word, True, color)
            if cursor_x > origin_x and cursor_x + surface.get_width() > max_x:
                newline()
            screen.blit(surface, (cursor_x, cursor_y))
            cursor_x += surface.get_width()

        def render_printed_token(token: str) -> None:
            name = token[1:-1].strip()
            if name in elements:
                render_icon(elements[name], name[:1])
            elif name == "ダル" or name.lower() == "dull":
                render_icon("Dull", "D")
            elif name == "S":
                render_icon("Special", "S")
            elif name == "C":
                render_icon("Crystal", "C")
            elif name in ("EX", "EX-BURST"):
                render_icon("EX", "EX", generated_icon=generated_label_icon("EX"))
            elif name == "一般":
                render_icon(
                    "Generic",
                    "Generic Card",
                    generated_icon=generated_generic_icon(),
                )
            elif name == "LB":
                render_icon("LB", "LB", generated_icon=generated_label_icon("LB"))
            elif name in {"0", "1", "2", "3", "4", "5", "6", "9", "X", "１"}:
                label = "1" if name == "１" else name
                render_icon(label, label, generated_icon=generated_label_icon(label))
            else:
                render_word(name)

        def emit(text_to_emit: str) -> None:
            nonlocal cursor_x, cursor_y
            for piece in re.split(r"(\s+|《[^》]+》)", text_to_emit):
                if not piece:
                    continue
                if piece.isspace():
                    if piece == "\n":
                        newline()
                    else:
                        cursor_x += space_width
                    continue
                if piece.startswith("《") and piece.endswith("》"):
                    render_printed_token(piece)
                else:
                    render_word(piece)

        # Printed markup. `[[i]]`, `[[b]]`, `[[s]]`, `[[ex]]` are not printed
        # as raw markup; inner text is rendered. `[[br]]` breaks lines and
        # `[[/]]` closes a printed span. Printed `《S》`, `《C》`, `《ダル》`
        # and other `《...》` icons are handled separately above.
        clean = printed.replace("[[br]]", "\n")
        clean = re.sub(r"\[\[(?:i|b)\]\]", "", clean)
        clean = re.sub(r"\[\[s\]\](.*?)\[\[/\]\]", r"\1", clean, flags=re.DOTALL)
        has_ex_burst_tag = bool(re.search(r"\[\[ex\]\]", printed, re.I))
        has_ex_burst_icon = bool(re.search(r"《EX-BURST》", printed, re.I))
        clean = re.sub(
            r"\[\[ex\]\](.*?)\[\[/\]\]",
            r"《EX-BURST》 \1",
            clean,
            flags=re.DOTALL | re.I,
        )
        if not has_ex_burst_tag and not has_ex_burst_icon:
            clean = re.sub(
                r"\bEX BURST\b",
                r"《EX-BURST》EX BURST",
                clean,
                count=1,
                flags=re.I,
            )
        clean = clean.replace("[[/]]", "")
        clean = clean.replace("[[s]]", "").replace("[[ex]]", "")
        clean = clean.replace("[[i]]", "").replace("[[b]]", "")

        for line_index, line in enumerate(clean.split("\n")):
            if line_index:
                newline()
            emit(line)

        return max(0, cursor_y - y + line_height)

    def render_card_cost_icons(self, card, x: int, y: int, card_height: int) -> int:
        """Overlay printed cost + element icons; return badge width.

        FFTCG printed costs include total printed cost + printed element
        icons; the badge shows printed numeric cost + printed elements.
        Icons are optional at runtime, with element-letter/text fallbacks.
        """
        pygame_screen = self.screen
        icon_size = max(10, card_height // 6)
        number_size = max(12, card_height // 5)
        padding = 3
        font = self.get_font(os.path.join("font", "Minecraft.ttf"), number_size)
        cost = max(0, int(getattr(card, "cost", 0) or 0))
        number = font.render(str(cost), True, (245, 220, 150))
        elements = [str(element) for element in getattr(card, "elements", ()) or ()]
        icon_count = len(elements)
        icon_gap = 2
        badge_height = max(icon_size, number.get_height()) + padding * 2
        badge_width = (
            number.get_width()
            + padding * 3
            + (icon_count * icon_size + max(0, icon_count - 1) * icon_gap)
        )
        rect = pygame.Rect(x, y, badge_width, badge_height)
        pygame.draw.rect(pygame_screen, (10, 35, 28), rect, border_radius=4)
        pygame.draw.rect(pygame_screen, (214, 177, 92), rect, 1, border_radius=4)
        pygame_screen.blit(
            number,
            (
                x + padding,
                y + (badge_height - number.get_height()) // 2,
            ),
        )
        icon_x = x + number.get_width() + padding * 2
        icon_y = y + (badge_height - icon_size) // 2
        fallback_font = self.get_font(
            os.path.join("font", "Minecraft.ttf"), max(10, icon_size - 4)
        )
        for element in elements:
            icon = self.get_scaled_markup_icon(element, icon_size)
            if icon is not None:
                pygame_screen.blit(icon, (icon_x, icon_y))
            else:
                fallback = fallback_font.render(element[:1], True, (245, 220, 150))
                pygame_screen.blit(
                    fallback,
                    (
                        icon_x + (icon_size - fallback.get_width()) // 2,
                        icon_y + (icon_size - fallback.get_height()) // 2,
                    ),
                )
            icon_x += icon_size + icon_gap
        return badge_width

    @cache
    def get_scaled_card_image(self, card_code: str, height: int) -> pygame.Surface:
        """Cache the display-sized card surface used by engine board rows."""
        img = self.get_card_image(card_code)
        ratio = height / img.get_height()
        return pygame.transform.smoothscale(
            img, (max(1, int(img.get_width() * ratio)), height)
        )

    def _row_y(self, i: int, distance: int, height: int) -> int:
        """Y of a row's top, measured ``distance`` from the outer edge."""
        if i == 0:  # bottom player
            return self.screen_height - distance - height
        return distance

    def render_game(self, state, power_of=None) -> None:
        """Render a ``GameState`` from the basic engine.

        ``power_of`` (normally ``Game.power_of``) supplies each Forward's
        current power including continuous field bonuses; without it the
        stored printed power + temporary bonus is shown.
        """
        bg_color = (7, 99, 36)
        white = (255, 255, 255)
        self.screen.fill(bg_color)
        pygame.draw.line(
            self.screen,
            white,
            (0, self.screen_height // 2),
            (self.screen_width, self.screen_height // 2),
        )

        for i, player in enumerate(state.players):
            self.render_engine_player(i, player, state, power_of)

        header = f"Turn {state.turn} - {state.phase.value}"
        if state.step is not None:
            header += f" - {state.step.value}"
        priority = getattr(state, "response_player", None)
        if priority is not None and state.winner is None:
            header += f" - priority: {state.players[priority].name}"
        stack = getattr(state, "stack", None)
        if stack:
            header += f" - stack {len(stack)}"
        if state.winner is not None:
            header += f" - {state.players[state.winner].name} wins"
        elif state.draw:
            header += " - Draw"
        header_box = pygame.Rect(0, self.screen_height // 2 - 20, self.screen_width, 40)
        pygame.draw.rect(self.screen, (10, 35, 28), header_box)
        self.blit_text(header, 16, header_box.y + 8, size=22, color=(245, 220, 150))

    def render_engine_player(self, i: int, player, state, power_of=None) -> None:
        marker = "  <- turn" if state.turn_player == i else ""
        self.blit_text(
            f"Player {i + 1} - {player.name}{marker}",
            20,
            self._row_y(i, 6, 30),
            size=28,
        )

        # Hand
        y = self._row_y(i, 42, 84)
        x = 20
        for card in player.hand:
            x += 36
            card_x = x
            self.blit_card(card.code, card_x, y, 84)
            self.render_card_cost_icons(card, card_x + 2, y + 2, 84)

        # Field
        rows = (
            ("Backups", player.backups, 54),
            ("Forwards", player.forwards, 90),
            ("Monsters", player.monsters, 60),
        )
        distance = 140
        for label, permanents, height in rows:
            y = self._row_y(i, distance, height)
            self.blit_text(label, 10, y + height // 3, size=18, color=(200, 200, 200))
            x = 120
            for permanent in permanents:
                card_x = x
                width = self.blit_card(permanent.card.code, card_x, y, height)
                self.render_card_cost_icons(permanent.card, card_x + 2, y + 2, height)
                if permanent.card.is_forward:
                    # Number only: a "POWER" prefix overflowed the card width
                    # and pushed the value under the next card.
                    power = (
                        power_of(permanent) if power_of is not None else permanent.power
                    )
                    self.blit_text(f"{power:,}", x + 4, y + height - 20, 14)
                    if permanent.damage:
                        self.blit_text(
                            f"DMG {permanent.damage:,}",
                            x + 4,
                            y + height - 38,
                            13,
                            (255, 120, 120),
                        )
                if permanent.dull:
                    shade = pygame.Surface((width, height), pygame.SRCALPHA)
                    shade.fill((22, 24, 30, 145))
                    self.screen.blit(shade, (x, y))
                    self.blit_text("DULL", x + 4, y + 2, 14, (255, 220, 120))
                else:
                    pygame.draw.rect(
                        self.screen, (110, 225, 155), (x, y, width, height), 2
                    )
                    self.blit_text("ACTIVE", x + 4, y + 2, 12, (180, 255, 200))
                if permanent.is_backup:
                    self.blit_text("CP 1", x + 4, y + height - 18, 13, (255, 240, 135))
                x += width + 6
            distance += height + 14

        # Damage zone, deck and break zone near the center line
        y = self._row_y(i, distance + 6, 60)
        x = 20
        for card in player.damage_zone:
            x += 24
            self.blit_card(card.code, x, y, 54)
        self.blit_text(f"Damage ({player.damage})", x + 60, y + 18, size=20)

        deck_x = self.screen_width - 300
        if player.deck:
            self.blit_card(player.deck[0].code, deck_x, y, 54)
        self.blit_text(f"Deck ({len(player.deck)})", deck_x, y + 58, size=18)

        break_x = self.screen_width - 160
        if player.break_zone:
            self.blit_card(player.break_zone[-1].code, break_x, y, 54)
        self.blit_text(f"Break ({len(player.break_zone)})", break_x, y + 58, size=18)


# Backwards-compatible name used by the legacy PettingZoo/rlcard env.
FFTCG1v1Render = FFTCGRender
