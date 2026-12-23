import functools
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

from .engine.metrics import (
    DEFAULT_DAMAGE_TO_LOSE,
    DEFAULT_MAX_BACKUPS,
    SeatMetrics,
    ex_burst_text,
    seat_metrics,
    turn_header,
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


# ----------------------------------------------------------------------
# Applied-effect rows (issue #69)
# ----------------------------------------------------------------------
HIDDEN_SOURCE = "Hidden source"


def format_applied_effect(effect, source_visible: bool = True) -> str:
    """One human-readable row for an ``AppliedEffect``-like record.

    e.g. ``+1000 Power — Lebreau (1-030R) · Always (while Lebreau is in
    play)``. Amounts, kinds and durations come from the record (the engine's
    ``Game.applied_effects``); nothing is recomputed here. A source the
    viewer may not see is replaced by a generic label everywhere (including
    the continuous duration, which names the source).
    """
    kind = getattr(effect, "kind", "other")
    amount = getattr(effect, "amount", None)
    value = getattr(effect, "value", None)
    if kind == "power":
        what = f"{amount:+d} Power"
    elif kind == "override":
        what = f"Power set to {amount}"
    elif kind == "element":
        what = f"Element becomes {value}"
    else:  # keyword / other
        what = str(value)
    basis = getattr(effect, "basis", None)
    if basis:
        what += f" ({basis})"

    duration = effect.duration_label
    if getattr(effect, "source_name", None) is None:
        return f"{what} · {duration}"
    if not source_visible:
        if getattr(effect, "duration", None) == "continuous":
            duration = "Always (while its source is in play)"
        return f"{what} — {HIDDEN_SOURCE} · {duration}"
    return f"{what} — {effect.source_label} · {duration}"


def applied_effect_lines(
    effects,
    printed_power: int | None = None,
    current_power: int | None = None,
    source_visible=None,
) -> tuple[list[str], list[str]]:
    """``(summary, rows)`` text for an applied-effects section.

    ``summary`` explains power when any power effect applies: printed power
    (or the override) plus the listed amounts equals ``current_power``.
    ``rows`` holds one :func:`format_applied_effect` line per effect.
    ``source_visible(effect)`` decides whether a source may be named.
    """
    effects = list(effects or ())
    visible = source_visible or (lambda _effect: True)
    rows = [format_applied_effect(effect, visible(effect)) for effect in effects]
    summary: list[str] = []
    override = next((e for e in effects if e.kind == "override"), None)
    bonus = sum(e.amount for e in effects if e.kind == "power")
    has_power = override is not None or any(e.kind == "power" for e in effects)
    if has_power and (printed_power is not None or override is not None):
        if override is not None:
            base, label = override.amount, "set"
        else:
            base, label = printed_power, "printed"
        total = current_power if current_power is not None else base + bonus
        summary.append(f"Power {base} {label} {bonus:+d} = {total}")
    return summary, rows


# ----------------------------------------------------------------------
# Visibility policy (issue #19), FFTCG Comprehensive Rules ver.3.3
# ----------------------------------------------------------------------
# One shared policy for every rendering surface (board, hover, effect rows,
# UI log). Zone names match ``PlayerState`` attributes.
#
# * CR 7.6.1: Main Deck and Hand are hidden Zones, even when every card in
#   them has been revealed. CR 7.9.2: nobody sees Main Deck cards.
#   CR 7.11.2: only the owner sees their own Hand.
# * CR 7.6.2: public Zones show every card except face-down ones:
#   Field (7.7.2), Damage Zone (7.8.3), Break Zone (7.10.2), Stack (7.12.2)
#   and Removed from Play (7.13.2; face-down removed cards carry no card
#   information, 7.13.3).
# * LB Decks (7.14) are not modelled by the engine, so they are absent.
# * Reveal modes (per viewer):
#   - "forget" (default): hidden-Zone cards are never shown after the
#     effect that revealed them; the rules do not require remembering them.
#   - "persist": Hand cards the viewer legally saw (engine
#     ``Game.reveal_cards``: look at a hand, a searched card revealed under
#     CR 15.1.1.8.1) stay shown to that viewer only, while each card stays in
#     that Hand (CR 7.4: a card that moves is a new card). Knowledge is per
#     card instance, not per slot. The Main Deck stays hidden even if known.
#   - "all": everything, debug/hotseat/spectator only (leaks private info).
#   The boolean ``reveal_all`` maps True -> "all", False -> "forget".
# Face-down cards never show identity in forget/persist. Unknown zones fail
# closed (hidden).
PUBLIC_ZONES = frozenset(
    {
        "backups",
        "forwards",
        "monsters",
        "damage_zone",
        "break_zone",
        "stack",
        "removed_from_game",
    }
)
HIDDEN_ZONES = frozenset({"hand", "deck"})
REVEAL_MODES = ("forget", "persist", "all")
DEFAULT_REVEAL_MODE = "forget"


def resolve_reveal_mode(reveal_all=None, reveal_mode=None) -> str:
    """One reveal mode from the boolean and/or mode arguments.

    ``reveal_all=True`` means "all" and ``False`` means "forget"; a
    ``reveal_mode`` must be one of ``REVEAL_MODES``. Neither given yields
    the default ("forget"); conflicting values raise ``ValueError``.
    """
    if reveal_all is not None and not isinstance(reveal_all, bool):
        raise ValueError(f"reveal_all must be a bool, got {reveal_all!r}")
    if reveal_mode is not None and reveal_mode not in REVEAL_MODES:
        raise ValueError(
            f"reveal_mode must be one of {REVEAL_MODES}, got {reveal_mode!r}"
        )
    from_bool = None if reveal_all is None else ("all" if reveal_all else "forget")
    if from_bool and reveal_mode and (reveal_mode == "all") != reveal_all:
        raise ValueError(
            f"reveal_all={reveal_all!r} conflicts with reveal_mode={reveal_mode!r}"
        )
    return reveal_mode or from_bool or DEFAULT_REVEAL_MODE


def known_card_ids(player, zone: str, viewer) -> frozenset[int]:
    """Ids of ``player``'s ``zone`` cards that ``viewer`` knows (persist).

    Reads the engine's per-viewer knowledge (``HiddenZone.known_to``); any
    other zone or container knows nothing.
    """
    known_to = getattr(getattr(player, zone, None), "known_to", None)
    return known_to(viewer) if known_to is not None else frozenset()


def validate_viewer(viewer, player_count: int = 2) -> int:
    """Return ``viewer`` as a seat index, or raise ``ValueError``."""
    if isinstance(viewer, bool) or not isinstance(viewer, int):
        raise ValueError(f"viewer must be a seat index, got {viewer!r}")
    if not 0 <= viewer < player_count:
        raise ValueError(f"viewer must be in range(0, {player_count}), got {viewer}")
    return viewer


def card_visible(
    owner: int,
    zone: str,
    *,
    reveal_all: bool | None = None,
    viewer: int | None,
    card=None,
    reveal_mode: str | None = None,
    known=frozenset(),
) -> bool:
    """Whether ``viewer`` may see the identity of a card in ``owner``'s ``zone``.

    Mode "all" (``reveal_all=True``) shows everything (debug/hotseat only:
    it leaks private information). Otherwise public Zones show face-up
    cards, a Hand is shown to its owner, and every other zone (Main Deck,
    unknown) is hidden. In "persist" mode a Hand card whose id is in
    ``known`` (the viewer's knowledge, see :func:`known_card_ids`) is shown
    too, unless it is face down.
    """
    mode = resolve_reveal_mode(reveal_all, reveal_mode)
    if mode == "all":
        return True
    face_down = getattr(card, "face_down", False)
    if zone in PUBLIC_ZONES:
        return not face_down  # CR 7.6.2, 7.13.3
    if zone == "hand":
        if viewer == owner:
            return True  # CR 7.11.2
        return (
            mode == "persist"
            and card is not None
            and not face_down
            and id(card) in known
        )
    return False  # CR 7.9.2 Main Deck; unknown zones fail closed


# Game-log phrases whose wording depends on hidden information: whether a
# Main Deck held a matching card (CR 15.1.1.8.2 allows choosing not to find)
# or whether a Hand held a playable card. Every other engine log entry names
# only cards that are revealed (searched, CR 15.1.1.8.1), played, or moved
# to or from a public Zone, so it stays visible.
_HIDDEN_LOG_PHRASES = (
    (re.compile(r"(chooses not to find|finds no matching card)$"), "finds no card"),
    (
        re.compile(r": (?:no legal card to play from hand|.+ chooses not to play)$"),
        ": plays no card from hand",
    ),
)


def visible_log_entries(
    entries, *, reveal_all: bool | None = None, reveal_mode: str | None = None
) -> list[str]:
    """Game-log entries safe to show in "forget" or "persist" mode.

    The same text is produced for every viewer, so it is also safe for a
    spectator: the engine log never names a card that only one seat saw
    (``Game.look_at_hand`` logs the look, not the cards). Mode "all" returns
    the entries unchanged.
    """
    entries = [str(entry) for entry in entries]
    if resolve_reveal_mode(reveal_all, reveal_mode) == "all":
        return entries
    safe = []
    for entry in entries:
        for pattern, replacement in _HIDDEN_LOG_PHRASES:
            entry = pattern.sub(replacement, entry)
        safe.append(entry)
    return safe


BG_COLOR = (7, 99, 36)
# The side whose turn it is gets a slightly brighter mat (visual only).
ACTIVE_SIDE_COLOR = (13, 118, 48)
GOLD = (255, 214, 102)
RED = (255, 120, 100)

HAND_X = 56  # first Hand card (after the zone label)
HAND_CARD_HEIGHT = 84
MIN_HAND_STEP = 8
HAND_OVERLAP = 12  # pixels of each Hand card the next one covers


class FFTCGRender:
    """Pygame renderer for FFTCG game states.

    Consumes a small read-only view (``GameStateView``) rather than importing
    any engine or environment internals. Cached surfaces are treated as
    immutable: callers always receive scaled copies.

    Visibility (issue #19): ``reveal_mode`` is "forget" (default),
    "persist" or "all", drawn for ``viewer`` (default seat 0, "Player 1",
    drawn at the bottom); see :func:`card_visible`. Forget draws only what
    seat ``i`` may see under CR ver.3.3; hidden cards become a generic card
    back that carries no card information. Persist also draws Hand cards
    the viewer legally saw while they stay in that Hand. "all" (the
    explicit opt-in) draws every card, including both hands and the Main
    Deck top; it is for debugging/hotseat only and leaks private
    information. The boolean ``reveal_all`` maps True -> "all" and False ->
    "forget".
    """

    def __init__(
        self,
        screen_height: int,
        render_mode: str,
        reveal_all: bool | None = None,
        viewer: int | None = 0,
        *,
        reveal_mode: str | None = None,
    ) -> None:
        self.screen_height = screen_height
        self.render_mode = render_mode
        # Hover inspection (issue #20). ``card_hit_rects`` holds one
        # ``(pygame.Rect, card)`` per card drawn with its identity visible to
        # the viewer, in draw (z) order; it is rebuilt by every
        # ``render_game`` so removed cards never keep a stale rect.
        self.card_hit_rects: list[tuple[pygame.Rect, Any]] = []
        # Field permanents behind recorded hit rects (index into
        # ``card_hit_rects``), so hover can list their applied effects.
        self.card_hit_permanents: dict[int, Any] = {}
        # Providers from the latest ``render_game`` (issue #69).
        self._power_of = None
        self._applied_effects = None
        self._state = None
        # Applied-effect rows shown before collapsing into "+N more".
        self.max_effect_rows = 8
        self.last_effect_lines: list[str] = []
        # Optional visual-effects director (``engine.fx.FxDirector``); None
        # draws the plain board exactly as before. Visual only.
        self.fx = None
        # Base (un-moved) rects of the field permanents / zone anchor points
        # from the latest ``render_game``, keyed by ``id(permanent)`` and
        # ``(name, seat)``; the director reads them to place effects.
        self.permanent_rects: dict[int, pygame.Rect] = {}
        self.anchors: dict[tuple[str, int], tuple[int, int]] = {}
        # Cards drawn after the rest of the board (lifted / moving ones).
        self._deferred: list = []
        self._lift_rect: pygame.Rect | None = None
        # Rule limits shown on the table (damage to lose, Backup slots); the
        # engine wrapper points ``rules`` at the game's ``GameRules`` so the
        # numbers follow it. Defaults are the CR v3.3 values.
        self.rules: Any = None
        # Pixels at the right of the centre bar kept free for another widget
        # (the interactive UI's phase tracker); the header text shrinks to fit.
        self.header_reserve = 0
        self.last_metrics: list[SeatMetrics] = []
        self.hover_preview = True
        self.preview_height: int | None = None
        self.last_preview_rect: pygame.Rect | None = None
        # Visibility (issue #19). "forget" (default) draws only what
        # ``viewer`` may see; "persist" adds Hand cards the viewer saw;
        # "all" (explicit opt-in) draws both hands and the deck top. The
        # deck is never recorded for hover in any mode. Checked again by
        # every ``render_game``.
        self.reveal_mode = DEFAULT_REVEAL_MODE
        self.viewer: int | None = 0
        self.set_visibility(reveal_all, viewer, reveal_mode=reveal_mode)
        # Fonts are needed for placeholders and labels; this does not
        # create a display, so rgb_array stays headless.
        pygame.font.init()

    def __repr__(self) -> str:
        return (
            f"<FFTCGRender (size: {self.screen_height}x{self.screen_width}, "
            f"render_mode: {self.render_mode})>"
        )

    @property
    def reveal_all(self) -> bool:
        """Whether the mode is "all" (setting True/False picks "all"/"forget")."""
        return self.reveal_mode == "all"

    @reveal_all.setter
    def reveal_all(self, value: bool) -> None:
        self.reveal_mode = resolve_reveal_mode(bool(value))

    def set_visibility(
        self,
        reveal_all: bool | None = None,
        viewer: int | None = 0,
        *,
        reveal_mode: str | None = None,
    ):
        """Select the reveal mode for ``viewer`` (validated unless "all")."""
        mode = resolve_reveal_mode(reveal_all, reveal_mode)
        if mode != "all" or viewer is not None:
            viewer = validate_viewer(viewer, len(self.possible_agents))
        self.reveal_mode = mode
        self.viewer = viewer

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

    @cached_property
    def full_card_image_dir(self) -> str:
        return os.path.join(os.path.dirname(__file__), "..", "..", "data", "img")

    @cache
    def get_full_card_source(self, card_code: str) -> pygame.Surface | None:
        """Load and cache the full-resolution artwork, or ``None`` if absent.

        The returned surface is shared and must be treated as immutable.
        """
        card_path = os.path.join(self.full_card_image_dir, f"{card_code}_eg.jpg")
        if os.path.exists(card_path):
            try:
                return get_image(card_path)
            except (FileNotFoundError, OSError, pygame.error):
                pass
        return None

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

    @property
    def card_back_path(self) -> str:
        return os.path.join(
            os.path.dirname(__file__), "assets", "card_back", "card-back.jpg"
        )

    @cache
    def get_card_back_source(self) -> pygame.Surface | None:
        """Load the bundled card back artwork once; ``None`` if unavailable.

        Takes no card identity. The returned surface is shared and immutable.
        """
        if not os.path.exists(self.card_back_path):
            return None
        try:
            return pygame.image.load(self.card_back_path)
        except (OSError, pygame.error):
            return None

    @cache
    def get_card_back(self, height: int) -> pygame.Surface:
        """Generic card back for hidden cards, ``height`` pixels tall.

        Cached by height only. Uses the bundled artwork (center-cropped to
        the board card aspect, then smooth-scaled) or, if it cannot be
        loaded, a generated text-free back. Either way it carries no card
        code, name, type, cost, power, element or artwork. The width matches
        a board card of the same height. Shared: copy before drawing.
        """
        height = max(1, int(height))
        width = max(1, int(height * 142 / 197))
        source = self.get_card_back_source()
        if source is not None:
            try:
                return self._scale_card_back(source, width, height)
            except (ValueError, pygame.error):
                pass
        return self._generated_card_back(width, height)

    @staticmethod
    def _scale_card_back(
        source: pygame.Surface, width: int, height: int
    ) -> pygame.Surface:
        """Center-crop ``source`` to the target aspect, then scale (no distortion)."""
        sw, sh = source.get_size()
        if sw * height > sh * width:  # source wider than target
            cw, ch = max(1, sh * width // height), sh
        else:
            cw, ch = sw, max(1, sw * height // width)
        crop = source.subsurface(((sw - cw) // 2, (sh - ch) // 2, cw, ch))
        return pygame.transform.smoothscale(crop, (width, height))

    @staticmethod
    def _generated_card_back(width: int, height: int) -> pygame.Surface:
        """Text-free generated back, used when the artwork is unavailable."""
        surface = pygame.Surface((width, height))
        surface.fill((28, 36, 72))
        inset = max(1, height // 14)
        pygame.draw.rect(surface, (214, 177, 92), surface.get_rect(), max(1, inset))
        inner = surface.get_rect().inflate(-4 * inset, -4 * inset)
        if inner.width > 0 and inner.height > 0:
            pygame.draw.rect(surface, (60, 74, 128), inner, max(1, inset // 2))
            cx, cy = surface.get_rect().center
            rx, ry = max(1, inner.width // 3), max(1, inner.height // 4)
            pygame.draw.polygon(
                surface,
                (150, 190, 235),
                [(cx, cy - ry), (cx + rx, cy), (cx, cy + ry), (cx - rx, cy)],
            )
        return surface

    def blit_card_back(self, x: int, y: int, height: int) -> int:
        """Draw a hidden card (never recorded for hover); return its width."""
        image = self.get_card_back(height)
        self.screen.blit(image, (x, y))
        return image.get_width()

    @cache
    def get_placeholder_image(
        self, card_code: str, height: int = 250
    ) -> pygame.Surface:
        """Draw a placeholder natively at ``height`` (179:250 aspect).

        It prints ``card_code``, so it is only for visible cards; hidden
        cards use :meth:`get_card_back`.
        """
        unit = height / 250
        surface = pygame.Surface((max(1, int(179 * unit)), height))
        surface.fill((55, 55, 70))
        pygame.draw.rect(
            surface, (220, 220, 230), surface.get_rect(), max(1, int(4 * unit))
        )
        font = self.get_font(
            os.path.join("font", "Minecraft.ttf"), max(8, int(32 * unit))
        )
        text = font.render(card_code, True, (235, 235, 240))
        surface.blit(
            text, text.get_rect(center=(surface.get_width() // 2, int(60 * unit)))
        )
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

    def blit_card(
        self,
        card_code: str,
        x: int,
        y: int,
        height: int,
        card=None,
        permanent=None,
        hit_rect: pygame.Rect | None = None,
    ) -> int:
        """Draw a card image scaled to ``height``; return its width.

        Pass ``card`` (only for a card whose identity the viewer may see) to
        record its hit rectangle for hover inspection, and ``permanent`` for
        a field card so hover can list its applied effects.
        """
        return self.blit_card_rect(
            card_code, x, y, height, card, permanent, hit_rect
        ).width

    def blit_card_rect(
        self,
        card_code: str,
        x: int,
        y: int,
        height: int,
        card=None,
        permanent=None,
        hit_rect: pygame.Rect | None = None,
    ) -> pygame.Rect:
        """Draw a card image scaled to ``height``; return its screen rect.

        The rect is taken from the actual rendered image size. When ``card``
        is given, ``(rect, card)`` is appended to ``card_hit_rects``.
        ``hit_rect`` overrides the recorded rect: a lifted or moving card is
        still hit-tested at its resting position, so the hover target never
        shifts under the pointer.
        """
        img = self.get_scaled_card_image(card_code, height)
        self.screen.blit(img, (x, y))
        rect = img.get_rect(topleft=(x, y))
        if card is not None:
            if permanent is not None:
                self.card_hit_permanents[len(self.card_hit_rects)] = permanent
            self.card_hit_rects.append((rect if hit_rect is None else hit_rect, card))
        return rect

    # ------------------------------------------------------------------
    # Hover inspection (issue #20)
    # ------------------------------------------------------------------
    PUBLIC_HOVER_ZONES = PUBLIC_ZONES

    def card_identity_visible(self, player_index: int, zone: str, card=None) -> bool:
        """Whether a card in ``zone`` of ``player_index`` is drawn face up.

        Applies the shared :func:`card_visible` policy for the current
        ``reveal_mode`` / ``viewer``; persist reads the viewer's knowledge
        from the rendered state.
        """
        known = frozenset()
        if self.reveal_mode == "persist" and zone in HIDDEN_ZONES:
            players = getattr(self._state, "players", None) or ()
            if 0 <= player_index < len(players):
                known = known_card_ids(players[player_index], zone, self.viewer)
        return card_visible(
            player_index,
            zone,
            viewer=self.viewer,
            card=card,
            reveal_mode=self.reveal_mode,
            known=known,
        )

    def hover_identity_visible(self, player_index: int, zone: str, card=None) -> bool:
        """Whether cards in ``zone`` of ``player_index`` may be inspected.

        Face-up cards in public zones are always inspectable. Hands are
        inspectable in mode "all", for the viewer's own hand, or (persist)
        for cards the viewer knows. The deck
        never records an identity (even in mode "all"), so hover cannot
        leak it.
        """
        if zone not in PUBLIC_ZONES and zone != "hand":
            return False
        return self.card_identity_visible(player_index, zone, card)

    def clear_hover(self) -> None:
        """Forget all recorded hit rects and the last preview rect."""
        self.card_hit_rects = []
        self.card_hit_permanents = {}
        self.last_preview_rect = None
        self.last_effect_lines = []

    def resize(self, screen_height: int) -> None:
        """Change the screen size; drops cached geometry and hit rects."""
        self.screen_height = screen_height
        for name in ("screen", "screen_width", "tile_size"):
            self.__dict__.pop(name, None)
        # Scaled images depend on ``tile_size``.
        type(self).get_scaled_card_image.cache_clear()
        self.clear_hover()

    def card_at(self, pos) -> Any:
        """Return the topmost recorded card under ``pos`` (or ``None``)."""
        if pos is None:
            return None
        for rect, card in reversed(self.card_hit_rects):
            if rect.collidepoint(pos):
                return card
        return None

    def permanent_at(self, pos) -> Any:
        """Field permanent behind the topmost recorded card under ``pos``."""
        if pos is None:
            return None
        for index in range(len(self.card_hit_rects) - 1, -1, -1):
            if self.card_hit_rects[index][0].collidepoint(pos):
                return self.card_hit_permanents.get(index)
        return None

    def effect_source_visible(self, effect) -> bool:
        """Whether the viewer may see ``effect``'s source card (issue #19).

        A source is nameable only while its card object sits in a zone
        ``hover_identity_visible`` allows (field, Damage/Break Zone, face-up
        Removed from Play, or a visible hand). Anything else (deck, an unseen
        hand, unknown) yields a generic row.
        """
        card = getattr(effect, "source_card", None)
        if card is None:
            return getattr(effect, "source_name", None) is None
        players = getattr(self._state, "players", None) or ()
        for index, player in enumerate(players):
            for zone in ("forwards", "backups", "monsters"):
                if any(p.card is card for p in getattr(player, zone, ())):
                    return self.hover_identity_visible(index, zone)
            for zone in ("damage_zone", "break_zone", "removed_from_game", "hand"):
                if any(c is card for c in getattr(player, zone, ())):
                    return self.hover_identity_visible(index, zone, card)
        return False

    def effect_lines_for(self, permanent) -> tuple[list[str], list[str]]:
        """``(summary, rows)`` for ``permanent`` from the engine providers."""
        if permanent is None or self._applied_effects is None:
            return [], []
        effects = self._applied_effects(permanent)
        if not effects:
            return [], []
        current = self._power_of(permanent) if self._power_of is not None else None
        return applied_effect_lines(
            effects,
            printed_power=permanent.card.power,
            current_power=current,
            source_visible=self.effect_source_visible,
        )

    def default_preview_height(self) -> int:
        """Preview image height: ``preview_height`` or ~45% of the screen.

        Clamped so the overlay (image + 10px padding) fits inside a 12px
        screen margin.
        """
        margin, pad = 12, 10
        height = self.preview_height or max(180, int(self.screen_height * 0.45))
        return max(1, min(height, self.screen_height - 2 * (margin + pad)))

    def render_hover_preview_at(self, pos) -> pygame.Rect | None:
        """Draw the hover preview for the card under ``pos``, if any."""
        self.last_preview_rect = None
        if not self.hover_preview:
            return None
        card = self.card_at(pos)
        if card is None:
            return None
        return self.render_hover_preview(card, pos)

    def render_hover_preview(self, card, pos=None, permanent=None) -> pygame.Rect:
        """Draw an enlarged, aspect-preserving preview of ``card``.

        ``card`` must come from ``card_hit_rects`` (i.e. it was drawn with
        its identity visible). The overlay is clamped to the screen and
        placed beside the cursor where possible. Returns the overlay rect.

        For a field permanent (``permanent``, or the one recorded under
        ``pos``) an "Effects applied" section lists its applied effects
        below the image; it is omitted when there are none.
        """
        screen = self.screen
        screen_rect = screen.get_rect()
        margin, pad = 12, 10
        if permanent is None and pos is not None:
            permanent = self.permanent_at(pos)
            if permanent is not None and permanent.card is not card:
                permanent = None
        summary, rows = self.effect_lines_for(permanent)
        line_h = 18
        bounds_h = screen_rect.height - 2 * margin
        height = self.default_preview_height()
        if rows:
            # Keep room below the image for the header, summary and a few
            # rows; shrink the image rather than overflow the screen.
            wanted = (1 + len(summary) + min(len(rows), 4)) * line_h + pad
            height = max(60, min(height, bounds_h - 2 * pad - wanted))
        # Copy: the cached scaled surface is shared and must stay immutable.
        image = self.get_scaled_card_image(card.code, height).copy()
        max_image_width = screen_rect.width - 2 * margin - 2 * pad
        if image.get_width() > max_image_width:
            ratio = max_image_width / image.get_width()
            image = pygame.transform.smoothscale(
                image,
                (max(1, max_image_width), max(1, int(image.get_height() * ratio))),
            )
        image_w, image_h = image.get_size()

        info_w = min(380, screen_rect.width - 2 * margin - image_w - 3 * pad)
        show_info = info_w >= 160
        overlay_w = image_w + 2 * pad + ((info_w + pad) if show_info else 0)
        overlay_h = image_h + 2 * pad
        effect_lines: list[str] = []
        if rows:
            room = max(0, bounds_h - overlay_h - pad) // line_h - 1 - len(summary)
            fit = max(1, min(self.max_effect_rows, room))
            if len(rows) > fit:
                hidden = len(rows) - (fit - 1)
                rows = rows[: fit - 1] + [f"+{hidden} more"]
            effect_lines = summary + rows
            overlay_h += (1 + len(effect_lines)) * line_h + pad
        overlay = pygame.Rect(0, 0, overlay_w, overlay_h)

        bounds = screen_rect.inflate(-2 * margin, -2 * margin)
        if pos is None:
            overlay.center = screen_rect.center
        else:
            px, py = pos
            overlay.centery = py
            overlay.left = px + 24
            if overlay.right > bounds.right:
                overlay.right = px - 24
        fits = overlay.w <= bounds.w and overlay.h <= bounds.h
        overlay.clamp_ip(bounds if fits else screen_rect)
        if pos is not None and overlay.collidepoint(pos):
            # Clamping pushed the overlay onto the cursor: try above/below.
            above = overlay.copy()
            above.bottom = pos[1] - 24
            below = overlay.copy()
            below.top = pos[1] + 24
            for candidate in (above, below):
                if screen_rect.contains(candidate):
                    overlay = candidate
                    break

        panel = pygame.Surface(overlay.size, pygame.SRCALPHA)
        panel.fill((8, 14, 20, 238))
        screen.blit(panel, overlay.topleft)
        pygame.draw.rect(screen, (214, 177, 92), overlay, 2, border_radius=6)
        image_pos = (overlay.x + pad, overlay.y + pad)
        screen.blit(image, image_pos)
        pygame.draw.rect(
            screen, (245, 220, 150), pygame.Rect(image_pos, image.get_size()), 1
        )

        if show_info:
            info = pygame.Rect(
                overlay.x + image_w + 2 * pad, overlay.y + pad, info_w, image_h
            )
            previous_clip = screen.get_clip()
            screen.set_clip(info.clip(previous_clip))
            try:
                self._render_preview_info(card, info)
            finally:
                screen.set_clip(previous_clip)

        if effect_lines:
            section = pygame.Rect(
                overlay.x + pad,
                overlay.y + image_h + 2 * pad,
                overlay.w - 2 * pad,
                overlay.h - image_h - 3 * pad,
            )
            previous_clip = screen.get_clip()
            screen.set_clip(section.clip(previous_clip))
            try:
                self._render_effect_lines(effect_lines, len(summary), section)
            finally:
                screen.set_clip(previous_clip)

        self.last_effect_lines = effect_lines
        self.last_preview_rect = overlay
        return overlay

    def _render_effect_lines(
        self, lines: list[str], summary_count: int, rect: pygame.Rect
    ) -> None:
        """Draw the "Effects applied" header, power summary and rows.

        Uses pygame's default font: the board font lacks the em dash and
        middle dot separators. Lines are ellipsised to the section width.
        """
        gold, light = (245, 220, 150), (225, 225, 230)
        up, down = (150, 235, 160), (255, 140, 140)
        header_font = pygame.font.Font(None, 20)
        font = pygame.font.Font(None, 18)
        y = rect.y
        self.screen.blit(header_font.render("Effects applied", True, gold), (rect.x, y))
        y += 18
        for index, line in enumerate(lines):
            color = light
            if index >= summary_count and line[:1] in "+-" and " Power" in line:
                color = up if line.startswith("+") else down
            text = line
            if font.size(text)[0] > rect.width:
                while text and font.size(text + "…")[0] > rect.width:
                    text = text[:-1]
                text = text.rstrip() + "…"
            self.screen.blit(font.render(text, True, color), (rect.x, y))
            y += 18

    def _render_preview_info(self, card, rect: pygame.Rect) -> None:
        """Readable printed-card metadata beside the enlarged image."""
        gold, light = (245, 220, 150), (225, 225, 230)
        y = rect.y
        y += self.render_fftcg_markup(
            f"{getattr(card, 'name', '')}", rect.x, y, rect.width, 20, gold
        )
        elements = "/".join(getattr(card, "elements", ()) or ()) or "Colorless"
        lines = [
            str(getattr(card, "code", "")),
            f"{getattr(card, 'card_type', '')} - {elements}",
            f"Cost {getattr(card, 'cost', 0)}",
        ]
        if getattr(card, "card_type", "") == "Forward" or getattr(card, "power", 0):
            lines.append(f"Power {getattr(card, 'power', 0):,}")
        flags = [
            label
            for attr, label in (
                ("ex_burst", "EX Burst"),
                ("sability", "Special"),
                ("limit_break", "Limit Break"),
            )
            if getattr(card, attr, False)
        ]
        if flags:
            lines.append(" / ".join(flags))
        for line in lines:
            self.blit_text(line, rect.x, y, size=16, color=light)
            y += 20
        text = getattr(card, "text", "") or ""
        if text:
            y += 4
            self.render_fftcg_markup(text, rect.x, y, rect.width, 15, light)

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
    def get_inspection_card_image(self, card_code: str, height: int) -> pygame.Surface:
        """Cache an inspection-sized card surface scaled from the full artwork.

        For enlarged inspection (hover previews, the interactive detail
        panel) the image is always scaled directly from the full-resolution
        artwork (``data/img``) when it exists -- never upscaled from the
        board thumbnail -- whatever the display height. Without artwork the
        placeholder is drawn natively at ``height``; if only the thumbnail
        exists it is the best available source. The returned surface is
        shared and must be treated as immutable. Only call this for a card
        whose identity the viewer may see.
        """
        source = self.get_full_card_source(card_code)
        if source is None:
            thumb_path = os.path.join(self.card_image_dir, f"{card_code}_eg.jpg")
            if os.path.exists(thumb_path):
                source = self.get_card_source(card_code)
            else:
                return self.get_placeholder_image(card_code, height)
        ratio = height / source.get_height()
        return pygame.transform.smoothscale(
            source, (max(1, int(source.get_width() * ratio)), height)
        )

    @cache
    def get_scaled_card_image(self, card_code: str, height: int) -> pygame.Surface:
        """Cache the display-sized card surface used by engine board rows.

        The returned surface is shared: callers that draw on it must copy it.
        Heights above the board tile size (hover previews) are scaled
        directly from the full-resolution artwork (``data/img``), never from
        the board thumbnail; without artwork the placeholder is drawn at the
        preview size. If only the thumbnail exists it is the best available
        source.
        """
        if height > self.tile_size:
            return self.get_inspection_card_image(card_code, height)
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

    def render_game(
        self,
        state,
        power_of=None,
        hover_pos=None,
        applied_effects=None,
        *,
        reveal_all: bool | None = None,
        viewer: int | None = None,
        reveal_mode: str | None = None,
        lift_pos=None,
    ) -> None:
        """Render a ``GameState`` from the basic engine.

        ``power_of`` (normally ``Game.power_of``) supplies each Forward's
        current power including continuous field bonuses; without it the
        stored printed power + temporary bonus is shown.

        Every call rebuilds ``card_hit_rects``. When ``hover_pos`` is given
        and lands on an inspectable card, an enlarged preview is drawn last.
        Callers that draw further overlays should instead call
        ``render_hover_preview_at`` themselves after those overlays.

        ``applied_effects`` (normally ``Game.applied_effects``) lets the
        hover preview list each field permanent's applied effects; it never
        changes the board drawing itself.

        ``reveal_all`` / ``reveal_mode`` / ``viewer``, when given, switch the
        renderer's visibility (see :meth:`set_visibility`); an omitted one
        keeps its current value. Forget/persist raise ``ValueError`` for an
        invalid seat.

        With a visual-effects director attached (``self.fx``), the card under
        ``lift_pos`` (default ``hover_pos``) in the previous frame's hit
        rects is drawn lifted and enlarged, and moving cards are drawn on
        top. Hit rects always stay at the resting position.
        """
        if reveal_all is not None or reveal_mode is not None:
            self.set_visibility(
                reveal_all,
                self.viewer if viewer is None else viewer,
                reveal_mode=reveal_mode,
            )
        elif viewer is not None:
            self.set_visibility(viewer=viewer, reveal_mode=self.reveal_mode)
        if self.reveal_mode != "all":
            validate_viewer(self.viewer, len(state.players))
        self._lift_rect = None
        lift_pos = hover_pos if lift_pos is None else lift_pos
        if self.fx is not None and lift_pos is not None:
            for rect, _card in reversed(self.card_hit_rects):
                if rect.collidepoint(lift_pos):
                    self._lift_rect = rect
                    break
        self.clear_hover()
        self.permanent_rects = {}
        self.anchors = {}
        self._deferred = []
        self._state = state
        self._power_of = power_of
        self._applied_effects = applied_effects
        self.screen.fill(BG_COLOR)
        self._paint_side_tint(state)
        pygame.draw.line(
            self.screen,
            (255, 255, 255),
            (0, self.screen_height // 2),
            (self.screen_width, self.screen_height // 2),
        )

        self.last_metrics = []
        for i, player in enumerate(state.players):
            self.render_engine_player(i, player, state, power_of)

        header_box = pygame.Rect(0, self.screen_height // 2 - 20, self.screen_width, 40)
        pygame.draw.rect(self.screen, (10, 35, 28), header_box)
        self._draw_header(turn_header(state), header_box)
        deferred, self._deferred = self._deferred, []
        for draw in deferred:
            draw()
        if self.fx is not None:
            self.fx.paint(self)
        if hover_pos is not None:
            self.render_hover_preview_at(hover_pos)

    LIFT_SCALE = 1.14
    LIFT_PIXELS = 8

    def _lifted_geometry(self, card_code: str, base: pygame.Rect, offset):
        """``(x, y, height)`` of a hover-lifted card: larger, raised, centred."""
        height = int(base.height * self.LIFT_SCALE)
        width = self.get_scaled_card_image(card_code, height).get_width()
        x = base.centerx - width // 2 + offset[0]
        y = base.bottom - height - self.LIFT_PIXELS + offset[1]
        return x, y, height

    def _draw_hand_card(
        self,
        seat: int,
        index: int,
        card,
        base: pygame.Rect,
        hover: bool,
        lifted: bool,
    ) -> None:
        x, y, height = base.x, base.y, base.height
        if lifted:
            x, y, height = self._lifted_geometry(card.code, base, (0, 0))
            if self.fx is not None:
                self.fx.paint_lift_shadow(self, base)
        rect = self.blit_card_rect(
            card.code, x, y, height, card if hover else None, hit_rect=base
        )
        self.render_card_cost_icons(card, x + 2, y + 2, height)
        if self.fx is not None:
            self.fx.paint_hand_card(self, seat, index, rect)

    def _draw_permanent(
        self,
        i: int,
        zone: str,
        permanent,
        base: pygame.Rect,
        power_of,
        visible: bool,
        offset=(0, 0),
        lifted: bool = False,
    ) -> None:
        """Draw one field card and its status overlays at ``base`` + ``offset``."""
        x, y, height = base.x + offset[0], base.y + offset[1], base.height
        if lifted:
            x, y, height = self._lifted_geometry(permanent.card.code, base, offset)
            if self.fx is not None:
                self.fx.paint_lift_shadow(self, base.move(offset))
        width = self.blit_card(
            permanent.card.code,
            x,
            y,
            height,
            permanent.card if visible else None,
            permanent if visible else None,
            hit_rect=base,
        )
        self.render_card_cost_icons(permanent.card, x + 2, y + 2, height)
        if permanent.card.is_forward:
            # Number only: a "POWER" prefix overflowed the card width
            # and pushed the value under the next card.
            power = power_of(permanent) if power_of is not None else permanent.power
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
            pygame.draw.rect(self.screen, (110, 225, 155), (x, y, width, height), 2)
            self.blit_text("ACTIVE", x + 4, y + 2, 12, (180, 255, 200))
        if permanent.is_backup:
            self.blit_text("CP 1", x + 4, y + height - 18, 13, (255, 240, 135))
        if self.fx is not None:
            self.fx.paint_permanent(self, permanent, pygame.Rect(x, y, width, height))

    @property
    def stack_anchor(self) -> tuple[int, int]:
        """Where Summons/abilities on the stack are drawn (the centre bar)."""
        return (self.screen_width // 2, self.screen_height // 2)

    # ------------------------------------------------------------------
    # Table presentation (issue #114): nameplates, metrics, zone labels
    # ------------------------------------------------------------------
    @property
    def damage_to_lose(self) -> int:
        return getattr(self.rules, "damage_to_lose", DEFAULT_DAMAGE_TO_LOSE)

    @property
    def max_backups(self) -> int:
        return getattr(self.rules, "max_backups", DEFAULT_MAX_BACKUPS)

    def _seat_accent(self, seat: int) -> tuple[int, int, int]:
        """Gold for the viewer's own seat (seat 0 when none), red for others."""
        mine = 0 if self.viewer is None else self.viewer
        return GOLD if seat == mine else RED

    def _paint_side_tint(self, state) -> None:
        """Brighten the half of the table whose turn it is (seat 0 is bottom)."""
        if state.winner is not None or state.draw:
            return
        half = self.screen_height // 2
        top = half if state.turn_player == 0 else 0
        pygame.draw.rect(
            self.screen, ACTIVE_SIDE_COLOR, (0, top, self.screen_width, half)
        )

    def _draw_header(self, text: str, box: pygame.Rect) -> None:
        """Centre-bar status line, shrunk to fit beside any reserved widget."""
        room = max(40, box.width - 32 - self.header_reserve)
        size = 22
        font = self.get_font(os.path.join("font", "Minecraft.ttf"), size)
        while size > 12 and font.size(text)[0] > room:
            size -= 2
            font = self.get_font(os.path.join("font", "Minecraft.ttf"), size)
        while len(text) > 4 and font.size(text)[0] > room:
            text = text[: max(1, len(text) - 4)].rstrip() + "..."
        self.blit_text(
            text, 16, box.y + (box.height - font.size(text)[1]) // 2, size, GOLD
        )

    def _metric_chips(self, metrics: SeatMetrics) -> list[tuple[str, tuple]]:
        """``(text, color)`` chips for a nameplate, most important first."""
        chips = [(f"Hand {metrics.hand}", (225, 232, 240))]
        left = metrics.damage_left
        danger = left <= 2
        chips.append(
            (
                f"DMG {metrics.damage}/{metrics.damage_to_lose} ({left} left)",
                (255, 140, 120) if danger else (255, 205, 150),
            )
        )
        ex = ex_burst_text(metrics)
        if ex is not None:
            chips.append((ex, (255, 224, 130)))
        chips.append(
            (
                f"CP {metrics.cp_ready}/{metrics.backups_total}",
                (160, 225, 255),
            )
        )
        chips.append((f"Deck {metrics.deck}", (200, 210, 200)))
        chips.append((f"Break {metrics.break_zone}", (200, 210, 200)))
        return chips

    def _draw_nameplate(self, i: int, player, state, metrics: SeatMetrics) -> None:
        """Avatar, name, TURN badge and metric chips for one seat."""
        y = self._row_y(i, 6, 30)
        accent = self._seat_accent(i)
        active = state.turn_player == i and state.winner is None and not state.draw
        screen = self.screen
        font_name = os.path.join("font", "Minecraft.ttf")
        name_font = self.get_font(font_name, 22)
        label = f"Player {i + 1} - {player.name}"
        label_w = name_font.size(label)[0]

        plate = pygame.Rect(10, y, 12 + 30 + label_w + 12, 30)
        if active:
            badge_font = self.get_font(font_name, 14)
            badge_w = badge_font.size("TURN")[0] + 14
            plate.width += badge_w + 6
        fill = (16, 48, 38) if active else (10, 62, 30)
        pygame.draw.rect(screen, fill, plate, border_radius=10)
        pygame.draw.rect(
            screen,
            accent if active else (70, 120, 80),
            plate,
            2 if active else 1,
            border_radius=10,
        )

        center = (plate.x + 20, plate.centery)
        pygame.draw.circle(screen, accent if active else (90, 140, 100), center, 12)
        pygame.draw.circle(screen, (20, 30, 26), center, 12, 2)
        seat_font = self.get_font(font_name, 16)
        seat_text = seat_font.render(str(i + 1), True, (20, 30, 26))
        screen.blit(seat_text, seat_text.get_rect(center=center))
        self.blit_text(
            label,
            plate.x + 38,
            y + 3,
            22,
            (255, 255, 255) if active else (205, 225, 210),
        )
        if active:
            badge = pygame.Rect(0, 0, badge_w, 20)
            badge.midright = (plate.right - 8, plate.centery)
            pygame.draw.rect(screen, accent, badge, border_radius=6)
            text = badge_font.render("TURN", True, (20, 30, 26))
            screen.blit(text, text.get_rect(center=badge.center))

        # Metric chips: as many as fit to the right of the plate.
        chip_font = self.get_font(font_name, 16)
        x = plate.right + 10
        limit = self.screen_width - 12
        for text, color in self._metric_chips(metrics):
            surface = chip_font.render(text, True, color)
            chip = pygame.Rect(x, y + 3, surface.get_width() + 16, 24)
            if chip.right > limit:
                break
            pygame.draw.rect(screen, (12, 40, 30), chip, border_radius=8)
            pygame.draw.rect(screen, (50, 96, 70), chip, 1, border_radius=8)
            screen.blit(surface, (chip.x + 8, chip.centery - surface.get_height() // 2))
            x = chip.right + 6

    def _hand_step(self, count: int, card_width: int) -> int:
        """Horizontal step between Hand cards: roomy, shrinking to fit the row."""
        # Cards always overlap a little (hover lifts the one under the
        # pointer); a large Hand overlaps more, down to a minimum sliver.
        roomy = card_width - HAND_OVERLAP
        if count <= 1:
            return roomy
        room = self.screen_width - 16 - HAND_X - card_width
        return max(MIN_HAND_STEP, min(roomy, room // (count - 1)))

    def _draw_pile_layers(
        self, x: int, y: int, height: int, count: int, back: bool
    ) -> None:
        """Depth hint behind a pile: one offset edge per ~10 cards (max 3)."""
        layers = min(3, (count + 9) // 10) - 1
        width = self.get_card_back(height).get_width()
        for k in range(layers, 0, -1):
            if back:
                self.blit_card_back(x - 2 * k, y - 2 * k, height)
            else:
                rect = pygame.Rect(x - 2 * k, y - 2 * k, width, height)
                pygame.draw.rect(self.screen, (58, 62, 78), rect)
                pygame.draw.rect(self.screen, (110, 116, 140), rect, 1)

    def _draw_empty_pile(self, x: int, y: int, height: int) -> None:
        """Outline marking an empty Deck / Break Zone slot."""
        width = self.get_card_back(height).get_width()
        pygame.draw.rect(
            self.screen, (60, 140, 80), (x, y, width, height), 1, border_radius=3
        )

    def _draw_damage_pips(self, x: int, y: int, metrics: SeatMetrics) -> None:
        """One pip per damage point up to the losing total: filled = taken."""
        pips = max(metrics.damage_to_lose, metrics.damage)
        for k in range(pips):
            rect = pygame.Rect(x + k * 16, y, 12, 12)
            if k < metrics.damage:
                lethal = k >= metrics.damage_to_lose - 1
                pygame.draw.rect(
                    self.screen,
                    (255, 70, 60) if lethal else (235, 120, 80),
                    rect,
                    border_radius=3,
                )
            else:
                pygame.draw.rect(self.screen, (60, 140, 80), rect, 1, border_radius=3)
        self.blit_text(
            f"{metrics.damage_left} to lose",
            x + pips * 16 + 6,
            y - 2,
            size=14,
            color=(255, 205, 150) if metrics.damage_left > 2 else (255, 140, 120),
        )

    def render_engine_player(self, i: int, player, state, power_of=None) -> None:
        metrics = seat_metrics(
            state,
            i,
            viewer=self.viewer,
            reveal_mode=self.reveal_mode,
            damage_to_lose=self.damage_to_lose,
        )
        self.last_metrics.append(metrics)
        self._draw_nameplate(i, player, state, metrics)

        # Hand (overflow: the step shrinks so every card stays on screen and
        # hoverable; later cards overlap earlier ones, never the reverse).
        y = self._row_y(i, 42, HAND_CARD_HEIGHT)
        self.blit_text("Hand", 6, y + 10, size=16, color=(200, 200, 200))
        self.blit_text(
            f"({len(player.hand)})", 6, y + 30, size=16, color=(200, 200, 200)
        )
        card_width = self.get_card_back(HAND_CARD_HEIGHT).get_width()
        step = self._hand_step(len(player.hand), card_width)
        x = HAND_X - step
        for index, card in enumerate(player.hand):
            x += step
            card_x = x
            if not self.card_identity_visible(i, "hand", card):
                # CR 7.11.2: another player's Hand shows card backs only
                # (persist: except cards this viewer legally saw).
                self.blit_card_back(card_x, y, HAND_CARD_HEIGHT)
                continue
            hover = self.hover_identity_visible(i, "hand", card)
            width = self.get_scaled_card_image(card.code, HAND_CARD_HEIGHT).get_width()
            base = pygame.Rect(card_x, y, width, HAND_CARD_HEIGHT)
            lifted = hover and self._lift_rect is not None and base == self._lift_rect
            if lifted:
                self._deferred.append(
                    functools.partial(
                        self._draw_hand_card, i, index, card, base, hover, True
                    )
                )
            else:
                self._draw_hand_card(i, index, card, base, hover, False)
        self.anchors[("hand", i)] = ((HAND_X + x + 40) // 2, y + 42)

        # Field
        rows = (
            (
                "Backups",
                player.backups,
                54,
                f"{len(player.backups)}/{self.max_backups}",
            ),
            ("Forwards", player.forwards, 90, str(len(player.forwards))),
            ("Monsters", player.monsters, 60, str(len(player.monsters))),
        )
        distance = 140
        for label, permanents, height, count in rows:
            y = self._row_y(i, distance, height)
            self.blit_text(
                label, 10, y + height // 3 - 8, size=18, color=(200, 200, 200)
            )
            self.blit_text(
                count, 10, y + height // 3 + 14, size=16, color=(160, 190, 165)
            )
            x = 120
            zone = label.lower()
            for permanent in permanents:
                card_x = x
                if not self.card_identity_visible(i, zone, permanent.card):
                    # Face-down card in a public Zone (CR 7.6.2): no card
                    # information at all. The engine does not model these.
                    x += self.blit_card_back(card_x, y, height) + 6
                    continue
                visible = self.hover_identity_visible(i, zone, permanent.card)
                width = self.get_scaled_card_image(
                    permanent.card.code, height
                ).get_width()
                base = pygame.Rect(card_x, y, width, height)
                self.permanent_rects[id(permanent)] = base
                offset = (
                    self.fx.offset_for(id(permanent)) if self.fx is not None else (0, 0)
                )
                lifted = (
                    visible and self._lift_rect is not None and base == self._lift_rect
                )
                draw = functools.partial(
                    self._draw_permanent,
                    i,
                    zone,
                    permanent,
                    base,
                    power_of,
                    visible,
                    offset,
                    lifted,
                )
                if lifted or offset != (0, 0):
                    # Drawn last so a lunging / lifted card is never covered.
                    self._deferred.append(draw)
                else:
                    draw()
                x += width + 6
            distance += height + 14

        # Damage zone, deck and break zone near the center line
        y = self._row_y(i, distance + 6, 60)
        x = 20
        for card in player.damage_zone:
            x += 24
            if not self.card_identity_visible(i, "damage_zone", card):
                self.blit_card_back(x, y, 54)
                continue
            hover = self.hover_identity_visible(i, "damage_zone", card)
            self.blit_card(card.code, x, y, 54, card if hover else None)
        self.blit_text(f"Damage ({player.damage})", x + 60, y + 18, size=20)
        self.anchors[("damage", i)] = (x + 30, y + 27)
        self._draw_damage_pips(44, y + 60, metrics)

        deck_x = self.screen_width - 300
        deck_color = (255, 255, 255)
        if len(player.deck) <= 5:
            deck_color = (255, 120, 100)
        elif len(player.deck) <= 10:
            deck_color = (255, 214, 102)
        if player.deck:
            self._draw_pile_layers(deck_x, y, 54, len(player.deck), back=True)
            if self.card_identity_visible(i, "deck"):
                # Reveal-all only: drawn as before, never recorded for hover.
                self.blit_card(player.deck[0].code, deck_x, y, 54)
            else:
                # CR 7.9.2: the Main Deck is hidden from everyone.
                self.blit_card_back(deck_x, y, 54)
        else:
            self._draw_empty_pile(deck_x, y, 54)
        self.blit_text(
            f"Deck ({len(player.deck)})", deck_x, y + 58, size=18, color=deck_color
        )

        break_x = self.screen_width - 160
        self.anchors[("break", i)] = (break_x + 20, y + 27)
        if player.break_zone:
            self._draw_pile_layers(break_x, y, 54, len(player.break_zone), back=False)
            top = player.break_zone[-1]
            if self.card_identity_visible(i, "break_zone", top):
                self.blit_card(
                    top.code,
                    break_x,
                    y,
                    54,
                    top if self.hover_identity_visible(i, "break_zone", top) else None,
                )
            else:
                self.blit_card_back(break_x, y, 54)
        else:
            self._draw_empty_pile(break_x, y, 54)
        self.blit_text(f"Break ({len(player.break_zone)})", break_x, y + 58, size=18)


# Backwards-compatible name used by the legacy PettingZoo/rlcard env.
FFTCG1v1Render = FFTCGRender
