"""Readable, scrollable action log for the pygame window (visual only).

The engine log (``GameState.log``) is a flat list of strings such as
``"[turn 3] Player 1 plays 1-001H Cloud"``. This module turns it into a
docked panel without touching it:

* :func:`parse_entry` classifies each line (attack, damage, break, stack, ...),
  finds the seat it belongs to and the card codes it names, so the panel can
  draw a shape-coded icon (never colour alone), a seat bar and card thumbnails.
* :class:`LogTracker` follows the log frame by frame: it highlights the most
  recent event (the one the board is animating), and after a big stack
  resolves it builds a "What just happened" :class:`Recap` pinned in the
  panel.
* :class:`LogPanel` lays the entries out (wrapped, scrollable, newest at the
  bottom) and draws them in the free bottom-right corner of the table.

Parsing, recap building and tracking are pure Python and driven by an
injectable ``clock`` so they test without a display. Everything here only
*reads* the log strings it is given: callers pass the already filtered
entries (``visible_log_entries``), so no hidden information can reach the
panel or its thumbnails.
"""

from __future__ import annotations

import bisect
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

FONT = os.path.join("font", "Minecraft.ttf")

# Entry kinds (each has its own icon shape and colour).
TURN = "turn"
ATTACK = "attack"
BLOCK = "block"
DAMAGE = "damage"
BREAK = "break"
STACK = "stack"
RESOLVE = "resolve"
DRAW = "draw"
PLAY = "play"
DISCARD = "discard"
ABILITY = "ability"
MOVE = "move"
EX_BURST = "exburst"
WIN = "win"
INFO = "info"

KIND_COLORS = {
    TURN: (255, 214, 102),
    ATTACK: (255, 120, 100),
    BLOCK: (110, 180, 255),
    DAMAGE: (255, 160, 70),
    BREAK: (200, 140, 255),
    STACK: (110, 225, 255),
    RESOLVE: (120, 255, 160),
    DRAW: (235, 235, 245),
    PLAY: (255, 214, 102),
    DISCARD: (170, 170, 180),
    ABILITY: (250, 232, 90),
    MOVE: (190, 210, 230),
    EX_BURST: (255, 214, 102),
    WIN: (255, 214, 102),
    INFO: (150, 165, 160),
}

# Kinds that, after a stack item resolves, describe what it did.
EFFECT_KINDS = frozenset({DAMAGE, BREAK, DRAW, MOVE, DISCARD, EX_BURST, ABILITY})

_PREFIX_RE = re.compile(r"^\[turn (\d+)\] (.*)$", re.DOTALL)
_CODE = r"(?:\d{1,2}|[A-Za-z]{1,3})-\d{3}[A-Z]?"
_CODE_RE = re.compile(rf"(?<![\w/-]){_CODE}(?:/{_CODE})*(?![\w-])")
_TAKES_RE = re.compile(r"takes (\d+) damage")
_DRAWS_RE = re.compile(r"draws (\d+) card")
_SOURCE_PREFIX_RE = re.compile(r"^.+? - ")

# Ordered: the first matching pattern decides the kind.
_KIND_PATTERNS: tuple[tuple[str, re.Pattern], ...] = tuple(
    (kind, re.compile(pattern))
    for kind, pattern in (
        (TURN, r"^Turn for "),
        (WIN, r" wins$|^Both players are defeated|^Turn limit reached"),
        (EX_BURST, r"EX Burst"),
        (BLOCK, r" blocks |^No block is declared"),
        (ATTACK, r" attacks with |^Unblocked attack|^A Forward must attack|attack"),
        (DAMAGE, r" takes \d+ damage|^Damage to .* becomes 0|deals damage|damage"),
        (BREAK, r" breaks$|Break Zone"),
        (STACK, r" is put on the stack$"),
        (RESOLVE, r" resolves$|is removed$|: cancels "),
        (DRAW, r" draws \d+ card|cannot draw|reveals an empty hand"),
        (DISCARD, r"discard"),
        (PLAY, r" plays |is put onto the field|becomes a Forward|cannot be played"),
        (
            MOVE,
            r"returns to hand|added to .*hand|top of the deck|bottom of the deck"
            r"|removed from the game",
        ),
        (ABILITY, r" - .*: |activates"),
    )
)
_STACK_OUT_RE = re.compile(r" resolves$|has no legal target and is removed$")


@dataclass(frozen=True, slots=True)
class LogEntry:
    """One classified engine log line."""

    index: int
    turn: int | None
    text: str  # without the ``[turn N]`` prefix
    kind: str
    seat: int | None
    codes: tuple[str, ...]


def classify(text: str) -> str:
    """Kind of a log line (without its turn prefix)."""
    for kind, pattern in _KIND_PATTERNS:
        if pattern.search(text):
            return kind
    return INFO


def parse_entry(index: int, raw: str, names: Sequence[str] = ()) -> LogEntry:
    """Classify ``raw``; ``names`` are the player names (index = seat)."""
    turn = None
    text = str(raw)
    match = _PREFIX_RE.match(text)
    if match:
        turn, text = int(match.group(1)), match.group(2)
    seat = None
    for candidate, name in enumerate(names):
        if name and (text.startswith(f"{name} ") or text == name):
            seat = candidate
            break
        if name and text.startswith("Turn for ") and text.endswith(name):
            seat = candidate
            break
    codes: list[str] = []
    for found in _CODE_RE.findall(text):
        if found not in codes:
            codes.append(found)
    return LogEntry(index, turn, text, classify(text), seat, tuple(codes))


def is_stack_out(entry: LogEntry) -> bool:
    """Whether the entry records a stack item leaving the stack."""
    return bool(_STACK_OUT_RE.search(entry.text))


def effect_text(entry: LogEntry) -> str:
    """The log text without the ``Source - `` prefix (the heading names it)."""
    return _SOURCE_PREFIX_RE.sub("", entry.text, count=1)


# ----------------------------------------------------------------------
# "What just happened" recap
# ----------------------------------------------------------------------
BIG_STACK_ITEMS = 2  # resolved items that make a stack "big" ...
BIG_STACK_EFFECTS = 3  # ... or one item with this many consequences
RECAP_MAX_LINES = 8


@dataclass(frozen=True, slots=True)
class Recap:
    """A summary of one resolved stack chain."""

    title: str
    lines: tuple[str, ...]  # items first (no indent), consequences indented
    summary: str
    first: int  # log index range the recap covers
    last: int


def find_chain(entries: Sequence[LogEntry], stack_depth: int = 0) -> range | None:
    """Log index range of the stack chain that just finished, or ``None``.

    Rebuilt from the log text, so it does not depend on how many frames
    elapsed: walk back from the last stack-leaving line, balancing "put on
    the stack" against "resolves" until the chain's first item is found.
    Consequence lines that follow the last resolution belong to the chain.
    """
    if stack_depth or not entries:
        return None
    last_out = next(
        (i for i in range(len(entries) - 1, -1, -1) if is_stack_out(entries[i])), None
    )
    if last_out is None:
        return None
    end = last_out
    while end + 1 < len(entries) and entries[end + 1].kind in EFFECT_KINDS:
        end += 1
    balance = 0
    start = last_out
    for i in range(last_out, -1, -1):
        entry = entries[i]
        if is_stack_out(entry):
            balance += 1
        elif entry.kind == STACK:
            balance -= 1
            if balance <= 0:
                start = i
                break
        elif entry.kind == TURN:
            break
        start = i
    else:
        return None
    return range(entries[start].index, entries[end].index + 1)


def build_recap(entries: Sequence[LogEntry]) -> Recap | None:
    """Recap of a finished chain (``entries`` in order), if it is big enough."""
    items = [e for e in entries if is_stack_out(e)]
    if not items:
        return None
    effects = [e for e in entries if e.kind in EFFECT_KINDS]
    if len(items) < BIG_STACK_ITEMS and len(effects) < BIG_STACK_EFFECTS:
        return None
    lines: list[str] = []
    for entry in entries:
        if is_stack_out(entry):
            label = re.sub(r" (resolves|is removed)$", "", entry.text)
            label = re.sub(r" has no legal target and$", " (no target)", label)
            lines.append(label)
        elif entry.kind in EFFECT_KINDS and lines:
            lines.append("  " + effect_text(entry))
    breaks = sum(1 for e in entries if re.search(r" breaks$", e.text))
    damage = sum(
        int(m.group(1)) for e in entries if (m := _TAKES_RE.search(e.text)) is not None
    )
    draws = sum(
        int(m.group(1)) for e in entries if (m := _DRAWS_RE.search(e.text)) is not None
    )
    parts = [f"{len(items)} resolved"]
    if breaks:
        parts.append(f"{breaks} break{'s' if breaks != 1 else ''}")
    if damage:
        parts.append(f"{damage} damage to players")
    if draws:
        parts.append(f"{draws} card{'s' if draws != 1 else ''} drawn")
    noun = "item" if len(items) == 1 else "items"
    return Recap(
        f"What just happened - {len(items)} stack {noun} resolved",
        tuple(lines),
        " / ".join(parts),
        entries[0].index,
        entries[-1].index,
    )


# ----------------------------------------------------------------------
# Frame tracking: highlight + recap
# ----------------------------------------------------------------------
NEW_MS = 2200  # entries of the latest event keep a soft tint this long
RECAP_MS = 12000  # the recap stays pinned this long unless dismissed


class LogTracker:
    """Follows the log across frames (pure Python; the clock is injectable)."""

    def __init__(self, clock: Callable[[], int] | None = None) -> None:
        self._clock = clock
        self.entries: list[LogEntry] = []
        self.batch_first = 0  # latest batch of new entries: [first, last]
        self.batch_last = -1
        self.batch_time = 0
        self.recap: Recap | None = None
        self.recap_time = 0
        self._recap_dismissed = True
        self._chain_done = 0  # log index below which chains are already recapped

    def now(self) -> int:
        if self._clock is not None:
            return int(self._clock())
        import pygame

        return int(pygame.time.get_ticks())

    def reset(self) -> None:
        self.entries.clear()
        self.batch_first, self.batch_last = 0, -1
        self.recap = None
        self._chain_done = 0

    def update(
        self,
        raw_entries: Sequence[str],
        names: Sequence[str] = (),
        stack_depth: int = 0,
        now: int | None = None,
    ) -> list[LogEntry]:
        """Ingest the (filtered) log; returns the entries that are new."""
        now = self.now() if now is None else now
        if len(raw_entries) < len(self.entries):  # a different / reset log
            self.reset()
        fresh = [
            parse_entry(i, raw, names)
            for i, raw in enumerate(raw_entries)
            if i >= len(self.entries)
        ]
        if fresh:
            first_ingest = not self.entries
            self.entries.extend(fresh)
            # History loaded at once (a resumed log) is not an "event": only
            # its newest line counts as the latest, and it never recaps.
            first = fresh[-1].index if first_ingest else fresh[0].index
            self.batch_first, self.batch_last = first, fresh[-1].index
            self.batch_time = now
            if first_ingest and len(fresh) > 1:
                self._chain_done = len(self.entries)
        if fresh or self.recap is None:
            self._maybe_recap(stack_depth, now)
        return fresh

    def _maybe_recap(self, stack_depth: int, now: int) -> None:
        chain = find_chain(self.entries, stack_depth)
        if chain is None or chain.stop <= self._chain_done:
            return
        self._chain_done = chain.stop
        recap = build_recap(self.entries[chain.start : chain.stop])
        if recap is not None:
            self.recap, self.recap_time = recap, now
            self._recap_dismissed = False

    # -- queries ----------------------------------------------------------
    def latest(self) -> int | None:
        """Index of the entry for the current event (the newest), if any."""
        return self.entries[-1].index if self.entries else None

    def tint(
        self, index: int, now: int | None = None, animating: bool = False
    ) -> float:
        """Soft highlight strength (0..1) of an older entry of the latest event."""
        if not self.batch_first <= index <= self.batch_last:
            return 0.0
        if animating:
            return 1.0
        now = self.now() if now is None else now
        return max(0.0, 1.0 - (now - self.batch_time) / NEW_MS)

    def recap_active(self, now: int | None = None) -> Recap | None:
        if self.recap is None or self._recap_dismissed:
            return None
        now = self.now() if now is None else now
        if now - self.recap_time > RECAP_MS:
            return None
        return self.recap

    def dismiss_recap(self) -> None:
        self._recap_dismissed = True

    def show_recap(self, now: int | None = None) -> bool:
        """Bring the last recap back; ``False`` when there is none."""
        if self.recap is None:
            return False
        self._recap_dismissed = False
        self.recap_time = self.now() if now is None else now
        return True


# ----------------------------------------------------------------------
# Layout + drawing
# ----------------------------------------------------------------------
MARGIN = 8
LOG_MAX_WIDTH = 440
LOG_MIN_WIDTH = 240
LOG_MAX_HEIGHT = 364  # keeps clear of the bottom Deck/Break pile labels
HEADER_HEIGHT = 24
LINE_HEIGHT = 17
ROW_PAD = 4
THUMB_HEIGHT = 30
THUMB_GAP = 3
ICON_SIZE = 18
SEAT_BAR = 3
SMALL_WINDOW_HEIGHT = 800  # collapsed by default below this
MAX_ROW_LINES = 3
FONT_SIZE = 15
PANEL_FILL = (4, 18, 14, 215)
PANEL_BORDER = (70, 110, 94)


def panel_rect_for(
    width: int,
    height: int,
    collapsed: bool,
    body: int = 0,
    avoid_width: int = 0,
) -> tuple[int, int, int, int]:
    """``(x, y, w, h)`` of the docked panel in a ``width x height`` window.

    Bottom-right corner, right of the player name plates and below the
    centre bar and the bottom player's Deck / Break piles, so the board's
    cards stay uncovered. ``body`` is the height collapsed mode needs under
    the header (a pinned recap plus the newest entry); expanded mode always
    fills the same corner. ``avoid_width`` is the width of a panel centred in
    the window (the action panel) that the log should not run under.
    """
    pw = max(LOG_MIN_WIDTH, min(LOG_MAX_WIDTH, width // 4))
    if avoid_width:
        pw = max(LOG_MIN_WIDTH, min(pw, (width - avoid_width) // 2 - 2 * MARGIN))
    pw = min(pw, max(120, width - 2 * MARGIN))
    bottom = height - MARGIN
    if collapsed:
        top = bottom - (HEADER_HEIGHT + body)
    else:
        top = max(height // 2 + 28, height - LOG_MAX_HEIGHT - MARGIN)
    return width - pw - MARGIN, top, pw, bottom - top


def wrap_text(font: Any, text: str, width: int, max_lines: int) -> list[str]:
    """Greedy word wrap of ``text`` into at most ``max_lines`` lines."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        # A word wider than the line is split by characters.
        while font.size(word)[0] > width and len(word) > 1:
            cut = len(word) - 1
            while cut > 1 and font.size(word[:cut])[0] > width:
                cut -= 1
            if current:
                lines.append(current)
                current = ""
            lines.append(word[:cut])
            word = word[cut:]
        trial = f"{current} {word}".strip()
        if font.size(trial)[0] <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    if current or not lines:
        lines.append(current)
    if len(lines) > max_lines:
        kept = lines[:max_lines]
        last = kept[-1]
        while last and font.size(last + "...")[0] > width:
            last = last[:-1]
        kept[-1] = last.rstrip() + "..."
        return kept
    return lines


def draw_kind_icon(pygame, surface, kind: str, rect, color) -> None:
    """A small pictogram for ``kind`` drawn with primitives inside ``rect``."""
    draw = pygame.draw
    cx, cy = rect.center
    r = rect.width // 2 - 2
    if kind == ATTACK:  # crossed blades
        draw.line(surface, color, (cx - r, cy + r), (cx + r, cy - r), 3)
        draw.line(surface, color, (cx - r, cy - r), (cx + r, cy + r), 3)
    elif kind == BLOCK:  # shield
        draw.polygon(
            surface,
            color,
            [
                (cx - r, cy - r),
                (cx + r, cy - r),
                (cx + r, cy),
                (cx, cy + r),
                (cx - r, cy),
            ],
            width=2,
        )
    elif kind == DAMAGE:  # impact burst
        for k in range(8):
            a = k * math.pi / 4
            inner = 2 if k % 2 else 3
            draw.line(
                surface,
                color,
                (cx + math.cos(a) * inner, cy + math.sin(a) * inner),
                (cx + math.cos(a) * r, cy + math.sin(a) * r),
                2,
            )
    elif kind == BREAK:  # a card cracked in two
        card = pygame.Rect(0, 0, r * 3 // 2 + 2, r * 2)
        card.center = (cx, cy)
        draw.rect(surface, color, card, width=2, border_radius=2)
        draw.lines(
            surface,
            color,
            False,
            [
                (card.left, cy - 2),
                (cx - 1, cy + 1),
                (cx + 1, cy - 2),
                (card.right, cy + 1),
            ],
            2,
        )
    elif kind == STACK:  # layers
        for k in range(3):
            y = cy - r + 1 + k * (r - 1)
            draw.rect(
                surface, color, (cx - r + k, y, r * 2 - k * 2, 4), border_radius=1
            )
    elif kind == RESOLVE:  # check mark
        draw.lines(
            surface,
            color,
            False,
            [(cx - r, cy), (cx - 2, cy + r - 2), (cx + r, cy - r)],
            3,
        )
    elif kind in (DRAW, DISCARD):  # a card with a down / cross mark
        card = pygame.Rect(0, 0, r + 2, r * 3 // 2 + 2)
        card.center = (cx - 2, cy)
        draw.rect(surface, color, card, width=2, border_radius=2)
        if kind == DRAW:
            ax = cx + r // 2 + 2
            draw.line(surface, color, (ax, cy - r + 1), (ax, cy + r - 1), 2)
            draw.polygon(
                surface,
                color,
                [(ax, cy + r), (ax - 4, cy + r - 5), (ax + 4, cy + r - 5)],
            )
        else:
            draw.line(
                surface,
                color,
                (card.left + 2, card.top + 2),
                (card.right - 3, card.bottom - 3),
                2,
            )
            draw.line(
                surface,
                color,
                (card.left + 2, card.bottom - 3),
                (card.right - 3, card.top + 2),
                2,
            )
    elif kind == PLAY:  # a played card (diamond)
        draw.polygon(
            surface, color, [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
        )
    elif kind == ABILITY:  # lightning bolt
        draw.polygon(
            surface,
            color,
            [
                (cx + 2, cy - r),
                (cx - r + 1, cy + 1),
                (cx - 1, cy + 1),
                (cx - 2, cy + r),
                (cx + r - 1, cy - 2),
                (cx + 1, cy - 2),
            ],
        )
    elif kind == MOVE:  # arrow
        draw.line(surface, color, (cx - r, cy), (cx + r - 2, cy), 3)
        draw.polygon(
            surface, color, [(cx + r, cy), (cx + r - 6, cy - 5), (cx + r - 6, cy + 5)]
        )
    elif kind in (EX_BURST, WIN):  # star
        points = []
        for k in range(10):
            radius = r + 1 if k % 2 == 0 else (r // 2 if kind == WIN else 3)
            a = -math.pi / 2 + k * math.pi / 5
            points.append((cx + math.cos(a) * radius, cy + math.sin(a) * radius))
        draw.polygon(surface, color, points)
    elif kind == TURN:  # a flag
        draw.line(surface, color, (cx - r + 2, cy - r), (cx - r + 2, cy + r), 2)
        draw.polygon(
            surface,
            color,
            [(cx - r + 3, cy - r), (cx + r, cy - 2), (cx - r + 3, cy + 2)],
        )
    else:  # info: a dot
        draw.circle(surface, color, (cx, cy), 3)


@dataclass(slots=True)
class _Row:
    lines: list[str]
    thumbs: list[str]
    height: int


@dataclass
class LogPanel:
    """The docked, scrollable log (owns the tracker and the scroll state)."""

    tracker: LogTracker = field(default_factory=LogTracker)
    collapsed: bool | None = None  # None: automatic (small windows collapse)
    scroll: int = 0  # pixels above the newest entry (0 = following)
    rect: Any = None  # pygame.Rect of the latest draw (None before / hidden)
    header_rect: Any = None
    recap_rect: Any = None
    unseen: int = 0  # entries that arrived while scrolled back
    _rows: dict[int, _Row] = field(default_factory=dict)
    _offsets: list[int] = field(default_factory=list)
    _total: int = 0
    _laid_key: tuple = (-1, False)
    _laid_count: int = 0
    _thumb_ok: dict[str, bool] = field(default_factory=dict)

    # -- state --------------------------------------------------------------
    def is_collapsed(self, window_height: int) -> bool:
        if self.collapsed is not None:
            return self.collapsed
        return window_height < SMALL_WINDOW_HEIGHT

    def toggle(self, window_height: int) -> bool:
        """Collapse / expand the panel; returns the new collapsed state."""
        self.collapsed = not self.is_collapsed(window_height)
        return self.collapsed

    def scroll_by(self, pixels: int) -> None:
        """Scroll back (positive) or forward (negative); clamped on draw."""
        self.scroll = max(0, self.scroll + pixels)
        if self.scroll == 0:
            self.unseen = 0

    def follow_latest(self) -> None:
        self.scroll = 0
        self.unseen = 0

    # -- layout -------------------------------------------------------------
    def _layout(self, inner, font, text_width: int, thumbs_on: bool) -> None:
        entries = self.tracker.entries
        if (text_width, thumbs_on) != self._laid_key:
            self._rows.clear()
            self._offsets = []
            self._total = 0
            self._laid_key = (text_width, thumbs_on)
            self._laid_count = 0
        for entry in entries[self._laid_count :]:
            row = self._build_row(inner, font, entry, text_width, thumbs_on)
            self._rows[entry.index] = row
            self._offsets.append(self._total)
            self._total += row.height
        self._laid_count = len(entries)

    def _build_row(self, inner, font, entry: LogEntry, text_width: int, thumbs_on):
        if entry.kind == TURN:
            return _Row([entry.text], [], LINE_HEIGHT + ROW_PAD * 2 + 2)
        thumbs = self._thumbs_for(inner, entry) if thumbs_on else []
        room = text_width - (len(thumbs) * (THUMB_HEIGHT * 5 // 7 + THUMB_GAP))
        lines = wrap_text(font, entry.text, max(60, room), MAX_ROW_LINES)
        height = max(len(lines) * LINE_HEIGHT, THUMB_HEIGHT if thumbs else 0)
        return _Row(lines, thumbs, height + ROW_PAD * 2)

    def _thumbs_for(self, inner, entry: LogEntry) -> list[str]:
        found = []
        for code in entry.codes:
            ok = self._thumb_ok.get(code)
            if ok is None:
                path = os.path.join(inner.card_image_dir, f"{code}_eg.jpg")
                ok = self._thumb_ok[code] = os.path.exists(path)
            if ok:
                found.append(code)
            if len(found) == 2:
                break
        return found

    # -- drawing --------------------------------------------------------------
    def draw(
        self,
        pygame,
        inner,
        raw_entries: Sequence[str],
        names: Sequence[str],
        stack_depth: int,
        accents: Callable[[int], tuple[int, int, int]],
        animating: bool = False,
        now: int | None = None,
        avoid_width: int = 0,
    ) -> Any:
        """Update the tracker from ``raw_entries`` and paint the panel.

        Returns the panel's rectangle (``None`` when nothing is drawn).
        """
        before = len(self.tracker.entries)
        self.tracker.update(raw_entries, names, stack_depth, now)
        now = self.tracker.now() if now is None else now
        self.unseen += len(self.tracker.entries) - before if self.scroll else 0
        screen = inner.screen
        width, height = screen.get_size()
        if not self.tracker.entries:
            self.rect = self.header_rect = self.recap_rect = None
            return None
        collapsed = self.is_collapsed(height)
        font = inner.get_font(FONT, FONT_SIZE)
        small = inner.get_font(FONT, 13)
        recap = self.tracker.recap_active(now)

        _x, _y, pw, _h = panel_rect_for(width, height, collapsed, 0, avoid_width)
        text_x = SEAT_BAR + 6 + ICON_SIZE + 6
        text_width = pw - text_x - 10
        recap_lines: list[str] = []
        if recap is not None:
            for line in recap.lines:
                indent = "  " if line.startswith("  ") else ""
                wrapped = wrap_text(small, line.strip(), pw - 36 - len(indent) * 4, 2)
                recap_lines.extend(indent + part for part in wrapped)
            if len(recap_lines) > RECAP_MAX_LINES:
                extra = len(recap_lines) - RECAP_MAX_LINES + 1
                recap_lines = recap_lines[: RECAP_MAX_LINES - 1] + [
                    f"  ...and {extra} more"
                ]
        recap_h = 0 if recap is None else 8 + 16 * (2 + len(recap_lines)) + 4
        thumbs_on = pw >= 300 and not collapsed
        self._layout(inner, font, text_width, thumbs_on)
        newest = self._rows[self.tracker.entries[-1].index].height
        x, y, pw, ph = panel_rect_for(
            width,
            height,
            collapsed,
            recap_h + min(newest, 2 * LINE_HEIGHT + ROW_PAD * 2),
            avoid_width,
        )

        rect = pygame.Rect(x, y, pw, ph)
        self.rect = rect
        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        panel.fill(PANEL_FILL)
        screen.blit(panel, rect.topleft)
        pygame.draw.rect(screen, PANEL_BORDER, rect, width=1, border_radius=4)

        # Header: title, scroll state, and the toggle hint.
        self.header_rect = pygame.Rect(x, y, pw, HEADER_HEIGHT)
        inner.blit_text("Log", x + 8, y + 4, size=16, color=(255, 214, 102))
        hint = "L: show" if collapsed else "L: hide"
        hint_w = small.size(hint)[0]
        inner.blit_text(
            hint, x + pw - hint_w - 8, y + 6, size=13, color=(130, 150, 142)
        )
        if self.scroll and not collapsed:
            tag = f"v {self.unseen} new" if self.unseen else "scrolled"
            inner.blit_text(tag, x + 52, y + 6, size=13, color=(110, 225, 255))
        cursor = y + HEADER_HEIGHT

        # Pinned "what just happened" recap.
        self.recap_rect = None
        if recap is not None:
            box = pygame.Rect(x + 4, cursor + 2, pw - 8, recap_h - 4)
            self.recap_rect = box
            pygame.draw.rect(screen, (24, 44, 40), box, border_radius=4)
            pygame.draw.rect(screen, (255, 214, 102), box, width=1, border_radius=4)
            title = wrap_text(small, recap.title, box.width - 24, 1)[0]
            inner.blit_text(title, box.x + 6, box.y + 4, size=13, color=(255, 214, 102))
            inner.blit_text(
                "x", box.right - 14, box.y + 4, size=13, color=(190, 190, 190)
            )
            ty = box.y + 4 + 16
            for line in recap_lines:
                sub = line.startswith("  ")
                inner.blit_text(
                    line.strip() if not sub else "- " + line.strip(),
                    box.x + (16 if sub else 6),
                    ty,
                    size=13,
                    color=(190, 215, 205) if sub else (240, 240, 240),
                )
                ty += 16
            inner.blit_text(
                recap.summary[: max(10, box.width // 7)],
                box.x + 6,
                ty + 2,
                size=13,
                color=(120, 255, 160),
            )
            cursor += recap_h

        list_rect = pygame.Rect(x + 1, cursor, pw - 2, y + ph - cursor - 2)
        if list_rect.height > 8:
            self._draw_list(
                pygame,
                inner,
                screen,
                font,
                list_rect,
                text_x,
                accents,
                animating,
                now,
                collapsed,
            )
        return rect

    def _draw_list(
        self,
        pygame,
        inner,
        screen,
        font,
        area,
        text_x,
        accents,
        animating,
        now,
        collapsed,
    ) -> None:
        entries = self.tracker.entries
        max_scroll = 0 if collapsed else max(0, self._total - area.height)
        self.scroll = min(self.scroll, max_scroll)
        if self.scroll == 0:
            self.unseen = 0
        latest = self.tracker.latest()
        old_clip = screen.get_clip()
        screen.set_clip(area)
        # Content-space window [lo, hi) shown in the area (newest at the bottom).
        hi = self._total - self.scroll
        lo = hi - area.height
        first = max(0, bisect.bisect_right(self._offsets, lo) - 1)
        for index in range(first, len(entries)):
            top = self._offsets[index]
            if top >= hi:
                break
            entry = entries[index]
            row = self._rows[entry.index]
            ry = area.y + top - lo
            if collapsed and index != len(entries) - 1:
                continue
            self._draw_row(
                pygame,
                inner,
                screen,
                font,
                entry,
                row,
                area,
                ry,
                text_x,
                accents,
                latest,
                animating,
                now,
            )
        screen.set_clip(old_clip)

    def _draw_row(
        self,
        pygame,
        inner,
        screen,
        font,
        entry,
        row,
        area,
        ry,
        text_x,
        accents,
        latest,
        animating,
        now,
    ) -> None:
        color = KIND_COLORS.get(entry.kind, KIND_COLORS[INFO])
        bounds = pygame.Rect(area.x + 2, ry + 1, area.width - 4, row.height - 2)
        is_latest = entry.index == latest
        tint = self.tracker.tint(entry.index, now, animating)
        if entry.kind == TURN:
            pygame.draw.rect(screen, (40, 62, 54), bounds, border_radius=3)
            draw_kind_icon(
                pygame,
                screen,
                TURN,
                pygame.Rect(bounds.x + 6, bounds.centery - 9, 18, 18),
                color,
            )
            inner.blit_text(
                f"Turn {entry.turn}: {entry.text.removeprefix('Turn for ')}",
                bounds.x + 30,
                bounds.centery - 8,
                size=FONT_SIZE,
                color=color,
            )
            return
        if is_latest or tint > 0:
            alpha = 90 if is_latest else int(55 * tint)
            glow = pygame.Surface(bounds.size, pygame.SRCALPHA)
            glow.fill((255, 214, 102, alpha))
            screen.blit(glow, bounds.topleft)
        if is_latest:
            pygame.draw.rect(screen, (255, 214, 102), bounds, width=1, border_radius=3)
        if entry.seat is not None:
            pygame.draw.rect(
                screen,
                accents(entry.seat),
                (bounds.x, bounds.y + 1, SEAT_BAR, bounds.height - 2),
            )
        icon = pygame.Rect(
            bounds.x + SEAT_BAR + 5, bounds.y + ROW_PAD, ICON_SIZE, ICON_SIZE
        )
        draw_kind_icon(pygame, screen, entry.kind, icon, color)
        ty = bounds.y + ROW_PAD
        text_color = (255, 255, 255) if is_latest else (222, 228, 224)
        for line in row.lines:
            inner.blit_text(
                line, bounds.x + text_x, ty, size=FONT_SIZE, color=text_color
            )
            ty += LINE_HEIGHT
        tx = bounds.right - 6
        for code in reversed(row.thumbs):
            thumb = inner.get_scaled_card_image(code, THUMB_HEIGHT)
            tx -= thumb.get_width()
            ty0 = bounds.centery - thumb.get_height() // 2
            screen.blit(thumb, (tx, ty0))
            pygame.draw.rect(
                screen,
                (200, 210, 205),
                (tx, ty0, thumb.get_width(), thumb.get_height()),
                1,
            )
            tx -= THUMB_GAP

    # -- input --------------------------------------------------------------
    def contains(self, pos) -> bool:
        return self.rect is not None and pos is not None and self.rect.collidepoint(pos)
