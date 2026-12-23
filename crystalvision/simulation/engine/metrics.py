"""Player-facing table metrics for the pygame board (issue #114).

Pure functions over a :class:`~crystalvision.simulation.engine.state.GameState`
(or anything shaped like one); no pygame and no rules logic, so they are cheap
to test and the renderer stays a thin drawing layer. Nothing here changes the
game.

What may be shown, and to whom (CR ver.3.3 7.6-7.13):

* Zone sizes (Hand, Main Deck, Break Zone, Damage Zone, Backups) are public
  counts for every seat.
* Damage taken and damage left before losing are public (the Damage Zone is
  face up).
* Backup CP is read from public information only: a Backup that is not
  dulled can produce CP. Discarding cards for CP is not counted, and the
  engine keeps no per-turn "CP generated" total, so none is shown.
* **EX Burst odds** (``ex_in_deck`` / ``ex_percent``) are computed for the
  viewer's *own* Main Deck only (or for every seat in the explicit
  ``reveal_all`` debug mode). A player knows their own deck list and has seen
  every card that left it, so "EX Bursts still in the deck / cards still in
  the deck" is information they are allowed to have. Only a count is derived:
  the identity and the order of any Main Deck card never leave this module,
  and the opponent's deck composition is never shown.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .state import Phase, Step

DEFAULT_DAMAGE_TO_LOSE = 7
DEFAULT_MAX_BACKUPS = 5

# Turn structure shown by the phase tracker (CR 8.2): label per phase.
PHASE_ORDER = (
    (Phase.ACTIVE, "Active"),
    (Phase.DRAW, "Draw"),
    (Phase.MAIN_1, "Main 1"),
    (Phase.ATTACK, "Attack"),
    (Phase.MAIN_2, "Main 2"),
    (Phase.END, "End"),
)
PHASE_LABELS = dict(PHASE_ORDER)

# Attack sub-steps, shown on the Attack chip while an attack is in progress.
STEP_LABELS = {
    Step.ATTACK_DECLARATION: "Declare",
    Step.ATTACK_RESPONSE: "Respond",
    Step.BLOCKER_DECLARATION: "Block",
    Step.BLOCK_RESPONSE: "Respond",
    Step.DAMAGE_RESOLUTION: "Damage",
}


@dataclass(frozen=True)
class SeatMetrics:
    """Counts for one seat, as the viewer is allowed to know them.

    ``ex_in_deck`` / ``ex_total`` / ``ex_percent`` are ``None`` when the
    viewer may not know them (see :func:`ex_burst_visible`).
    """

    seat: int
    name: str
    hand: int
    deck: int
    break_zone: int
    damage: int
    damage_to_lose: int
    backups_active: int
    backups_total: int
    ex_in_deck: int | None = None
    ex_total: int | None = None
    ex_percent: float | None = None

    @property
    def damage_left(self) -> int:
        """Damage this seat can still take before losing (never negative)."""
        return max(0, self.damage_to_lose - self.damage)

    @property
    def cp_ready(self) -> int:
        """CP the active Backups can produce right now (1 each)."""
        return self.backups_active

    @property
    def ex_known(self) -> bool:
        return self.ex_percent is not None


def ex_burst_visible(
    seat: int, viewer: int | None, reveal_mode: str = "forget"
) -> bool:
    """Whether ``viewer`` may see ``seat``'s EX Burst odds.

    Only the owner knows their deck list; "all" is the explicit debug mode
    that already shows both Main Decks.
    """
    if reveal_mode == "all":
        return True
    return viewer is not None and viewer == seat


def ex_burst_odds(deck: Sequence[Any]) -> tuple[int, int, float | None]:
    """``(EX Bursts, cards, percent)`` for a Main Deck; percent is 0-100.

    Only counts: the caller never receives a card, an identity or an order.
    ``percent`` is ``None`` for an empty deck (nothing left to draw or take).
    """
    total = len(deck)
    burst = sum(1 for card in deck if getattr(card, "ex_burst", False))
    return burst, total, (100.0 * burst / total if total else None)


def seat_metrics(
    state,
    seat: int,
    *,
    viewer: int | None = 0,
    reveal_mode: str = "forget",
    damage_to_lose: int = DEFAULT_DAMAGE_TO_LOSE,
) -> SeatMetrics:
    """Metrics for ``seat`` as ``viewer`` may know them."""
    player = state.players[seat]
    ex_in_deck = ex_total = ex_percent = None
    if ex_burst_visible(seat, viewer, reveal_mode):
        ex_in_deck, ex_total, ex_percent = ex_burst_odds(player.deck)
    backups = list(player.backups)
    return SeatMetrics(
        seat=seat,
        name=player.name,
        hand=len(player.hand),
        deck=len(player.deck),
        break_zone=len(player.break_zone),
        damage=len(player.damage_zone),
        damage_to_lose=damage_to_lose,
        backups_active=sum(1 for backup in backups if not backup.dull),
        backups_total=len(backups),
        ex_in_deck=ex_in_deck,
        ex_total=ex_total,
        ex_percent=ex_percent,
    )


def format_percent(percent: float | None) -> str:
    """ "13%" style text; "0%" for none, "-" when there is no deck left."""
    if percent is None:
        return "-"
    return f"{percent:.0f}%"


def ex_burst_text(metrics: SeatMetrics) -> str | None:
    """ "EX 4/30 13%" for the viewer's own deck, else ``None`` (not allowed)."""
    if metrics.ex_total is None:
        return None
    return f"EX {metrics.ex_in_deck}/{metrics.ex_total} {format_percent(metrics.ex_percent)}"


def phase_label(state) -> str:
    """Phase name as the phase tracker spells it ("Main 1"), plus attack step."""
    label = PHASE_LABELS.get(state.phase, str(state.phase.value))
    step = getattr(state, "step", None)
    if step is not None:
        label += f" / {STEP_LABELS.get(step, step.value)}"
    return label


def turn_header(state) -> str:
    """One consistent status line: turn number, whose turn, phase, priority.

    ``Turn 3 - Player's turn - Main 1 - priority: X - stack N``; a finished
    game ends with the result instead of the turn owner.
    """
    parts = [f"Turn {state.turn}"]
    owner = state.players[state.turn_player].name
    parts.append(f"{owner}'s turn")
    parts.append(phase_label(state))
    priority = getattr(state, "response_player", None)
    if priority is not None and state.winner is None:
        parts.append(f"priority: {state.players[priority].name}")
    stack = getattr(state, "stack", None)
    if stack:
        parts.append(f"stack {len(stack)}")
    if state.winner is not None:
        parts.append(f"{state.players[state.winner].name} wins")
    elif state.draw:
        parts.append("Draw")
    return " - ".join(parts)
