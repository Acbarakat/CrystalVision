"""Player actions for the basic FFTCG engine."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Payment:
    """How a cost is paid.

    ``backups`` are indices into the player's backup row (each produces one CP
    of that Backup's element). ``discards`` are indices into the player's hand
    (each produces one CP of any element).
    """

    backups: tuple[int, ...] = ()
    discards: tuple[int, ...] = ()
    special_discard: int | None = None

    def __bool__(self) -> bool:
        return bool(self.backups or self.discards or self.special_discard is not None)


@dataclass(frozen=True)
class PlayCard:
    hand_index: int
    payment: Payment = field(default_factory=Payment)


@dataclass(frozen=True)
class Attack:
    forward_index: int


@dataclass(frozen=True)
class Block:
    forward_index: int


@dataclass(frozen=True)
class Pass:
    """Pass priority (decline to block, or leave the attack phase)."""


@dataclass(frozen=True)
class EndTurn:
    """Move to the next player's turn."""


Action = PlayCard | Attack | Block | Pass | EndTurn
