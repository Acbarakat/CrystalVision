"""Player actions for the basic FFTCG engine."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Payment:
    """How a cost is paid.

    ``backups`` and ``discards`` declare the sources that produce CP.
    ``backup_elements`` / ``discard_elements`` declare the element produced by
    each source. Discards produce two CP each. ``spent_cp`` selects exactly
    which generated CP pays the cost; any unselected CP expires.
    """

    backups: tuple[int, ...] = ()
    discards: tuple[int, ...] = ()
    backup_elements: tuple[str, ...] = ()
    discard_elements: tuple[str, ...] = ()
    spent_cp: tuple[str, ...] = ()
    special_discard: int | None = None
    sacrifice_backup: int | None = None

    def __bool__(self) -> bool:
        return bool(
            self.backups
            or self.discards
            or self.spent_cp
            or self.special_discard is not None
            or self.sacrifice_backup is not None
        )


@dataclass(frozen=True)
class PaymentSpec:
    """CP and non-CP payment requirements for one declared action."""

    required_total: int
    required_elements: tuple[str, ...] = ()
    excluded_hand: int | None = None
    excluded_backup: int | None = None
    special_discard_code: str | None = None
    special_discard_name: str | None = None
    sacrifice_backup: bool = False


@dataclass(frozen=True)
class PlayCard:
    hand_index: int
    payment: Payment | None = None


@dataclass(frozen=True)
class Attack:
    forward_index: int


@dataclass(frozen=True)
class PartyAttack:
    """Declare a party attack with two or more active Forwards (CR 10.1.2)."""

    forward_indices: tuple[int, ...]


@dataclass(frozen=True)
class Block:
    forward_index: int


@dataclass(frozen=True)
class Pass:
    """Pass priority (decline to block, or leave the attack phase)."""


@dataclass(frozen=True)
class EndTurn:
    """Move to the next player's turn."""


Action = PlayCard | Attack | PartyAttack | Block | Pass | EndTurn
