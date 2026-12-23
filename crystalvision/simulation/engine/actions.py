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
    # Hand card discarded to pay a generic "discard 1 card from your hand"
    # ability cost (any card; it produces no CP).
    cost_discard: int | None = None
    # Forward index put into the Break Zone for a "put 1 Forward into the
    # Break Zone" cost.
    sacrifice_forward: int | None = None
    # ``(zone, index)`` of the active Character dulled for a "dull 1 active
    # <Card Name>" cost; ``zone`` is ``"forwards"`` or ``"backups"``.
    dull_character: tuple[str, int] | None = None

    def __bool__(self) -> bool:
        return bool(
            self.backups
            or self.discards
            or self.spent_cp
            or self.special_discard is not None
            or self.sacrifice_backup is not None
            or self.cost_discard is not None
            or self.sacrifice_forward is not None
            or self.dull_character is not None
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
    # "You may use <this>'s special ability by discarding an Earth Summon
    # instead" (2-094H): (card type, element) also accepted for the discard.
    special_discard_alt: tuple[str | None, str | None] | None = None
    sacrifice_backup: bool = False
    # Generic "discard 1 card from your hand" cost; with
    # ``discard_cost_name`` the card must have that name.
    discard_cost: bool = False
    discard_cost_name: str | None = None
    # Backup index that may not be sacrificed ("1 Backup other than <this>").
    excluded_sacrifice: int | None = None
    # "put 1 Forward into the Break Zone" cost.
    sacrifice_forward: bool = False
    # "dull 1 active <Card Name>" cost.
    dull_character_name: str | None = None
    # "You can only pay with <Element> Backup CP": every CP must come from a
    # Backup of that Element (any declared Element); no discards (3-046H).
    cp_backup_element: str | None = None
    # 《X》 cost: ``required_total`` is the fixed CP part; the payment may spend
    # any number of additional CP (X). ``x_max`` only bounds headless
    # enumeration; explicit payments may declare any X.
    x_cost: bool = False
    x_max: int | None = None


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


@dataclass(frozen=True)
class DiscardToHandLimit:
    """End Phase hand-size discard (CR 9.5.1.2), chosen by the turn player.

    ``hand_indices`` (sorted, distinct) names exactly the cards above the hand
    limit that are put into the Break Zone. A special action: no stack.
    """

    hand_indices: tuple[int, ...]


Action = PlayCard | Attack | PartyAttack | Block | Pass | EndTurn | DiscardToHandLimit
