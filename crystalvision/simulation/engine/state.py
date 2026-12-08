"""Mutable game state for the basic FFTCG engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .cards import Card


class Phase(str, Enum):
    ACTIVE = "active"
    DRAW = "draw"
    MAIN_1 = "main_1"
    ATTACK = "attack"
    MAIN_2 = "main_2"
    END = "end"


class Step(str, Enum):
    ATTACK_DECLARATION = "attack_declaration"
    ATTACK_RESPONSE = "attack_response"
    BLOCKER_DECLARATION = "blocker_declaration"
    BLOCK_RESPONSE = "block_response"
    DAMAGE_RESOLUTION = "damage_resolution"


@dataclass
class Permanent:
    """A card on the field."""

    card: Card
    dull: bool = False
    entered_turn: int = 0
    attacked_turn: int | None = None
    attacks_this_turn: int = 0
    damage: int = 0
    power_bonus: int = 0
    temporary_keywords: dict[str, int] = field(default_factory=dict)
    temporary_forward: bool = False
    forward_expires_end_of_turn: bool = False
    forward_restore_zone: list | None = None
    abilities_used_turn: int | None = None
    frozen: bool = False
    cannot_break_turn: int | None = None
    next_damage_zero_turn: int | None = None
    power_override: int | None = None
    power_override_until: int | None = None
    attack_limit: int | None = None
    must_block_attacker: Permanent | None = None
    abilities_suppressed_turn: int | None = None
    auto_abilities_suppressed: bool = False
    once_per_turn_used: dict[str, int] = field(default_factory=dict)
    named_element: str | None = None
    named_element_turn: int | None = None

    @property
    def power(self) -> int:
        return (
            self.power_override if self.power_override is not None else self.card.power
        ) + self.power_bonus

    @property
    def broken(self) -> bool:
        # Only Forwards are broken for having no power: Backups and many
        # Monsters print no power at all (power 0). Cards with power are
        # broken once damage reaches it.
        if self.power <= 0:
            return self.is_forward
        return self.damage >= self.power

    @property
    def is_forward(self) -> bool:
        return self.card.card_type == "Forward" or self.temporary_forward

    @property
    def is_backup(self) -> bool:
        return self.card.card_type == "Backup" and not self.temporary_forward

    @property
    def category(self) -> tuple[str, ...]:
        return self.card.categories

    def __repr__(self) -> str:
        state = "dull" if self.dull else "active"
        return f"<{self.card.code} {self.card.name} ({state})>"


@dataclass
class PlayerState:
    name: str
    deck: list[Card] = field(default_factory=list)
    hand: list[Card] = field(default_factory=list)
    forwards: list[Permanent] = field(default_factory=list)
    backups: list[Permanent] = field(default_factory=list)
    monsters: list[Permanent] = field(default_factory=list)
    break_zone: list[Card] = field(default_factory=list)
    damage_zone: list[Card] = field(default_factory=list)
    removed_from_game: list[Card] = field(default_factory=list)

    def draw(self, amount: int = 1) -> list[Card]:
        drawn = []
        for _ in range(amount):
            if not self.deck:
                break
            drawn.append(self.deck.pop(0))
            self.hand.append(drawn[-1])
        return drawn

    def take_damage(self) -> Card | None:
        if not self.deck:
            return None
        card = self.deck.pop(0)
        self.damage_zone.append(card)
        return card

    @property
    def damage(self) -> int:
        return len(self.damage_zone)

    def active_forwards(self) -> list[Permanent]:
        return [forward for forward in self.forwards if not forward.dull]

    def active_backups(self) -> list[Permanent]:
        return [backup for backup in self.backups if not backup.dull]


@dataclass
class GameState:
    players: list[PlayerState]
    turn: int = 1
    turn_player: int = 0
    phase: Phase = Phase.ACTIVE
    step: Step | None = None
    attacker: Permanent | None = None
    blocker: Permanent | None = None
    party: list[Permanent] = field(default_factory=list)
    # Seat holding priority in the attack/block response windows, and the
    # seats that passed since the last action taken in that window.
    response_player: int | None = None
    response_passed: set[int] = field(default_factory=set)
    # Summons/abilities waiting to resolve, bottom first (CR 11.1, LIFO).
    stack: list = field(default_factory=list)
    # Turn player's pass-through shortcut: ("attack", action), ("end_turn",)
    # or ("no_attack",); cleared whenever any Summon/ability is used.
    intent: tuple | None = None
    winner: int | None = None
    draw: bool = False
    log: list[str] = field(default_factory=list)

    @property
    def block_response_player(self) -> int | None:
        """Backward-compatible alias for :attr:`response_player`."""
        return self.response_player

    @block_response_player.setter
    def block_response_player(self, value: int | None) -> None:
        self.response_player = value

    @property
    def block_response_passed(self) -> set[int]:
        """Backward-compatible alias for :attr:`response_passed`."""
        return self.response_passed

    @block_response_passed.setter
    def block_response_passed(self, value: set[int]) -> None:
        self.response_passed = value

    @property
    def opponent(self) -> int:
        return 1 - self.turn_player

    def active_player(self) -> PlayerState:
        return self.players[self.turn_player]

    def record(self, message: str) -> None:
        self.log.append(f"[turn {self.turn}] {message}")
