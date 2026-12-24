"""Mutable game state for the basic FFTCG engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .cards import Card, card_info

# Sentinel expiry turn for temporary effects that are never removed
# automatically (re-exported by ``abilities``).
NO_EXPIRY = 10**9

# ``AppliedEffect.duration`` values.
CONTINUOUS = "continuous"  # static grant, lasts while its source is in play
END_OF_TURN = "end_of_turn"  # expires in the end-of-turn cleanup it was made in
UNTIL_TURN = "until_turn"  # expires at the end of ``expires_turn``
PERMANENT = "permanent"  # genuine no-expiry temporary effect (``NO_EXPIRY``)


@dataclass(frozen=True)
class AppliedEffect:
    """One effect currently applied to a permanent, with its provenance.

    ``Game.applied_effects`` enumerates these; the same records feed
    ``Game.power_of`` and keyword/element checks, so the UI cannot disagree
    with the rules. Temporary effects are also stored on the permanent
    (``Permanent.effect_records``) when applied, carrying the source that
    applied them; continuous grants are derived on every read.

    ``kind`` is ``"power"`` (signed ``amount`` added to power),
    ``"override"`` (``amount`` replaces printed power), ``"keyword"``
    (``value`` is the keyword), ``"element"`` (``value`` replaces the
    Element) or ``"other"`` (``value`` describes it). ``basis`` explains a
    scaled amount (e.g. ``"1000 x 3 Backups"``).
    """

    kind: str
    amount: int | None = None
    value: str | None = None
    source_name: str | None = None
    source_code: str | None = None
    source_controller: int | None = None
    duration: str = END_OF_TURN
    expires_turn: int | None = None
    applied_turn: int | None = None
    ability: str | None = None
    basis: str | None = None
    # The source card object (identity, not value) for visibility checks;
    # excluded from equality so records compare by what they describe.
    source_card: Card | None = field(default=None, compare=False, repr=False)

    @property
    def source_label(self) -> str:
        """``Name (code)`` of the source, or a generic label."""
        if self.source_name is None:
            return "Unknown source"
        if self.source_code:
            return f"{self.source_name} ({self.source_code})"
        return self.source_name

    @property
    def duration_label(self) -> str:
        """Human-readable expiry derived from ``duration``/``expires_turn``."""
        if self.duration == CONTINUOUS:
            name = self.source_name or "its source"
            return f"Always (while {name} is in play)"
        if self.duration == PERMANENT:
            return "Permanent (no expiry)"
        if self.duration == UNTIL_TURN and self.expires_turn is not None:
            return f"Until end of turn {self.expires_turn}"
        return "Until end of turn"


def expiry_duration(expires_turn: int, applied_turn: int) -> str:
    """Classify an engine expiry turn as an ``AppliedEffect.duration``."""
    if expires_turn == NO_EXPIRY:
        return PERMANENT
    if expires_turn <= applied_turn:
        return END_OF_TURN
    return UNTIL_TURN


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
class GrantedAbility:
    """An activated ability a permanent gained from another card.

    ``ability_id`` names the original Lua ability; ``card`` is the card that
    prints it (for labels). ``free`` waives every cost. Abilities granted
    together share a ``group``; ``Permanent.granted_uses_left[group]`` counts
    the uses left for the whole group (missing = unlimited) and the group is
    removed when it reaches 0. ``expires_turn`` ends it in that turn's
    cleanup. ``source`` is the card whose effect granted it.
    """

    ability_id: str
    card: Card
    expires_turn: int
    free: bool = False
    group: str = ""
    source: Card | None = None

    @property
    def action_id(self) -> str:
        """Engine action id: ``granted:<original ability id>``."""
        return GRANTED_PREFIX + self.ability_id


GRANTED_PREFIX = "granted:"


@dataclass(slots=True)
class _PermanentFields:
    """The state of a :class:`Permanent`."""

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
    # "Does not activate during your next Active Phase" (3-111H Jack): not
    # Freeze; cleared, dull, by its controller's next Active Phase.
    skip_next_activation: bool = False
    # A state-triggered auto-ability of this card is on the stack (CR
    # 11.8.18): it does not trigger again until that one resolves.
    state_trigger_pending: bool = False
    cannot_break_turn: int | None = None
    next_damage_zero_turn: int | None = None
    power_override: int | None = None
    power_override_until: int | None = None
    attack_limit: int | None = None
    must_block_attacker: Permanent | None = None
    abilities_suppressed_turn: int | None = None
    auto_abilities_suppressed: bool = False
    once_per_turn_used: dict[str, int] = field(default_factory=dict)
    # Remaining uses per granted-ability group (see ``GrantedAbility``).
    granted_uses_left: dict[str, int] = field(default_factory=dict)
    named_element: str | None = None
    named_element_turn: int | None = None
    # Granted damage replacements ("X gains 'If X deals damage to a Forward,
    # double the damage'"): (multiplier, min target cost or None, expiry turn).
    damage_multipliers: list[tuple[int, int | None, int]] = field(default_factory=list)
    # "If it is put from the field into the Break Zone this turn, remove it
    # from the game instead": the turn the replacement applies to.
    break_zone_removal_turn: int | None = None
    # (turn, dealer) for every Forward-damage event this permanent took, so
    # "the Forward that took damage from X" can be checked later this turn.
    damaged_by: list[tuple[int, Permanent]] = field(
        default_factory=list, compare=False, repr=False
    )
    # Auto-abilities granted until end of turn: (event name, Lua handler,
    # expiry turn, granting card), e.g. 1-141L "gains 'When X attacks ...'".
    granted_triggers: list[tuple[str, object, int, Card | None]] = field(
        default_factory=list, compare=False, repr=False
    )
    # Activated abilities copied from another card until end of turn
    # (``GrantedAbility``), e.g. 1-102H "gains its Special Ability".
    granted_abilities: list[GrantedAbility] = field(
        default_factory=list, compare=False, repr=False
    )
    # Opus II temporary effects (each lists an applied-effect row and is
    # cleared in the end-of-turn cleanup of its expiry turn):
    # keyword -> turn it is lost ("loses Haste until the end of the turn").
    lost_keywords: dict[str, int] = field(default_factory=dict)
    # Element -> expiry turn: "cannot be chosen by Summons or abilities of the
    # named Element" (2-023H Rubicante).
    unselectable_elements: dict[str, int] = field(default_factory=dict)
    # (turn, amount): "reduce the next damage dealt to it this turn by N".
    next_damage_reduction: list[tuple[int, int]] = field(default_factory=list)
    # Element / Job -> expiry turn: "gains the named Element/Job" (added).
    temporary_elements: dict[str, int] = field(default_factory=dict)
    temporary_jobs: dict[str, int] = field(default_factory=dict)
    # "becomes the named Job until the end of the turn" (replaces its Jobs).
    named_job: str | None = None
    named_job_turn: int | None = None
    # Turn on which its power is doubled (2-103H Kain) and, once that turn's
    # Main Phase 1 begins, the field cards whose continuous power grants
    # predate the doubling (later grants and bonuses are added after it).
    power_double_turn: int | None = None
    power_double_sources: list | None = field(default=None, compare=False, repr=False)
    # Provenance of temporary applied effects (issue #69), appended where
    # they are applied and pruned with the fields they describe. The fields
    # above stay authoritative; records only say who applied what.
    effect_records: list[AppliedEffect] = field(
        default_factory=list, compare=False, repr=False
    )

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


class PlainPermanent(_PermanentFields):
    """A :class:`Permanent` being built: attributes are set directly."""

    __slots__ = ()


_set_attribute = object.__setattr__


class Permanent(_PermanentFields):
    """A card on the field."""

    __slots__ = ()

    def __init__(self, *args, **fields) -> None:
        # Setting ~45 attributes through __setattr__ below would cost more
        # than the rest of putting a card onto the field.
        _set_attribute(self, "__class__", PlainPermanent)
        _PermanentFields.__init__(self, *args, **fields)
        self.__class__ = Permanent

    def __setattr__(self, name: str, value: Any) -> None:
        # The field index lists permanents by what their card's script says,
        # so changing a permanent's card makes every index stale. The engine
        # never does this; tests and tools may.
        if name == "card":
            invalidate_field_indexes()
        _set_attribute(self, name, value)


class HiddenZone(list):
    """A hidden Zone (Hand or Main Deck) that remembers who saw which cards.

    Issue #19 "persist" mode: ``reveal_to(viewer, cards)`` records that seat
    ``viewer`` legally saw those card *instances* in this zone. Knowledge
    lapses for a card as soon as it leaves the zone by any list operation
    (CR 7.4: a card that moves is a new card), so a card that later comes
    back, or a newly drawn copy of the same card, is unknown. Adding cards
    or reordering (CR 7.11.2) never erases what survivors are known.

    Knowledge is per instance and per viewer; it says nothing about slot
    positions. Replacing the whole list (``player.hand = [...]``) starts a
    new zone with no knowledge.
    """

    __slots__ = ("_known",)

    def __init__(self, iterable=()):
        super().__init__(iterable)
        self._known: dict[int, dict[int, Card]] = {}

    def _holds(self, card) -> bool:
        return any(entry is card for entry in self)

    def reveal_to(self, viewer: int, cards) -> None:
        """Seat ``viewer`` now knows these cards while they stay here."""
        known = self._known.setdefault(int(viewer), {})
        for card in cards:
            if self._holds(card):
                known[id(card)] = card

    def known_to(self, viewer) -> frozenset[int]:
        """Ids of the cards in this zone that ``viewer`` knows."""
        known = self._known.get(viewer, {})
        return frozenset(key for key, card in known.items() if self._holds(card))

    def knows(self, viewer, card) -> bool:
        return self._known.get(viewer, {}).get(id(card)) is card

    def _forget(self, cards) -> None:
        if not self._known:
            return  # nobody has seen a card here
        for card in cards:
            if self._holds(card):
                continue  # still here (the instance is listed twice)
            for known in self._known.values():
                if known.get(id(card)) is card:
                    del known[id(card)]

    def pop(self, index=-1):
        card = super().pop(index)
        self._forget([card])
        return card

    def remove(self, value) -> None:
        index = next(
            (i for i, card in enumerate(self) if card is value),
            None,
        )
        if index is None:
            super().remove(value)  # equality fallback; raises if absent
            self._forget([value])
            return
        self.pop(index)

    def clear(self) -> None:
        removed = list(self)
        super().clear()
        self._forget(removed)

    def __delitem__(self, index) -> None:
        removed = self[index] if isinstance(index, slice) else [self[index]]
        super().__delitem__(index)
        self._forget(removed)

    def __setitem__(self, index, value) -> None:
        removed = self[index] if isinstance(index, slice) else [self[index]]
        super().__setitem__(index, value)
        self._forget(removed)

    def __reduce_ex__(self, protocol):
        return (type(self), (list(self),), {"_known": self._known})

    def __setstate__(self, state) -> None:
        self._known = state.get("_known", {})


# Counts changes that make every :class:`FieldIndex` stale at once: a script
# reload, or a new card on an existing permanent.
_field_epoch = 0


def invalidate_field_indexes() -> None:
    """Make every field index rebuild on its next use."""
    global _field_epoch
    _field_epoch += 1


class FieldIndex:
    """What the scripts of one player's field cards declare, by script key.

    Most rules questions are about a script key that no card on the field
    has ("does anything here change the cost of a Summon?"). ``rows`` answers
    them with one dictionary lookup: script key -> the field permanents whose
    script has it, in field order (Forwards, Backups, Monsters). Handlers are
    listed under ``"@<event name>"``. A key that is missing has no cards.

    The index depends only on which cards are on the field, so it is rebuilt
    after a :class:`FieldZone` changes and never after a permanent's own state
    does: readers still check ``abilities_suppressed_turn`` and the like.
    """

    __slots__ = ("registry", "epoch", "rows", "activated", "names")

    def __init__(self) -> None:
        self.registry: Any = None  # the registry it was built with; None: stale
        self.epoch = -1
        self.rows: dict[str, list[Permanent]] = {}
        # (zone name, position, permanent, activated abilities with a handler)
        self.activated: list[tuple[str, int, Permanent, tuple]] = []
        # Card Names no further non-generic Character may have (CR 7.7.3).
        self.names: set[str] = set()

    def __reduce__(self):
        return (FieldIndex, ())  # a copy starts stale and rebuilds itself

    def build(self, player: PlayerState, registry: Any) -> None:
        rows: dict[str, list[Permanent]] = {}
        activated = []
        names: set[str] = set()
        for zone in _FIELD_ZONES:
            for position, permanent in enumerate(getattr(player, zone)):
                card = permanent.card
                info = card_info(card, registry)
                for key in info.keys:
                    found = rows.get(key)
                    if found is None:
                        rows[key] = [permanent]
                    else:
                        found.append(permanent)
                if info.activations:
                    activated.append((zone, position, permanent, info.activations))
                if not card.multicard and card.card_type != "Summon":
                    names |= info.names
        self.rows = rows
        self.activated = activated
        self.names = names
        self.registry = registry
        self.epoch = _field_epoch


def field_index(player: PlayerState, registry: Any) -> FieldIndex:
    """``player``'s up-to-date :class:`FieldIndex` for ``registry``."""
    try:
        index = player._field_index
    except AttributeError:
        index = player.field_index  # creates it
    if index.registry is not registry or index.epoch != _field_epoch:
        index.build(player, registry)
    return index


class FieldZone(list):
    """Forwards, Backups or Monsters: a list that tells its player's
    :class:`FieldIndex` when its cards change."""

    __slots__ = ("field_index",)

    def __init__(self, iterable=(), index: FieldIndex | None = None) -> None:
        super().__init__(iterable)
        self.field_index = index if index is not None else FieldIndex()
        self.field_index.registry = None

    def append(self, value) -> None:
        list.append(self, value)
        self.field_index.registry = None

    def extend(self, values) -> None:
        list.extend(self, values)
        self.field_index.registry = None

    def insert(self, position, value) -> None:
        list.insert(self, position, value)
        self.field_index.registry = None

    def pop(self, position=-1):
        self.field_index.registry = None
        return list.pop(self, position)

    def remove(self, value) -> None:
        self.field_index.registry = None
        list.remove(self, value)

    def clear(self) -> None:
        self.field_index.registry = None
        list.clear(self)

    def sort(self, **options) -> None:
        self.field_index.registry = None
        list.sort(self, **options)

    def reverse(self) -> None:
        self.field_index.registry = None
        list.reverse(self)

    def __setitem__(self, position, value) -> None:
        self.field_index.registry = None
        list.__setitem__(self, position, value)

    def __delitem__(self, position) -> None:
        self.field_index.registry = None
        list.__delitem__(self, position)

    def __iadd__(self, values):
        self.extend(values)
        return self

    def __imul__(self, count):
        self.field_index.registry = None
        return list.__imul__(self, count)

    def __reduce_ex__(self, protocol):
        # Zones of one player share its index, in a copy too.
        return (type(self), (list(self),), {"field_index": self.field_index})

    def __setstate__(self, state) -> None:
        self.field_index = state["field_index"]
        self.field_index.registry = None


_HIDDEN_ZONES = ("deck", "hand")
_FIELD_ZONES = ("forwards", "backups", "monsters")


@dataclass
class PlayerState:
    name: str
    deck: list[Card] = field(default_factory=HiddenZone)
    hand: list[Card] = field(default_factory=HiddenZone)
    forwards: list[Permanent] = field(default_factory=list)
    backups: list[Permanent] = field(default_factory=list)
    monsters: list[Permanent] = field(default_factory=list)
    break_zone: list[Card] = field(default_factory=list)
    damage_zone: list[Card] = field(default_factory=list)
    removed_from_game: list[Card] = field(default_factory=list)

    def __setattr__(self, name, value) -> None:
        # Hand and deck always track per-viewer knowledge (issue #19).
        if name in _HIDDEN_ZONES:
            if not isinstance(value, HiddenZone):
                value = HiddenZone(value)
        elif name in _FIELD_ZONES:
            index = self.field_index
            if type(value) is not FieldZone or value.field_index is not index:
                value = FieldZone(value, index)
            index.registry = None
        super().__setattr__(name, value)

    @property
    def field_index(self) -> FieldIndex:
        """This player's index; read it through :func:`field_index`."""
        try:
            return self.__dict__["_field_index"]
        except KeyError:
            index = self.__dict__["_field_index"] = FieldIndex()
            return index

    def reveal(self, zone: str, viewers, cards=None) -> None:
        """Seats ``viewers`` legally see ``cards`` (default: all) in ``zone``."""
        hidden = getattr(self, zone)
        cards = list(hidden) if cards is None else list(cards)
        for viewer in viewers:
            hidden.reveal_to(viewer, cards)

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
    # End Phase hand-size discard (CR 9.5.1.2) awaiting the turn player's
    # choice; turn cleanup resumes once it is made.
    hand_discard_pending: bool = False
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
