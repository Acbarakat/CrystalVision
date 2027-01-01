"""Small, typed hooks for FFTCG card abilities.

Card definitions stay in the CSV. This module registers executable Python
handlers by card code; a declarative effect format can be layered on later
without changing the event and stack interface.
"""

from __future__ import annotations

import re
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Callable, NamedTuple, Sequence, TypeAlias

from .actions import Payment
from .cards import Card, card_info
from .draws import shuffle
from .state import (
    GRANTED_PREFIX,
    NO_EXPIRY,
    AppliedEffect,
    GrantedAbility,
    Later,
    Permanent,
    expiry_duration,
    field_index,
)

if TYPE_CHECKING:
    from .rules import CpSources, Game
    from .scripting import LuaActivatedAbility, LuaCardRegistry
    from .state import PlayerState

try:
    from .scripting import get_registry as _get_registry
except ImportError:  # lupa (simulation group) is not installed: no card scripts
    _get_registry = None


@dataclass(frozen=True)
class PermanentRef:
    """Stable-enough reference to a field permanent for one action window."""

    player: int
    zone: str
    index: int


@dataclass(frozen=True)
class CardEnteredField:
    """``source`` entered the field (``player`` is the turn player).

    ``controller`` is the player it entered under and ``from_zone`` where it
    came from (``"hand"``, ``"deck"``, ``"break_zone"``, ...; ``None`` when
    unknown) for "enters your field other than from your hand" (2-015H).
    """

    player: int
    source: Permanent
    controller: int | None = None
    # Zone it entered from when an effect put it onto the field ("enters the
    # field from the Break Zone", 3-082R); None for a hand play.
    from_zone: str | None = None


@dataclass(frozen=True)
class MainPhaseStart:
    """The turn player's Main Phase 1 has begun (CR 9.3)."""

    player: int


@dataclass(frozen=True)
class CardAttacked:
    player: int
    source: Permanent
    party: bool = False


@dataclass(frozen=True)
class AttackPhaseStart:
    """The turn player's Attack Phase has begun (CR 9.4.1)."""

    player: int


@dataclass(frozen=True)
class CardBlocked:
    """``source`` blocked the attack (CR 10.1.3).

    ``player`` controls the blocker; ``attacker`` is the (first) attacking
    Forward and ``attackers`` every attacking Forward of a party, all of
    which are blocked. ``on_block`` triggers for the blocker, ``on_blocked``
    for each blocked attacker.
    """

    player: int
    source: Permanent
    attacker: Permanent
    attackers: tuple[Permanent, ...] = ()

    def blocked(self, permanent: Permanent) -> bool:
        """Whether ``permanent`` is one of the blocked attacking Forwards."""
        return permanent is self.attacker or any(
            member is permanent for member in self.attackers
        )


@dataclass(frozen=True)
class CardDamagedOpponent:
    player: int
    source: Permanent


@dataclass(frozen=True)
class PlayerReceivedDamage:
    player: int


@dataclass(frozen=True)
class SummonCast:
    player: int
    card: Card


@dataclass(frozen=True)
class CardLeftField:
    """A permanent was put from the field into a zone (CR 11.8.16).

    `broken` is True when it broke; `zone` is the destination zone;
    `was_backup`/`was_monster`/`was_forward` describe what it was.
    """

    player: int
    source: Permanent
    card: Card
    zone: str = "break_zone"
    broken: bool = False
    was_backup: bool = False
    was_monster: bool = False
    was_forward: bool = False
    # For breaks by a Summon or ability: its kind ("summon", "ability",
    # "special") and controller (2-041H Doctor Cid "broken by your
    # opponent's Summon or ability"); None for rule processes and battle.
    cause_kind: str | None = None
    cause_controller: int | None = None


@dataclass(frozen=True)
class CardChosen:
    """A permanent was chosen by a Summon or ability (CR 11.8 "when chosen").

    ``player`` controls the chosen permanent; ``chooser`` controls the Summon
    or ability that chose it. Resolved immediately by
    :func:`notify_chosen`, so it is not part of :data:`GameEvent`.
    """

    player: int
    source: Permanent
    chooser: int
    by: Permanent | Card | None = None
    # The declaration of the choosing Summon/ability (its effect can be
    # cancelled through it, 3-045R Qun'mi).
    declaration: Any = None


GameEvent: TypeAlias = (
    CardEnteredField
    | MainPhaseStart
    | CardAttacked
    | AttackPhaseStart
    | CardBlocked
    | CardDamagedOpponent
    | PlayerReceivedDamage
    | SummonCast
    | CardLeftField
)


@dataclass(frozen=True)
class ActivateAbility:
    """Activate a registered ability and choose its target in one action."""

    ability_id: str
    source: PermanentRef
    target: PermanentRef | None
    payment: Payment | None = None


TargetSelector: TypeAlias = Callable[
    ["Game", int, Permanent, tuple[PermanentRef, ...]], PermanentRef | None
]
MultiTargetSelector: TypeAlias = Callable[
    ["Game", int, "Permanent | Card", tuple[PermanentRef, ...], int, int],
    "tuple[PermanentRef, ...] | list[PermanentRef]",
]
AbilityEffect: TypeAlias = Callable[["Game", int, Permanent, PermanentRef | None], None]


@dataclass(frozen=True)
class AbilityDefinition:
    id: str
    card_code: str
    trigger: type[GameEvent] | None = None
    cp_cost: tuple[str, ...] = ()
    dull_source: bool = False
    target_forwards: bool = False
    trigger_source_only: bool = True
    effect: AbilityEffect | None = None


@dataclass(frozen=True)
class PendingAbility:
    definition: AbilityDefinition
    controller: int
    source: Permanent
    event: GameEvent | None
    target: PermanentRef | None = None
    lua_handler: Any = None


EVENT_NAMES = {
    CardEnteredField: "enter_field",
    MainPhaseStart: "main_phase_1_start",
    CardAttacked: "attack",
    AttackPhaseStart: "attack_phase_start",
    CardBlocked: "block",
    CardDamagedOpponent: "damage_opponent",
    PlayerReceivedDamage: "receive_damage",
    SummonCast: "summon_cast",
    CardLeftField: "leave_field",
}


# ``AppliedEffect.value`` labels for "other" temporary effects.
CANNOT_BE_BROKEN = "Cannot be broken"
NEXT_DAMAGE_ZERO = "Next damage becomes 0"
DAMAGE_MULTIPLIER = "Damage replacement"
REMOVE_INSTEAD_OF_BREAK_ZONE = "Removed from the game instead of Break Zone"
ATTACK_LIMIT = "Attack limit"
MUST_BLOCK = "Must block"
LOSES_ABILITIES = "Loses all abilities"
TEMPORARY_FORWARD = "Is also a Forward"
GRANTED_AUTO = "Gains auto-ability"
GRANTED_SPECIAL = "Gains Special Ability"


_EVENT_FOR_HANDLER_KEY = {"on_enter": "enter_field", "on_leave_field": "leave_field"}

# Temporary keyword (``LuaTarget.grant_keyword``): the permanent cannot be
# chosen by any Summon or ability until the grant expires; read by
# ``Game.is_protected_from``.
CANNOT_BE_CHOSEN = "Cannot Be Chosen"
# Same, but only by the opponent's Summons and abilities (2-103H Kain,
# 3-029R Edward, 3-051R Eight).
CANNOT_BE_CHOSEN_BY_OPPONENT = "Cannot Be Chosen By Opponent"
# "cannot be chosen by Summons during this turn" (3-103H Gilgamesh): any
# player's Summons, not abilities.
CANNOT_BE_CHOSEN_BY_SUMMONS = "Cannot Be Chosen By Summons"
# "If possible, it must block this turn" (3-014C Cinque): any attacker.
MUST_BLOCK_THIS_TURN = "Must Block"
# "loses its Jobs until the end of the turn" (3-100L Exdeath).
LOSES_JOBS = "Loses Jobs"
# "can only be blocked by a Forward with a cost inferior or equal to its own"
# (2-070R Shemhazai); read by ``Game._member_allows_block``.
BLOCKED_ONLY_BY_COST_OR_LESS = "Blocked Only By Cost Or Less"
# ``AppliedEffect.value`` labels for the Opus II temporary fields.
LOSES_KEYWORD = "Loses keyword"
UNSELECTABLE_BY_ELEMENT = "Cannot be chosen by Element"
NEXT_DAMAGE_REDUCTION = "Next damage reduced"
GAINS_JOB = "Gains Job"
BECOMES_JOB = "Becomes Job"
POWER_DOUBLES = "Power doubles"


def _source_card(source) -> Card | None:
    if isinstance(source, Permanent):
        return source.card
    if isinstance(source, Card):
        return source
    return None


def _source_label(source) -> str:
    card = _source_card(source)
    if card is None:
        return "Card effect"
    return f"{card.code} {card.name}"


def _permanent_label(permanent: Permanent) -> str:
    card = permanent.card
    return f"{card.code} {card.name} ({card.card_type})"


def _ability_name(source) -> str:
    """Best printed Special name or printed cost clause available for logging."""
    card = _source_card(source)
    if card is None:
        return "card effect"
    return _printed_ability_name(card.text or "")


@lru_cache(maxsize=None)  # one entry per printed text
def _printed_ability_name(printed: str) -> str:
    match = re.search(r"\[\[s\]\](.*?)\[\[/\]\]", printed, re.DOTALL)
    if match and match.group(1).strip():
        return match.group(1).strip()

    for segment in re.split(r"\[\[br\]\]|\n", printed):
        if ":" not in segment:
            continue
        clause = segment.split(":", 1)[0].strip()
        special_prefix = re.match(r"\[\[s\]\].*?\[\[/\]\]\s*", clause, re.DOTALL)
        if special_prefix:
            clause = clause[special_prefix.end() :].strip()
        return clause or "activated ability"
    return "activated ability"


def card_names(card: Card) -> frozenset[str]:
    """Every Card Name ``card`` has, lower-cased.

    The printed name (and each half of a ``A/B`` name) plus the names its
    script declares in ``also_named``: printed "<X> is also [Card Name (Y)]
    in all situations" (3-034H Genesis Avatar). The one name query behind
    searches, "if you control", "other than", one-per-name and Special
    discards. Worked out once per card (:class:`~.cards.CardInfo`).
    """
    return card_info(card, _lua_registry()).names


def _card_name_matches(card: Card, wanted: str) -> bool:
    return wanted.strip().lower() in card_names(card)


def share_card_name(card: Card, other: Card) -> bool:
    """Whether two cards have a Card Name in common (aliases included)."""
    return not card_names(card).isdisjoint(card_names(other))


_ZONES_FOR_KIND = {
    "forward": ("forwards",),
    "backup": ("backups",),
    "monster": ("monsters",),
    "character": ("forwards", "backups", "monsters"),
}


def _spec_get(spec: Any, key: str) -> Any:
    """Read a key from a Lua table or a Python mapping (missing -> None)."""
    if spec is None:
        return None
    try:
        return spec[key]
    except (KeyError, IndexError, TypeError):
        return None


def _spec_strings(value: Any) -> tuple[str, ...]:
    """Normalize a string or a Lua/Python list of strings."""
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    if hasattr(value, "values"):
        value = value.values()
    return tuple(str(item) for item in value)


def _spec_to_dict(spec: Any) -> dict:
    """A shallow Python dict copy of a Lua / Python spec table."""
    if spec is None:
        return {}
    if isinstance(spec, dict):
        return dict(spec)
    if hasattr(spec, "items"):
        return {str(key): value for key, value in spec.items()}
    raise ValueError(f"Not a spec table: {spec!r}")


_SPEC_KEYS = (
    "kind",
    "scope",
    "element",
    "min_cost",
    "max_cost",
    "dull",
    "attacking",
    "blocking",
    "name",
    "exclude_name",
    "job",
    "category",
    "exclude_self",
)


def _all_jobs() -> list[str]:
    """Every printed Job in the card database, sorted (for "Name 1 Job")."""
    global _JOBS
    if _JOBS is None:
        from .cards import load_card_database

        _JOBS = sorted(
            {
                card.job.strip()
                for card in load_card_database().cards.values()
                if card.job and card.job.strip() not in ("", "―", "-")
            }
        )
    return _JOBS


_JOBS: list[str] | None = None


def sequential_target_selection(
    game: Game,
    controller: int,
    source: Permanent | Card,
    refs: tuple[PermanentRef, ...],
    min_count: int,
    max_count: int,
) -> tuple[PermanentRef, ...]:
    """Default multi-target chooser built on the single ``target_selector``.

    Picks one target at a time from the remaining legal refs. A ``None``
    pick stops early once ``min_count`` targets are chosen. Headless play
    (``_first_target``) therefore takes the first legal targets in order.
    """
    chosen: list[PermanentRef] = []
    remaining = list(refs)
    selector = game.ability_resolver.target_selector
    while remaining and len(chosen) < max_count:
        picked = selector(game, controller, source, tuple(remaining))
        if picked is None:
            if len(chosen) >= min_count:
                break
            raise ValueError("A required target was not chosen")
        if picked not in remaining:
            raise ValueError(f"Target selection must choose a legal target: {picked!r}")
        chosen.append(picked)
        remaining.remove(picked)
    return tuple(chosen)


class ChoiceError(Exception):
    """A human's or a model's choice failed, so the error must be shown.

    Raised by a selector. It also stops a declaration, where other errors leave
    the choice to resolution: such a player is never quietly asked again.
    """


class TargetBudgetError(ChoiceError):
    """A player who must not be asked again quietly went over a total cost limit."""


#: Set while a multi-target selector is asked; read with :func:`target_budget`
_TARGET_BUDGET: ContextVar = ContextVar("target_budget", default=None)


def target_budget() -> int | None:
    """The total cost that the targets being chosen may not exceed, or None.

    For a multi-target selector that answers to a human or a model and so must
    not go over it (2-077L). Any other selector may: it is then asked again.
    """
    return _TARGET_BUDGET.get()


class EffectCancelled(Exception):
    """Every declared target is invalid at resolution: nothing happens (11.11.2)."""


class DeclaredPick(NamedTuple):
    """One target choice a Summon/ability made when it went on the stack.

    ``permanents`` is empty when nothing could be chosen, and ``None`` when the
    choice could not be declared and is made live on resolution.
    """

    permanents: tuple[Permanent, ...] | None
    notify: bool = False  # a single "choose" that fires "when chosen" triggers
    # A required "choose" (not "up to") found no legal target (CR 11.8.4).
    unfulfilled: bool = False
    # Not a choice: the Characters a locked-set effect applies to, fixed
    # when the ability went on the stack (CR 11.12.4.2, ``all_matching``
    # with ``snapshot``). Never targets, never "chosen".
    snapshot: bool = False


class TargetDeclaration:
    """Targets chosen as a Summon/ability is put on the stack (CR v3.3).

    A "choose" is declared while the Summon is cast (11.3.3) or the ability is
    used or placed (11.6.5, 11.7.5, 11.8.9), so the opponent sees it and can
    respond before it resolves (11.1.6). Resolution only re-checks that the
    declared targets are still valid, never choosing again (11.11.2); a
    choice that was not declared is made on resolution (11.11.5.1).

    Choices are recorded in call order while the effect runs on a copy of the
    game (:meth:`Game.declare_targets`), then replayed in the same order when
    the real effect resolves.
    """

    CLONE_FIELDS = (
        "picks",
        "modes",
        "cards",
        "card_selector",
        "recording",
        "_cursor",
        "_mode_cursor",
        "_card_cursor",
        "cancelled",
    )

    def __init__(self) -> None:
        self.picks: list[DeclaredPick] = []
        # "Select 1 of the N following actions": 0-based mode per select_mode.
        self.modes: list[int] = []
        # Cards chosen in a Break Zone ("Choose 1 Forward from your Break
        # Zone"): a choose, so declared too (11.3.3, 11.8.9). Card objects are
        # shared with the copy the effect is recorded on.
        self.cards: list[Card] = []
        # While recording: ``(candidates, requirement) -> Card | None``
        # asking the real game's search_choice_selector.
        self.card_selector: Callable[..., Card | None] | None = None
        self.recording = False
        self._cursor = 0
        self._mode_cursor = 0
        self._card_cursor = 0
        # Set when an auto-ability cancelled the effect before it resolved
        # ("its effect is cancelled", 3-045R Qun'mi): nothing happens.
        self.cancelled = False

    @property
    def targets(self) -> tuple[Permanent, ...]:
        """Every declared target, in the order chosen."""
        seen: list[Permanent] = []
        for pick in self.picks:
            if pick.snapshot:
                continue
            for permanent in pick.permanents or ():
                if not any(permanent is other for other in seen):
                    seen.append(permanent)
        return tuple(seen)

    def record(
        self,
        permanents: tuple[Permanent, ...],
        notify: bool = False,
        unfulfilled: bool = False,
        snapshot: bool = False,
    ) -> None:
        self.picks.append(
            DeclaredPick(tuple(permanents), notify, unfulfilled, snapshot)
        )

    @property
    def no_legal_target(self) -> bool:
        """A required "choose" had no legal target, and nothing was chosen.

        Such an auto-ability still triggers but is removed from the stack at
        once, with all of its effects, and nobody can respond (CR 11.8.4).
        "Choose up to N" is a legal choice of zero, so it never counts. A
        choice that ran out of targets after an earlier pick (``count`` 2
        with one legal Forward) does not count either.
        """
        return any(pick.unfulfilled for pick in self.picks) and not any(
            pick.permanents is None or pick.permanents for pick in self.picks
        )

    def translate(self, originals: dict[int, Permanent]) -> None:
        """Swap recorded copies for the real permanents (``id(copy)`` -> real).

        A pick naming a permanent the real game does not have (one created
        while the effect ran on the copy) cannot be declared; it stays live.
        """
        translated: list[DeclaredPick] = []
        for pick in self.picks:
            real = tuple(originals.get(id(p)) for p in pick.permanents or ())
            if pick.permanents is None or any(p is None for p in real):
                translated.append(DeclaredPick(None))
            else:
                translated.append(
                    DeclaredPick(real, pick.notify, pick.unfulfilled, pick.snapshot)
                )
        self.picks = translated
        self.recording = False
        self.card_selector = None  # asked the real game's players, only for this

    def rewind(self) -> None:
        self._cursor = 0
        self._mode_cursor = 0
        self._card_cursor = 0

    def next_card(self) -> tuple[bool, Card | None]:
        """``(True, card)`` for the next declared Break Zone pick, else
        ``(False, None)`` (not declared: choose on resolution)."""
        if self._card_cursor >= len(self.cards):
            return False, None
        card = self.cards[self._card_cursor]
        self._card_cursor += 1
        return True, card

    def next_mode(self) -> int | None:
        """The next selected mode, or ``None`` when none was recorded."""
        if self._mode_cursor >= len(self.modes):
            return None
        mode = self.modes[self._mode_cursor]
        self._mode_cursor += 1
        return mode

    def only_pick(self, pick: DeclaredPick) -> bool:
        """Whether ``pick`` is the only choice that declared any target."""
        return all(
            other is pick or other.snapshot or not other.permanents
            for other in self.picks
        )

    def next_pick(self) -> DeclaredPick | None:
        """The next declared choice, or ``None`` when the effect asks for more."""
        if self._cursor >= len(self.picks):
            return None
        pick = self.picks[self._cursor]
        self._cursor += 1
        return pick

    def all_invalid(self, game: Game) -> bool:
        """True when it declared targets and none is still on the field (11.11.2)."""
        targets = self.targets
        return bool(targets) and all(game._owner_index(t) is None for t in targets)


class ChoiceMade(Exception):
    """Stops an effect that made its only target choice (:class:`ChoiceProbe`)."""


class ActedFirst(Exception):
    """An effect did something else with its context before choosing."""


class ChoiceProbe:
    """Lets an effect make its only target choice on the real game.

    :meth:`Game.declare_targets` runs an effect on a copy of the game to learn
    its targets. Most effects begin with their one choice, and nothing before it
    can have changed the game, so they need no copy: the handler gets this in
    place of its context, which passes the choice on and then stops the effect.
    Any other use of the context first raises :class:`ActedFirst`, and the
    effect runs on a copy after all.
    """

    def __init__(self, context: LuaEffectContext) -> None:
        self._context = context

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):  # Lua's bridge asks what kind of object it is
            raise AttributeError(name)
        raise ActedFirst(name)

    # Questions that change nothing.
    def controls_card_name(self, name: str) -> bool:
        return self._context.controls_card_name(name)

    def cast_this_turn(self, *arguments) -> bool:
        return self._context.cast_this_turn(*arguments)

    def _choose(self, name: str, arguments: tuple) -> None:
        getattr(self._context, name)(*arguments)
        raise ChoiceMade

    def choose_target(self, *arguments):
        self._choose("choose_target", arguments)

    def choose_targets(self, *arguments):
        self._choose("choose_targets", arguments)

    def choose_forward(self, *arguments):
        self._choose("choose_forward", arguments)

    def choose_forward_filtered(self, *arguments):
        self._choose("choose_forward_filtered", arguments)

    def choose_forward_cost(self, *arguments):
        self._choose("choose_forward_cost", arguments)

    def choose_opponent_forward(self, *arguments):
        self._choose("choose_opponent_forward", arguments)

    def choose_backup(self, *arguments):
        self._choose("choose_backup", arguments)

    def choose_backup_filtered(self, *arguments):
        self._choose("choose_backup_filtered", arguments)

    def choose_character(self, *arguments):
        self._choose("choose_character", arguments)


def announce_targets(
    game: Game,
    declaration: TargetDeclaration,
    controller: int,
    source: Permanent | Card,
) -> None:
    """Log the declared targets and fire their "when chosen" triggers.

    Called once, on the real game, as the Summon/ability goes on the stack.
    """
    source_label = _source_label(source)
    effect = _ability_name(source)
    for pick in declaration.picks:
        if not pick.permanents or pick.snapshot:
            continue
        labels = ", ".join(_permanent_label(p) for p in pick.permanents)
        game.state.record(f"{source_label} - {effect}: chooses {labels}")
    for card in declaration.cards:
        game.state.record(
            f"{source_label} - {effect}: chooses {card.code} {card.name} "
            "in the Break Zone"
        )
    for pick in declaration.picks:
        if pick.notify:
            for permanent in pick.permanents or ():
                notify_chosen(game, permanent, controller, source)
    notify_forwards_chosen(game, declaration, controller, source)


def notify_forwards_chosen(
    game: Game,
    declaration: TargetDeclaration,
    controller: int,
    source: Permanent | Card,
) -> None:
    """Fire "When 1 or more Forwards you control are chosen by your
    opponent's Summon/ability" once per declaring Summon/ability.

    Like :func:`notify_chosen` it resolves at once, as the choice is
    declared, so it can cancel the effect before it resolves (3-045R).
    """
    if _get_registry is None:
        return
    registry = _get_registry()
    turn = game.state.turn
    for player_index, player in enumerate(game.state.players):
        if player_index == controller:
            continue
        if not any(
            any(target is forward for forward in player.forwards)
            for target in declaration.targets
        ):
            continue
        for holder in list(game._all_permanents(player)):
            if holder.abilities_suppressed_turn == turn or (
                holder.auto_abilities_suppressed
            ):
                continue
            handler = registry.handler(holder.card.code, "forwards_chosen_by_opponent")
            if handler is None:
                continue
            run_lua_effect(
                game,
                handler,
                player_index,
                holder,
                CardChosen(player_index, holder, controller, source, declaration),
            )


def _spec_scope_indices(controller: int, spec: Any) -> tuple[int, ...]:
    scope = str(_spec_get(spec, "scope") or "all")
    if scope in ("mine", "self", "own"):
        return (controller,)
    if scope in ("opponent", "opponents"):
        return (1 - controller,)
    if scope in ("all", "any"):
        return (controller, 1 - controller)
    raise ValueError(f"Unknown target scope: {scope!r}")


def _spec_list(spec: Any, key: str) -> list:
    """A Lua array / Python list value of ``spec`` (missing -> empty)."""
    value = _spec_get(spec, key)
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if hasattr(value, "values"):
        return list(value.values())
    return [value]


def _common_card_mismatch(card: Card, spec: Any) -> bool:
    """Printed-card filters shared by field and zone specs (True = no match)."""
    min_cost = _spec_get(spec, "min_cost")
    max_cost = _spec_get(spec, "max_cost")
    if min_cost is not None and card.cost < int(min_cost):
        return True
    if max_cost is not None and card.cost > int(max_cost):
        return True
    costs = _spec_list(spec, "cost")
    if costs and card.cost not in {int(cost) for cost in costs}:
        return True
    names = _spec_strings(_spec_get(spec, "name"))
    if names and not any(_card_name_matches(card, name) for name in names):
        return True
    if any(
        _card_name_matches(card, name)
        for name in _spec_strings(_spec_get(spec, "exclude_name"))
    ):
        return True
    categories = set(_spec_strings(_spec_get(spec, "category")))
    if categories and not categories & set(card.categories):
        return True
    return False


def permanent_matches(
    game: Game,
    controller: int,
    source: Permanent | Card | None,
    permanent: Permanent,
    spec: Any,
    zone: str | None = None,
) -> bool:
    """Whether a field ``permanent`` matches a printed filter ``spec``.

    Keys (all optional): ``kind`` (Forward/Backup/Monster/Character),
    ``element`` / ``exclude_element`` (any-of, current Elements),
    ``min_cost`` / ``max_cost`` / ``cost`` (exact costs, any-of), ``dull``
    (true dull, false active), ``damaged``, ``attacking`` / ``blocking``,
    ``name`` / ``exclude_name`` (Card Name, aliases included), ``job``
    (any-of, current Jobs), ``category``, ``exclude_self`` and ``any_of`` (a
    list of sub-specs: at least one must match too, for printed "[Job (X)]
    or [Card Name (Y)]"). ``scope`` is handled by the caller.
    """
    kind = str(_spec_get(spec, "kind") or "character").strip().lower()
    if kind not in _ZONES_FOR_KIND:
        raise ValueError(f"Unknown target kind: {kind!r}")
    if zone is None:
        owner = game._owner_index(permanent)
        if owner is None:
            return False
        player = game.state.players[owner]
        zone = next(
            name
            for name in ("forwards", "backups", "monsters")
            if any(candidate is permanent for candidate in getattr(player, name))
        )
    if zone not in _ZONES_FOR_KIND[kind]:
        return False
    card = permanent.card
    if _spec_get(spec, "exclude_self") and permanent is source:
        return False
    elements = set(_spec_strings(_spec_get(spec, "element")))
    excluded_elements = set(_spec_strings(_spec_get(spec, "exclude_element")))
    if elements or excluded_elements:
        current = set(game.elements_of(permanent))
        if elements and not elements & current:
            return False
        if excluded_elements & current:
            return False
    if _common_card_mismatch(card, spec):
        return False
    dull = _spec_get(spec, "dull")
    if dull is not None and bool(permanent.dull) != bool(dull):
        return False
    damaged = _spec_get(spec, "damaged")
    if damaged is not None and (permanent.damage > 0) != bool(damaged):
        return False
    state = game.state
    attacking = _spec_get(spec, "attacking")
    if attacking is not None:
        is_attacking = permanent is state.attacker or any(
            member is permanent for member in state.party
        )
        if is_attacking != bool(attacking):
            return False
    blocking = _spec_get(spec, "blocking")
    if blocking is not None and (permanent is state.blocker) != bool(blocking):
        return False
    jobs = _spec_strings(_spec_get(spec, "job"))
    if jobs and not any(game.has_job(permanent, job) for job in jobs):
        return False
    alternatives = _spec_list(spec, "any_of")
    if alternatives and not any(
        permanent_matches(game, controller, source, permanent, alternative, zone)
        for alternative in alternatives
    ):
        return False
    return True


def matching_refs(
    game: Game, controller: int, source: Permanent | Card | None, spec: Any
) -> tuple[PermanentRef, ...]:
    """Field refs matching ``spec`` (see :func:`permanent_matches`).

    ``scope`` is ``mine``/``opponent``/``all`` relative to ``controller``.
    No "cannot be chosen" filtering: callers that choose apply it.
    """
    kind = str(_spec_get(spec, "kind") or "character").strip().lower()
    if kind not in _ZONES_FOR_KIND:
        raise ValueError(f"Unknown target kind: {kind!r}")
    refs: list[PermanentRef] = []
    for player_index in _spec_scope_indices(controller, spec):
        player = game.state.players[player_index]
        for zone in _ZONES_FOR_KIND[kind]:
            for index, permanent in enumerate(getattr(player, zone)):
                if permanent_matches(game, controller, source, permanent, spec, zone):
                    refs.append(PermanentRef(player_index, zone, index))
    return tuple(refs)


def card_matches(card: Card, spec: Any) -> bool:
    """Whether a card in a hand, deck or Break Zone matches ``spec``.

    Keys: ``kind`` (Forward/Backup/Monster/Summon, ``Character`` = any
    non-Summon, default any card), ``element`` / ``exclude_element``
    (printed), ``min_cost`` / ``max_cost`` / ``cost``, ``name`` /
    ``exclude_name`` (aliases included), ``job`` (printed, any-of),
    ``category`` and ``any_of`` (sub-specs, at least one must match).
    """
    kind = _spec_get(spec, "kind")
    if kind:
        wanted = str(kind).strip().lower()
        if wanted == "character":
            if card.card_type == "Summon":
                return False
        elif wanted not in ("any", "card") and card.card_type.lower() != wanted:
            return False
    elements = set(_spec_strings(_spec_get(spec, "element")))
    if elements and not elements & set(card.elements):
        return False
    if set(_spec_strings(_spec_get(spec, "exclude_element"))) & set(card.elements):
        return False
    if _common_card_mismatch(card, spec):
        return False
    jobs = {job.strip().lower() for job in _spec_strings(_spec_get(spec, "job"))}
    if jobs and (card.job or "").strip().lower() not in jobs:
        return False
    alternatives = _spec_list(spec, "any_of")
    if alternatives and not any(
        card_matches(card, alternative) for alternative in alternatives
    ):
        return False
    return True


def count_matching(
    game: Game, controller: int, source: Permanent | Card | None, spec: Any
) -> int:
    """How many things match a printed "for each ..." / "if you control N".

    ``zone`` selects what is counted: ``"field"`` (default; Characters, see
    :func:`permanent_matches`, with ``scope``), ``"hand"`` / ``"break_zone"``
    (cards of the scoped players, see :func:`card_matches`) or ``"damage"``
    (points of damage the scoped players have received). ``distinct`` counts
    distinct ``"element"`` / ``"job"`` / ``"name"`` values of the matches
    instead ("3 or more different Element Backups", 3-079H Kefka).
    """
    zone = str(_spec_get(spec, "zone") or "field")
    indices = _spec_scope_indices(controller, spec)
    distinct = _spec_get(spec, "distinct")
    if zone == "damage":
        return sum(game.state.players[index].damage for index in indices)
    if zone in ("hand", "break_zone", "deck", "removed_from_game"):
        cards = [
            card
            for index in indices
            for card in getattr(game.state.players[index], zone)
            if card_matches(card, spec)
        ]
        if distinct is None:
            return len(cards)
        values: set[str] = set()
        for card in cards:
            if distinct == "element":
                values.update(card.elements)
            elif distinct == "job":
                if card.job:
                    values.add(card.job.strip().lower())
            elif distinct == "name":
                values.add(card.name.strip().lower())
        return len(values)
    if zone != "field":
        raise ValueError(f"Unknown count zone: {zone!r}")
    permanents = [
        game.resolve_permanent(ref)
        for ref in matching_refs(game, controller, source, spec)
    ]
    if distinct is None:
        return len(permanents)
    values = set()
    for permanent in permanents:
        if distinct == "element":
            values.update(game.elements_of(permanent))
        elif distinct == "job":
            values.update(game.jobs_of(permanent))
        elif distinct == "name":
            values.add(permanent.card.name.strip().lower())
        else:
            raise ValueError(f"Unknown distinct key: {distinct!r}")
    return len(values)


def condition_met(
    game: Game, controller: int, source: Permanent | Card | None, condition: Any
) -> bool:
    """Evaluate a declarative printed condition ("if you control ...").

    ``condition`` is a count spec (:func:`count_matching`) plus bounds:
    ``min`` / ``max`` (inclusive) on that count; ``turn`` (``"mine"`` /
    ``"opponent"``: whose turn it must be, "during your turn");
    ``control_name`` ("if you control [Card Name (X)]", ``|`` separates
    alternatives); ``min_damage`` (points of damage the controller has
    received); ``min_source_jobs`` (the source has at least that many Jobs,
    "if Bartz has 3 Jobs or more", 3-065L). Every listed part must hold; an
    empty condition holds.
    """
    if condition is None:
        return True
    turn = _spec_get(condition, "turn")
    if turn is not None:
        mine = game.state.turn_player == controller
        if (str(turn) in ("mine", "self", "you")) != mine:
            return False
    player = game.state.players[controller]
    required = _spec_get(condition, "control_name")
    if required and not game._controls_name(player, str(required)):
        return False
    min_damage = _spec_get(condition, "min_damage")
    if min_damage is not None and player.damage < int(min_damage):
        return False
    min_jobs = _spec_get(condition, "min_source_jobs")
    if min_jobs is not None and (
        not isinstance(source, Permanent) or len(game.jobs_of(source)) < int(min_jobs)
    ):
        return False
    low = _spec_get(condition, "min")
    high = _spec_get(condition, "max")
    if low is not None or high is not None:
        count = count_matching(game, controller, source, condition)
        if low is not None and count < int(low):
            return False
        if high is not None and count > int(high):
            return False
    return True


class LuaTarget:
    """Card operations exposed to Lua scripts (one resolution window)."""

    CLONE_FIELDS = (
        "game",
        "permanent",
        "controller",
        "source",
        "effect",
        "effect_kind",
    )

    def __init__(
        self, game: Game, permanent: Permanent, controller: int | None = None
    ) -> None:
        self.game = game
        self.permanent = permanent
        self.controller = controller
        self.source = None
        self.effect = None
        # What deals damage / breaks through this target: "summon",
        # "ability" or "special" (Game.deal_damage ``kind``).
        self.effect_kind: str | None = None

    def __repr__(self) -> str:
        return f"<LuaTarget {self.permanent.card.code}>"

    def _record_effect(self, verb: str, detail: str = "") -> None:
        source = (
            _source_label(self.source) if self.source is not None else "Card effect"
        )
        effect = self.effect or (
            _ability_name(self.source) if self.source is not None else "card effect"
        )
        target = _permanent_label(self.permanent)
        suffix = f" {detail}" if detail else ""
        self.game.state.record(f"{source} - {effect}: {verb} {target}{suffix}")

    def _provenance(
        self,
        kind: str,
        *,
        amount: int | None = None,
        value: str | None = None,
        expires_turn: int | None = None,
        basis: str | None = None,
    ) -> AppliedEffect:
        """Record who applied a temporary effect to this permanent (#69).

        Every temporary mutation of an applied-effect field (power bonus,
        override, keywords, named Element, break/damage protection, attack
        limits, ...) goes through this so ``Game.applied_effects`` can name
        the source card and expiry. ``expires_turn`` defaults to this turn.
        """
        turn = self.game.state.turn
        expires = turn if expires_turn is None else expires_turn
        card = _source_card(self.source)
        record = AppliedEffect(
            kind=kind,
            amount=amount,
            value=value,
            source_name=card.name if card is not None else None,
            source_code=card.code if card is not None else None,
            source_controller=self.controller,
            duration=expiry_duration(expires, turn),
            expires_turn=None if expires == NO_EXPIRY else expires,
            applied_turn=turn,
            ability=self.effect,
            basis=basis,
            source_card=card,
        )
        self.permanent.effect_records.append(record)
        return record

    def _drop_records(self, kind: str, value: str | None = None) -> None:
        """Forget superseded provenance of ``kind`` (and ``value``)."""
        self.permanent.effect_records[:] = [
            record
            for record in self.permanent.effect_records
            if not (record.kind == kind and (value is None or record.value == value))
        ]

    def power(self) -> int:
        return self.game.power_of(self.permanent)

    def dull(self) -> None:
        if self.game.is_protected_from(
            self.permanent, "dull", self.source, self.controller
        ):
            self._record_effect("cannot dull", "[protected]")
            return
        self.permanent.dull = True
        self._record_effect("dulls")

    def activate(self) -> None:
        self.permanent.dull = False
        self._record_effect("activates")

    def freeze(self) -> None:
        # Status (like dull), not an applied-effect row: cleared by the
        # controller's next Active Phase, shown by the board itself.
        self.permanent.frozen = True
        self._record_effect("freezes")

    def deal_damage(self, amount: int) -> None:
        """This ability's source deals damage (doubling replacements apply)."""
        requested = int(amount)
        applied = self.game.deal_damage(
            self.permanent, requested, source=self.source, kind=self.effect_kind
        )
        self._record_effect(
            "deals damage to", f"[{requested} requested; {applied} applied]"
        )

    def deals_damage_to(self, other: LuaTarget, amount: int) -> None:
        """This Character deals ``amount`` damage to ``other`` through the
        ability ("The first one deals the second damage equal to its power",
        2-093H Raubahn): it is the dealer for replacement effects."""
        if other is None:
            return
        requested = int(amount)
        applied = self.game.deal_damage(
            other.permanent, requested, source=self.permanent, kind=self.effect_kind
        )
        other._record_effect(
            "deals damage to",
            f"from {self.permanent.card.code} [{requested} requested; "
            f"{applied} applied]",
        )

    def card_name(self) -> str:
        return self.permanent.card.name

    def has_name(self, name: str) -> bool:
        return _card_name_matches(self.permanent.card, str(name))

    def cost(self) -> int:
        return self.permanent.card.cost

    def is_forward(self) -> bool:
        return self.permanent.is_forward

    def is_backup(self) -> bool:
        return self.permanent.is_backup

    def is_source(self) -> bool:
        """Whether this is the ability's own source card."""
        return self.permanent is self.source

    def remove_keyword(self, keyword: str) -> None:
        """ "It loses <keyword> until the end of the turn" (2-040C)."""
        keyword = str(keyword)
        self.permanent.lost_keywords[keyword] = self.game.state.turn
        self._provenance("other", value=LOSES_KEYWORD)
        self._record_effect("removes", f"{keyword} until end of turn")

    def unselectable_by_element(self, element: str) -> None:
        """ "<X> cannot be chosen by Summons or abilities of the named Element
        this turn" (2-023H Rubicante)."""
        element = str(element)
        self.permanent.unselectable_elements[element] = self.game.state.turn
        self._provenance("other", value=UNSELECTABLE_BY_ELEMENT)
        self._record_effect("protects", f"from {element} Summons and abilities")

    def reduce_next_damage(self, amount: int) -> None:
        """ "Reduce the next damage dealt to it this turn by N" (2-144C)."""
        self.permanent.next_damage_reduction.append((self.game.state.turn, int(amount)))
        self._provenance("other", value=NEXT_DAMAGE_REDUCTION)
        self._record_effect("reduces", f"its next damage by {int(amount)}")

    def gain_element(self, element: str) -> None:
        """ "... gain the named Element" until the end of the turn (added)."""
        element = str(element)
        self.permanent.temporary_elements[element] = self.game.state.turn
        self._provenance("element", value=element)
        self._record_effect("gives", f"the {element} Element")

    def gain_job(self, job: str) -> None:
        """ "... gain the named Job" until the end of the turn (added)."""
        job = str(job)
        self.permanent.temporary_jobs[job] = self.game.state.turn
        self._provenance("other", value=GAINS_JOB)
        self._record_effect("gives", f"Job {job}")

    def set_named_job(self, job: str) -> None:
        """ "<X> becomes the named Job until the end of the turn" (2-138L)."""
        self.permanent.named_job = str(job)
        self.permanent.named_job_turn = self.game.state.turn
        self._drop_records("other", BECOMES_JOB)
        self._provenance("other", value=BECOMES_JOB)
        self._record_effect("sets Job", f"to {job}")

    def double_power_next_turn(self) -> None:
        """Its power doubles from Main Phase 1 of this effect's controller's
        next turn until that turn ends (2-103H Kain)."""
        state = self.game.state
        controller = state.turn_player if self.controller is None else self.controller
        turn = state.turn + (2 if state.turn_player == controller else 1)
        self.permanent.power_double_turn = int(turn)
        self.permanent.power_double_sources = None
        self._drop_records("other", POWER_DOUBLES)
        self._provenance("other", value=POWER_DOUBLES, expires_turn=int(turn))
        self._record_effect("doubles power", f"on turn {int(turn)}")

    def gain_power(self, amount: int) -> None:
        change = int(amount)
        self.permanent.power_bonus += change
        # Bonuses stack additively, so each application is its own record.
        self._provenance("power", amount=change)
        self._record_effect("gives", f"{change:+d} power")

    def set_power(self, amount: int) -> None:
        self.permanent.power_override = int(amount)
        self.permanent.power_override_until = self.game.state.turn
        self.permanent.power_bonus = 0
        # The override replaces earlier bonuses and any earlier override.
        self._drop_records("power")
        self._drop_records("override")
        self._provenance("override", amount=int(amount))
        self._record_effect("sets power", f"to {int(amount)}")

    def prevent_break(self) -> None:
        self.permanent.cannot_break_turn = self.game.state.turn
        self._drop_records("other", CANNOT_BE_BROKEN)
        self._provenance("other", value=CANNOT_BE_BROKEN)

    def prevent_next_damage(self) -> None:
        self.permanent.next_damage_zero_turn = self.game.state.turn
        self._drop_records("other", NEXT_DAMAGE_ZERO)
        self._provenance("other", value=NEXT_DAMAGE_ZERO)

    def allow_attack_twice(self) -> None:
        self.set_attack_limit(2)

    def set_attack_limit(self, amount: int) -> None:
        self.permanent.attack_limit = max(0, int(amount))
        self._drop_records("other", ATTACK_LIMIT)
        # End-of-turn cleanup only resets limits above 1 (see Game._end_turn).
        expires = self.game.state.turn if self.permanent.attack_limit > 1 else NO_EXPIRY
        self._provenance("other", value=ATTACK_LIMIT, expires_turn=expires)

    def force_block(self, attacker: LuaTarget) -> None:
        self.permanent.must_block_attacker = attacker.permanent
        self._drop_records("other", MUST_BLOCK)
        self._provenance("other", value=MUST_BLOCK)

    def grant_damage_multiplier(
        self,
        multiplier: int = 2,
        min_cost: int | None = None,
        duration: str | None = None,
    ) -> None:
        """Gain "If this deals damage to a Forward, double the damage".

        ``min_cost`` limits it to Forwards of that cost or more; ``duration``
        is "end_of_turn" (default) or "permanent".
        """
        multiplier = int(multiplier)
        min_cost = int(min_cost) if min_cost is not None else None
        expires = (
            NO_EXPIRY
            if (duration or "end_of_turn") in ("permanent", "indefinite")
            else self.game.state.turn
        )
        self.permanent.damage_multipliers.append((multiplier, min_cost, expires))
        self._provenance("other", value=DAMAGE_MULTIPLIER, expires_turn=expires)
        self._record_effect(
            "grants",
            f"x{multiplier} damage to Forwards"
            + (f" of cost {min_cost}+" if min_cost is not None else ""),
        )

    def remove_instead_of_break_zone(self) -> None:
        """If this is put from the field into the Break Zone this turn,
        remove it from the game instead (a replacement on this card only)."""
        self.permanent.break_zone_removal_turn = self.game.state.turn
        self._drop_records("other", REMOVE_INSTEAD_OF_BREAK_ZONE)
        self._provenance("other", value=REMOVE_INSTEAD_OF_BREAK_ZONE)
        self._record_effect("marks", "to be removed instead of put in Break Zone")

    def is_on_field(self) -> bool:
        return self._find_source() is not None

    def grant_trigger(self, event: str, handler: Any) -> None:
        """Grant an auto-ability until the end of the turn.

        ``event`` is a Lua handler key without ``on_`` (``"attack"``,
        ``"block"``, ``"blocked"``, ``"enter_field"``, ...) and ``handler``
        a Lua function run like that printed handler, with this permanent as
        its source and scoped the same way (``"attack"`` = when *it*
        attacks). It is lost with the permanent's abilities and removed in
        the end-of-turn cleanup.
        """
        key = str(event)
        if key.startswith("on_"):
            key = _EVENT_FOR_HANDLER_KEY.get(key, key[3:])
        turn = self.game.state.turn
        self.permanent.granted_triggers.append(
            (key, handler, turn, _source_card(self.source))
        )
        self._provenance("other", value=GRANTED_AUTO)
        self._record_effect("grants", f"an auto-ability ({key}) until end of turn")

    def gain_special_abilities_of(
        self, other: LuaTarget, free_once: bool = False
    ) -> int:
        """This permanent gains ``other``'s Special Abilities until end of turn.

        Copies every printed Special (``special_discard``) Lua ability of
        ``other``'s card. The gained abilities run with this permanent as
        their source. ``free_once`` encodes "You can use this ability
        without paying any cost but only once": every cost is waived and
        the gained abilities can be used once in total. Conditions
        (``condition``, ``window``, ``turn_only``,
        ``min_controller_damage``) still apply. Returns how many abilities
        were gained.
        """
        registry = _lua_registry()
        if registry is None:
            return 0
        specials = [
            ability
            for ability in registry.activations(other.permanent.card.code)
            if ability.special_discard and ability.handler is not None
        ]
        if not specials:
            self._record_effect(
                "gains no Special Ability from", other.permanent.card.name
            )
            return 0
        turn = self.game.state.turn
        source_card = _source_card(self.source)
        group = f"{source_card.code if source_card else 'effect'}:{turn}:" + str(
            len(self.permanent.granted_abilities)
        )
        for ability in specials:
            self.permanent.granted_abilities.append(
                GrantedAbility(
                    ability_id=ability.id,
                    card=other.permanent.card,
                    expires_turn=turn,
                    free=bool(free_once),
                    group=group,
                    source=source_card,
                )
            )
        if free_once:
            self.permanent.granted_uses_left[group] = 1
        self._provenance("other", value=GRANTED_SPECIAL)
        self._record_effect(
            "grants",
            f"the Special Ability of {other.permanent.card.code} "
            f"{other.permanent.card.name} until end of turn",
        )
        return len(specials)

    def may_be_broken(self) -> bool:
        return self.permanent.cannot_break_turn != self.game.state.turn

    def is_active(self) -> bool:
        return not self.permanent.dull

    def is_dull(self) -> bool:
        return self.permanent.dull

    def has_element(self, element: str) -> bool:
        return str(element) in self.game.elements_of(self.permanent)

    def suppress_abilities(self) -> None:
        """Remove all abilities from this permanent until end of turn."""
        self.permanent.abilities_suppressed_turn = self.game.state.turn
        self._drop_records("other", LOSES_ABILITIES)
        self._provenance("other", value=LOSES_ABILITIES)

    def set_named_element(self, element: str) -> None:
        """Set this permanent's Element until end of turn (CR 11.12)."""
        self.permanent.named_element = str(element)
        self.permanent.named_element_turn = self.game.state.turn
        self._drop_records("element")
        self._provenance("element", value=str(element))

    def grant_keyword(
        self, keyword: str, duration: str | None = None, until_turn: int | None = None
    ) -> None:
        """Grant a keyword for a duration.

        `duration`: "end_of_turn" (default), "end_of_next_turn", "permanent",
        or "until_turn" with `until_turn`. Grants are always additive to any
        printed keyword; a granted keyword cannot remove a printed one.
        """
        keyword = str(keyword)
        duration = duration or "end_of_turn"
        turn = self.game.state.turn

        if duration in ("permanent", "indefinite"):
            expires = NO_EXPIRY
        elif duration in ("end_of_next_turn", "end_of_opponent_turn"):
            expires = turn + 1
        elif duration in ("until_turn", "turn"):
            expires = int(until_turn) if until_turn is not None else turn
        else:  # "end_of_turn" (default)
            expires = turn

        self.permanent.temporary_keywords[keyword] = expires
        # A later grant overrides an earlier "loses <keyword>" (timestamps).
        self.permanent.lost_keywords.pop(keyword, None)
        # Re-granting overwrites the expiry, so it replaces the provenance.
        self._drop_records("keyword", keyword)
        self._provenance("keyword", value=keyword, expires_turn=expires)
        self._record_effect(
            "grants", f"{keyword} [duration={duration or 'end_of_turn'}]"
        )

    def becomes_forward(
        self, power: int | None = None, duration: str | None = None
    ) -> None:
        """Make this permanent a Forward (adds to any non-Forward source).

        `duration`: "end_of_turn" or "permanent" (default). Per the rules,
        a source that entered as a non-Forward stays a Forward; whether a
        conversion expires at end of turn is card-specific.
        """
        expire_end_of_turn = (duration or "permanent") == "end_of_turn"
        self.game.become_forward(
            self.permanent, power, expire_end_of_turn=expire_end_of_turn
        )
        if not self.permanent.temporary_forward:
            return
        # become_forward resets the power bonus, superseding earlier bonuses.
        self._drop_records("power")
        if self.permanent.power_bonus:
            self._provenance(
                "power",
                amount=self.permanent.power_bonus,
                basis=f"becomes a Forward with {int(power)} power",
            )
        self._drop_records("other", TEMPORARY_FORWARD)
        self._provenance(
            "other",
            value=TEMPORARY_FORWARD,
            expires_turn=None if expire_end_of_turn else NO_EXPIRY,
        )

    def destroy(self) -> bool:
        """Break this permanent; True when it left the field by it.

        False when it already left (CR 11.8.17.3), is protected from breaking
        by this Summon/ability, or "cannot be broken" this turn.
        """
        if self._find_source() is None:
            # CR 11.8.17.3: an effect stops affecting a card that left its zone.
            return False
        if self.game.is_protected_from(
            self.permanent, "break", self.source, self.controller
        ):
            self._record_effect("cannot break", "[protected]")
            return False
        self._record_effect("breaks")
        player = self.game.state.players[self._player_index]
        self.game.break_permanent(
            player, self.permanent, cause=(self.effect_kind, self.controller)
        )
        return self._find_source() is None

    def card(self) -> Card:
        """The card of this permanent (for ``ctx:play_card`` and friends)."""
        return self.permanent.card

    def in_break_zone(self) -> bool:
        """Whether this card is now in a Break Zone ("if that Forward is put
        into the Break Zone", 3-071H): False on the field, removed from the
        game instead, or anywhere else."""
        card = self.permanent.card
        return self._find_source() is None and any(
            candidate is card
            for player in self.game.state.players
            for candidate in player.break_zone
        )

    def damage(self) -> int:
        """Damage this Forward has received this turn (cleared at end of turn)."""
        return int(self.permanent.damage)

    def same_as(self, other: LuaTarget | None) -> bool:
        """Whether ``other`` wraps this same field card ("the other ...")."""
        return other is not None and other.permanent is self.permanent

    def put_on_top_of_deck(self) -> None:
        """Put this permanent on top of its owner's deck (3-131H Ghido)."""
        found = self._find_source()
        if found is None:
            return
        player, permanents, index = found
        was_backup = permanents is player.backups
        was_monster = permanents is player.monsters
        was_forward = permanents is player.forwards
        permanents.pop(index)
        player.deck.insert(0, self.permanent.card)
        self._record_effect("puts", "on top of its owner's deck")
        self.game._queue_leave_field(
            player,
            self.permanent,
            "deck",
            False,
            was_backup=was_backup,
            was_monster=was_monster,
            was_forward=was_forward,
        )

    def has_action_ability(self) -> bool:
        """Whether it has a Special or action ability right now (3-133C).

        Its script's activated abilities, abilities it gained, or (for a card
        without a script) a printed "<cost>: <effect>" paragraph; none while
        it has lost its abilities.
        """
        permanent = self.permanent
        if permanent.abilities_suppressed_turn == self.game.state.turn:
            return False
        if active_granted_abilities(self.game, permanent):
            return True
        registry = _lua_registry()
        if registry is not None and registry.get(permanent.card.code) is not None:
            return bool(registry.activations(permanent.card.code))
        return bool(_printed_activation_segments(permanent.card))

    def skip_next_activation(self) -> None:
        """ "<It> does not activate during your next Active Phase" (3-111H).

        Status, like Freeze, but not Freeze: cleared by its controller's next
        Active Phase, in which it stays dull.
        """
        self.permanent.skip_next_activation = True
        self._record_effect("will not activate", "during its next Active Phase")

    def discard_source(self) -> None:
        """Put this permanent into its owner's break zone (not "broken")."""
        found = self._find_source()
        if found is None:
            return
        player, permanents, index = found
        was_backup = permanents is player.backups
        was_monster = permanents is player.monsters
        was_forward = permanents is player.forwards
        permanents.pop(index)
        player.break_zone.append(self.permanent.card)
        self.game.state.record(f"{self.permanent.card.code} is discarded")
        self.game._queue_leave_field(
            player,
            self.permanent,
            "break_zone",
            False,
            was_backup=was_backup,
            was_monster=was_monster,
            was_forward=was_forward,
        )

    def put_in_break_zone(self) -> None:
        """Move a permanent by effect; this is not a break event."""
        found = self._find_source()
        if found is None:
            return
        player, permanents, index = found
        was_backup = permanents is player.backups
        was_monster = permanents is player.monsters
        was_forward = permanents is player.forwards
        permanents.pop(index)
        player.break_zone.append(self.permanent.card)
        self.game.state.record(f"{self.permanent.card.code} is put in the Break Zone")
        self.game._queue_leave_field(
            player,
            self.permanent,
            "break_zone",
            False,
            was_backup=was_backup,
            was_monster=was_monster,
            was_forward=was_forward,
        )

    def remove_from_game(self) -> None:
        found = self._find_source()
        if found is None:
            return
        player, permanents, index = found
        was_backup = permanents is player.backups
        was_monster = permanents is player.monsters
        was_forward = permanents is player.forwards
        permanents.pop(index)
        player.removed_from_game.append(self.permanent.card)
        self.game.state.record(f"{self.permanent.card.code} is removed from the game")
        self.game._queue_leave_field(
            player,
            self.permanent,
            "removed_from_game",
            False,
            was_backup=was_backup,
            was_monster=was_monster,
            was_forward=was_forward,
        )

    def return_to_hand(self) -> None:
        """Return this permanent to its owner's hand."""
        found = self._find_source()
        if found is None:
            return
        player, permanents, index = found
        owner_index = self.game.state.players.index(player)
        if self.controller is not None and self.controller != owner_index:
            script = (
                _get_registry().get(self.permanent.card.code)
                if _get_registry is not None
                else None
            )
            if script is not None and script.value("unreturnable_by_opponent"):
                return
        was_backup = permanents is player.backups
        was_monster = permanents is player.monsters
        was_forward = permanents is player.forwards
        permanents.pop(index)
        player.hand.append(self.permanent.card)
        self.game.state.record(f"{self.permanent.card.code} returns to hand")
        self.game._queue_leave_field(
            player,
            self.permanent,
            "hand",
            False,
            was_backup=was_backup,
            was_monster=was_monster,
            was_forward=was_forward,
        )

    def _find_source(self):
        for player in self.game.state.players:
            for permanents in (player.forwards, player.backups, player.monsters):
                for index, candidate in enumerate(permanents):
                    if candidate is self.permanent:
                        return player, permanents, index
        return None

    @property
    def _player_index(self) -> int:
        for index, player in enumerate(self.game.state.players):
            for permanents in (player.forwards, player.backups, player.monsters):
                if any(candidate is self.permanent for candidate in permanents):
                    return index
        raise ValueError("Permanent is not on the field")


class LuaEffectContext:
    """Context passed to a Lua ability handler."""

    CLONE_FIELDS = (
        "game",
        "controller",
        "source_card",
        "event",
        "x",
        "paid_power",
        "declaration",
        "effect_kind",
    )

    def __init__(
        self,
        game: Game,
        controller: int,
        source: Permanent | Card,
        event: GameEvent | None = None,
        x_value: int = 0,
        declaration: TargetDeclaration | None = None,
        paid_power: int | None = None,
        effect_kind: str | None = None,
    ) -> None:
        self.game = game
        self.controller = controller
        self.source_card = source
        self.event = event
        self.x = int(x_value)
        # Last-known power of the Forward put into the Break Zone to pay a
        # "put 1 Forward into the Break Zone" cost (CR 6.4.2).
        self.paid_power = paid_power
        # Targets declared when this effect went on the stack: recorded while
        # declaring, replayed on resolution (None: choose live, as before).
        self.declaration = declaration
        # "summon" for a Summon (also as an EX Burst), "special" for a
        # Special Ability, else "ability" (auto/action/field abilities and a
        # Character's EX Burst, CR 11.10.3): what deals the damage it deals.
        if effect_kind is None:
            effect_kind = (
                "summon"
                if isinstance(source, Card) and source.card_type == "Summon"
                else "ability"
            )
        self.effect_kind = effect_kind

    def x_value(self) -> int:
        """The X paid for a 《X》 ability cost (0 when the cost has no X)."""
        return self.x

    def sacrificed_power(self) -> int:
        """Last-known power of the Forward put into the Break Zone as a cost.

        0 when the ability's cost put no Forward into the Break Zone.
        """
        return int(self.paid_power or 0)

    def cast_this_turn(self, name: str | None = None) -> bool:
        """True if the controller cast a Summon (Card Name ``name``) this turn."""
        return self.game.cast_this_turn(self.controller, name)

    def source(self) -> LuaTarget | None:
        if not isinstance(self.source_card, Permanent):
            return None
        target = LuaTarget(self.game, self.source_card, self.controller)
        target.source = self.source_card
        target.effect = _ability_name(self.source_card)
        target.effect_kind = self.effect_kind
        return target

    def allow_attack_twice(self) -> None:
        target = self.source()
        if target is not None:
            target.allow_attack_twice()

    def controller_damage(self) -> int:
        return self.game.state.players[self.controller].damage

    def _wrap_target(self, permanent: Permanent) -> LuaTarget:
        target = LuaTarget(self.game, permanent, self.controller)
        target.source = self.source_card
        target.effect = _ability_name(self.source_card)
        target.effect_kind = self.effect_kind
        return target

    def _take_search_card(
        self,
        candidates: list[Card],
        requirement: str,
        required: bool = False,
    ) -> Card | None:
        """Offer matching cards; permit fail-to-find; shuffle; remove choice."""
        player = self.game.state.players[self.controller]
        source_label = _source_label(self.source_card)
        effect = _ability_name(self.source_card)
        chosen: Card | None
        if not candidates:
            chosen = None
        elif self.game.search_choice_selector is None:
            chosen = candidates[0]
        else:
            chosen = self.game.search_choice_selector(
                self.game,
                self.controller,
                self.source_card,
                tuple(candidates),
                requirement,
                required,
            )

        if chosen is None:
            if required and candidates:
                raise ValueError(f"Required search must find: {requirement}")
            if candidates:
                self.game.state.record(
                    f"{source_label} - {effect}: searches; chooses not to find"
                )
            else:
                self.game.state.record(
                    f"{source_label} - {effect}: searches; finds no matching card"
                )
        else:
            if not any(
                chosen is candidate or chosen == candidate for candidate in candidates
            ):
                raise ValueError(
                    f"Search selection must choose an offered matching card: {chosen!r}"
                )
            self.game.state.record(
                f"{source_label} - {effect}: searches; chooses "
                f"{chosen.code} {chosen.name}"
            )

        removed: Card | None = None
        if chosen is not None:
            for index, card in enumerate(player.deck):
                if card is chosen or card == chosen:
                    removed = player.deck.pop(index)
                    break
            if removed is None:
                raise ValueError("Chosen search card is no longer in the deck")

        shuffle(self.game.rng, player.deck)
        return removed

    def _declared_refs(
        self, refs: tuple[PermanentRef, ...], keep_slots: bool = False
    ) -> tuple[PermanentRef | None, ...] | None:
        """Replay the next declared choice among ``refs``; ``None`` = choose now.

        Only declared targets that are still among ``refs`` are returned
        (11.11.2.1); the choice is never made again. ``keep_slots`` keeps a
        ``None`` in place of each target that is no longer valid.
        """
        declaration = self.declaration
        if declaration is None or declaration.recording:
            return None
        pick = declaration.next_pick()
        if pick is None or pick.permanents is None:
            return None
        chosen = []
        for permanent in pick.permanents:
            ref = next(
                (r for r in refs if self.game.resolve_permanent(r) is permanent),
                None,
            )
            # Valid only while it still matches the printed filter and can
            # still be chosen: "cannot be chosen" given in response makes a
            # declared target invalid (11.11.2, official FAQ 13-121R).
            if ref is None or self.game.is_protected_from(
                permanent, "choose", self.source_card, self.controller
            ):
                self.game.state.record(
                    f"{_source_label(self.source_card)} - "
                    f"{_ability_name(self.source_card)}: "
                    f"{_permanent_label(permanent)} is no longer a valid target"
                )
                if keep_slots:
                    chosen.append(None)
            else:
                chosen.append(ref)
        valid = [ref for ref in chosen if ref is not None]
        if pick.permanents and not valid and declaration.only_pick(pick):
            raise EffectCancelled  # its one chosen target is gone: 11.11.2
        return tuple(chosen)

    def _record_pick(
        self,
        refs: tuple[PermanentRef, ...],
        notify: bool = False,
        unfulfilled: bool = False,
    ) -> None:
        """While declaring: remember what was chosen, in call order.

        ``unfulfilled``: a required choice found no legal target (11.8.4).
        """
        declaration = self.declaration
        if declaration is not None and declaration.recording:
            declaration.record(
                tuple(self.game.resolve_permanent(ref) for ref in refs),
                notify,
                unfulfilled,
            )

    def _choose(self, refs: tuple[PermanentRef, ...]) -> LuaTarget | None:
        legal = self.game.filter_target_refs(self.controller, refs, self.source_card)
        # Already declared: still valid if it still matches the printed filter
        # (``refs``), whatever restrictions appeared since (11.11.2).
        declared = self._declared_refs(refs)
        if declared is not None:
            reference = declared[0] if declared else None
        else:
            reference = None
            if legal:
                reference = self.game.ability_resolver.target_selector(
                    self.game, self.controller, self.source_card, legal
                )
            # No legal target for a required "choose 1" (an "up to" choice,
            # target_declinable, may pick none): 11.8.4.
            self._record_pick(
                (reference,) if reference is not None else (),
                True,
                unfulfilled=not legal
                and not self.game.ability_resolver.target_declinable,
            )
        if reference is None:
            return None
        permanent = self.game.resolve_permanent(reference)
        wrapped = self._wrap_target(permanent)
        recording = self.declaration is not None and self.declaration.recording
        if declared is None and not recording:  # chosen now, not declared earlier
            source_label = _source_label(self.source_card)
            effect = _ability_name(self.source_card)
            target_label = _permanent_label(permanent)
            self.game.state.record(f"{source_label} - {effect}: chooses {target_label}")
            notify_chosen(self.game, permanent, self.controller, self.source_card)
        return wrapped

    def target_candidates(self, spec: Any = None) -> tuple[PermanentRef, ...]:
        """Legal field refs for a printed "choose" filter (see choose_targets)."""
        return self.game.filter_target_refs(
            self.controller, self._matching_refs(spec), self.source_card
        )

    def has_target(self, spec: Any = None) -> bool:
        """Whether a printed "choose" filter has a legal target right now.

        Backs the activation rule that a "choose" ability needs at least one
        legal target (docs/abilities.md): use it in a script ``condition``.
        Same spec and "cannot be chosen" filtering as ``choose_targets``.
        """
        return bool(self.target_candidates(spec))

    def all_matching(self, spec: Any = None) -> list:
        """Every field card matching a printed "all the ..." filter.

        Takes the same spec as ``choose_targets`` but is not a choice, so
        "cannot be chosen" protection does not apply (printed "all").
        ``snapshot = true`` fixes the set when the ability goes on the stack
        (an ongoing effect only affects cards present when it triggered, CR
        11.12.4.2: 3-100L Exdeath, 3-146H Minerva); on resolution only those
        still on the field and matching are returned.
        """
        refs = self._matching_refs(spec)
        if _spec_get(spec, "snapshot") and self.declaration is not None:
            declaration = self.declaration
            if declaration.recording:
                declaration.record(
                    tuple(self.game.resolve_permanent(ref) for ref in refs),
                    snapshot=True,
                )
            else:
                pick = declaration.next_pick()
                if pick is not None and pick.permanents is not None:
                    refs = tuple(
                        ref
                        for ref in refs
                        if any(
                            self.game.resolve_permanent(ref) is permanent
                            for permanent in pick.permanents
                        )
                    )
        return self._lua_array(
            [self._wrap_target(self.game.resolve_permanent(ref)) for ref in refs]
        )

    def _matching_refs(self, spec: Any = None) -> tuple[PermanentRef, ...]:
        return matching_refs(self.game, self.controller, self.source_card, spec)

    def choose_targets(self, spec: Any = None) -> list:
        """Lua entry point for ``_select_targets``; returns a Lua array.

        With ``slots = true`` a declared target that is no longer valid on
        resolution keeps its position as ``false``, so effects that assign
        amounts by choice order ("deal 1 of them 6000 damage, 1 of them
        4000 damage", 3-016H) still line up.
        """
        return self._lua_array(self._select_targets(spec))

    def _select_targets(self, spec: Any = None) -> list[LuaTarget]:
        """Choose field targets matching a printed filter; returns a Lua array.

        ``spec`` keys (all optional): ``kind`` (Forward/Backup/Monster/
        Character), ``scope`` (mine/opponent/all), ``element`` (string or
        list, any-of), ``min_cost``/``max_cost``, ``dull`` (true = dull,
        false = active), ``attacking``/``blocking``, ``name``/
        ``exclude_name`` (Card Name), ``job``, ``category``, ``exclude_self``
        ("other than <this card>"), ``count`` (default 1) and ``up_to``
        ("choose up to N": zero is legal). Without ``up_to`` the controller
        must choose ``min(count, legal)`` targets. The source is choosable unless
        ``exclude_self`` (the legacy ``choose_*`` helpers also never exclude it).
        Every chosen ref is validated against the legal set.
        """
        # Declared when the Summon/ability went on the stack: replay it among
        # the targets that still match the printed filter (11.11.2).
        slots = bool(_spec_get(spec, "slots"))
        declared = self._declared_refs(self._matching_refs(spec), keep_slots=slots)
        source_label = _source_label(self.source_card)
        effect = _ability_name(self.source_card)
        if declared is not None:
            selected: tuple[PermanentRef | None, ...] = declared
        else:
            chosen = self._choose_now(spec, source_label, effect)
            if chosen is None:  # no legal target
                return []
            selected = chosen
        # Resolve refs to permanents before any effect moves cards around.
        targets = [
            (
                self._wrap_target(self.game.resolve_permanent(ref))
                if ref is not None
                else False
            )
            for ref in selected
        ]
        recording = self.declaration is not None and self.declaration.recording
        if declared is None and not recording:  # chosen now, not declared earlier
            if targets:
                labels = ", ".join(_permanent_label(t.permanent) for t in targets)
                self.game.state.record(f"{source_label} - {effect}: chooses {labels}")
                for target in targets:
                    notify_chosen(
                        self.game, target.permanent, self.controller, self.source_card
                    )
            else:
                self.game.state.record(f"{source_label} - {effect}: chooses no target")
        return targets

    def _choose_now(
        self, spec: Any, source_label: str, effect: str
    ) -> tuple[PermanentRef, ...] | None:
        """Ask the selectors for the targets matching ``spec`` (and record them).

        ``None`` when there is no legal target.
        """
        refs = self.target_candidates(spec)
        count = _spec_get(spec, "count")
        up_to = bool(_spec_get(spec, "up_to"))
        wanted = max(0, int(count if count is not None else 1))
        min_count = 0 if up_to else wanted
        max_count = min(wanted, len(refs))
        min_count = min(min_count, max_count)
        if max_count == 0:
            if self.declaration is None or not self.declaration.recording:
                self.game.state.record(f"{source_label} - {effect}: no legal target")
            # "Choose up to N" can legally choose none; only a required
            # choice makes an auto-ability removable (11.8.4).
            self._record_pick((), unfulfilled=wanted > 0 and not up_to)
            return None

        budget = _spec_get(spec, "max_total_cost")
        if (
            budget is not None
            and self.game.ability_resolver.multi_target_selector is None
        ):
            # "Choose as many ... as you want with a total cost of N or less":
            # pick one at a time among those that still fit the budget.
            selected = self._choose_within_budget(refs, int(budget), max_count)
        elif max_count == 1 and min_count == 1:
            picked = self.game.ability_resolver.target_selector(
                self.game, self.controller, self.source_card, refs
            )
            if picked is None:
                raise ValueError("A required target was not chosen")
            selected: tuple[PermanentRef, ...] = (picked,)
        else:
            chooser = (
                self.game.ability_resolver.multi_target_selector
                or sequential_target_selection
            )
            asking = _TARGET_BUDGET.set(None if budget is None else int(budget))
            try:
                selected = tuple(
                    chooser(
                        self.game,
                        self.controller,
                        self.source_card,
                        refs,
                        min_count,
                        max_count,
                    )
                    or ()
                )
            finally:
                _TARGET_BUDGET.reset(asking)
        if len(set(selected)) != len(selected):
            raise ValueError("Target selection must not repeat a target")
        if not min_count <= len(selected) <= max_count:
            raise ValueError(
                f"Target selection must choose {min_count}-{max_count} targets"
            )
        illegal = [ref for ref in selected if ref not in refs]
        if illegal:
            raise ValueError(f"Target selection must choose legal targets: {illegal!r}")
        budget = _spec_get(spec, "max_total_cost")
        if budget is not None and (
            sum(self.game.resolve_permanent(ref).card.cost for ref in selected)
            > int(budget)
        ):
            # A heuristic or scripted selector: ask again, one at a time.
            selected = self._choose_within_budget(refs, int(budget), max_count)
        # Every chosen Character fires its "when chosen" auto-abilities.
        self._record_pick(selected, True)
        return selected

    def _choose_within_budget(
        self, refs: tuple[PermanentRef, ...], budget: int, max_count: int
    ) -> tuple[PermanentRef, ...]:
        """Sequential picks whose total printed cost stays within ``budget``.

        Uses ``target_selector`` one pick at a time (``None`` stops), or
        ``multi_target_selector`` for at most one, offering only targets that
        still fit; the chooser may stop at any point.
        """
        chosen: list[PermanentRef] = []
        spent = 0
        selector = self.game.ability_resolver.target_selector
        several = self.game.ability_resolver.multi_target_selector
        while len(chosen) < max_count:
            fitting = tuple(
                ref
                for ref in refs
                if ref not in chosen
                and spent + self.game.resolve_permanent(ref).card.cost <= budget
            )
            if not fitting:
                break
            asked = (self.game, self.controller, self.source_card, fitting)
            if several is None:
                picked = selector(*asked)
            else:
                picks = several(*asked, 0, 1) or (None,)
                picked = picks[0] if len(picks) == 1 else picks
            if picked is None:
                break
            if picked not in fitting:
                raise ValueError(
                    f"Target selection must choose a legal target: {picked!r}"
                )
            chosen.append(picked)
            spent += self.game.resolve_permanent(picked).card.cost
        return tuple(chosen)

    def choose_target(self, spec: Any = None) -> LuaTarget | None:
        """Single-target form of ``choose_targets`` (``count`` forced to 1).

        Every filter key of ``spec`` is kept (``damaged``, ``any_of``,
        power bounds, ...); only ``count``/``slots`` are overridden.
        """
        single: dict[str, Any] = {}
        if spec is not None:
            items = spec.items() if hasattr(spec, "items") else ()
            single.update((str(key), value) for key, value in items)
        single["count"] = 1
        single.pop("slots", None)
        chosen = self._select_targets(single)
        return chosen[0] if chosen else None

    @staticmethod
    def _lua_array(values):
        if _get_registry is None:
            return values
        return _get_registry()._runtime.table_from(values)

    def power(self) -> int:
        target = self.source()
        return target.power() if target is not None else 0

    def has_element(self, element: str) -> bool:
        return str(element) in self.game.elements_of(self.permanent)

    def remove_all_forwards_from_game(self) -> None:
        for player in self.game.state.players:
            for permanent in list(player.forwards):
                LuaTarget(self.game, permanent, self.controller).remove_from_game()

    def put_top_card_on_bottom(self) -> None:
        player = self.game.state.players[self.controller]
        if player.deck and self.may():
            player.deck.append(player.deck.pop(0))

    def deal_damage_opponent_forwards(self, amount: int) -> None:
        """Deal damage to every Forward the opponent controls."""
        opponent = self.game.state.players[1 - self.controller]
        for forward in opponent.forwards:
            self._wrap_target(forward).deal_damage(int(amount))

    def damage_controller(self, amount: int) -> None:
        """The source deals damage to this ability's controller ("deals you N").

        Uses the engine damage process: cards move from the deck to the
        Damage Zone, EX Bursts resolve, and PlayerReceivedDamage is emitted.
        """
        source = self.source_card if isinstance(self.source_card, Permanent) else None
        self.game.damage_player(self.controller, int(amount), source=source)

    def put_card_in_damage_zone(self, card: Card, by_damage: bool = False) -> None:
        """Move a card to the controller's Damage Zone through the engine hook."""
        self.game.put_card_in_damage_zone(
            self.controller, card, by_damage=bool(by_damage)
        )

    def activate_backups(self) -> None:
        for backup in self.game.state.players[self.controller].backups:
            self._wrap_target(backup).activate()

    def freeze_other_forwards(self) -> None:
        for player in self.game.state.players:
            for forward in player.forwards:
                if forward is not self.source_card:
                    self._wrap_target(forward).freeze()

    def keep_one_forward_each_player(self) -> None:
        keep: set[int] = set()
        for player_index in (self.controller, 1 - self.controller):
            refs = tuple(
                PermanentRef(player_index, "forwards", index)
                for index, _ in enumerate(
                    self.game.state.players[player_index].forwards
                )
            )
            selected = self.game.ability_resolver.target_selector(
                self.game, self.controller, self.source_card, refs
            )
            if selected is not None:
                keep.add(id(self.game.resolve_permanent(selected)))
        for player in self.game.state.players:
            for forward in list(player.forwards):
                if id(forward) not in keep:
                    LuaTarget(self.game, forward, self.controller).put_in_break_zone()

    def attacked_forward(self) -> LuaTarget | None:
        source = getattr(self.event, "source", None)
        return self._wrap_target(source) if source is not None else None

    def controls_card_name(self, name: str) -> bool:
        player = self.game.state.players[self.controller]
        return any(
            _card_name_matches(permanent.card, str(name))
            for permanent in (*player.forwards, *player.backups, *player.monsters)
        )

    def highest_own_forward_power(self) -> int:
        player = self.game.state.players[self.controller]
        return max(
            (self.game.power_of(forward) for forward in player.forwards), default=0
        )

    def forwards(self, scope: str | None = None) -> list:
        """All Forwards on the field as Lua targets (mine/opponent/all)."""
        scope = scope or "all"
        result = []
        players = self.game.state.players
        indices: tuple[int, ...]
        if scope in ("mine", "self"):
            indices = (self.controller,)
        elif scope in ("opponent", "opponents"):
            indices = (1 - self.controller,)
        else:
            indices = (self.controller, 1 - self.controller)
        for player_index in indices:
            for forward in players[player_index].forwards:
                result.append(self._wrap_target(forward))
        return self._lua_array(result)

    def choose_forward(self) -> LuaTarget | None:
        return self.choose_forward_filtered()

    def choose_forward_filtered(
        self,
        scope: str = "all",
        max_cost: int | None = None,
        condition: str | None = None,
    ) -> LuaTarget | None:
        refs = []
        indices = (
            (self.controller,)
            if scope in ("mine", "self")
            else (
                (1 - self.controller,)
                if scope in ("opponent", "opponents")
                else (self.controller, 1 - self.controller)
            )
        )
        for player_index in indices:
            for index, forward in enumerate(
                self.game.state.players[player_index].forwards
            ):
                if (
                    (max_cost is None or forward.card.cost <= int(max_cost))
                    and (condition != "damaged" or forward.damage > 0)
                    and (condition != "dull" or forward.dull)
                    and (condition != "active" or not forward.dull)
                ):
                    refs.append(PermanentRef(player_index, "forwards", index))
        return self._choose(tuple(refs))

    def choose_forward_cost(
        self, scope: str, minimum: int, maximum: int
    ) -> LuaTarget | None:
        refs = []
        indices = (
            (self.controller,)
            if scope in ("mine", "self")
            else (
                (1 - self.controller,)
                if scope in ("opponent", "opponents")
                else (self.controller, 1 - self.controller)
            )
        )
        for player_index in indices:
            for index, forward in enumerate(
                self.game.state.players[player_index].forwards
            ):
                if int(minimum) <= forward.card.cost <= int(maximum):
                    refs.append(PermanentRef(player_index, "forwards", index))
        return self._choose(tuple(refs))

    def choose_forwards(
        self,
        count: int,
        scope: str = "all",
        max_cost: int | None = None,
    ) -> list[LuaTarget]:
        """Choose up to ``count`` distinct Forwards using the target selector."""
        chosen: list[LuaTarget] = []
        excluded: set[PermanentRef] = set()
        for _ in range(max(0, int(count))):
            refs = []
            indices = (
                (self.controller,)
                if scope in ("mine", "self")
                else (
                    (1 - self.controller,)
                    if scope in ("opponent", "opponents")
                    else (self.controller, 1 - self.controller)
                )
            )
            for player_index in indices:
                for index, forward in enumerate(
                    self.game.state.players[player_index].forwards
                ):
                    ref = PermanentRef(player_index, "forwards", index)
                    if ref not in excluded and (
                        max_cost is None or forward.card.cost <= int(max_cost)
                    ):
                        refs.append(ref)
            target = self._choose(tuple(refs))
            if target is None:
                break
            reference = next(
                ref
                for ref in refs
                if self.game.resolve_permanent(ref) is target.permanent
            )
            excluded.add(reference)
            chosen.append(target)
        return self._lua_array(chosen)

    def choose_backup(self) -> LuaTarget | None:
        refs = []
        for player_index in (self.controller, 1 - self.controller):
            player = self.game.state.players[player_index]
            refs.extend(
                PermanentRef(player_index, "backups", index)
                for index in range(len(player.backups))
            )
        return self._choose(tuple(refs))

    def choose_backup_filtered(
        self,
        scope: str = "all",
        min_cost: int | None = None,
        max_cost: int | None = None,
    ) -> LuaTarget | None:
        refs = []
        indices = (
            (self.controller,)
            if scope in ("mine", "self")
            else (
                (1 - self.controller,)
                if scope in ("opponent", "opponents")
                else (self.controller, 1 - self.controller)
            )
        )
        for player_index in indices:
            for index, backup in enumerate(
                self.game.state.players[player_index].backups
            ):
                if (min_cost is None or backup.card.cost >= int(min_cost)) and (
                    max_cost is None or backup.card.cost <= int(max_cost)
                ):
                    refs.append(PermanentRef(player_index, "backups", index))
        return self._choose(tuple(refs))

    def search_card_type(
        self, card_type: str, category: str | None = None, name: str | None = None
    ) -> bool:
        player = self.game.state.players[self.controller]
        wanted_type = str(card_type)
        wanted_name = str(name) if name else None
        candidates = [
            card
            for card in player.deck
            if card.card_type == wanted_type
            and (not category or str(category) in card.categories)
            and (wanted_name is None or _card_name_matches(card, wanted_name))
        ]
        requirement_parts = [wanted_type]
        if category:
            requirement_parts.append(f"Category ({category})")
        if wanted_name:
            requirement_parts.append(f"Card Name ({wanted_name})")
        removed = self._take_search_card(candidates, " ".join(requirement_parts))
        if removed is None:
            return False
        self._put_searched_in_hand(player, removed)
        self.game.state.record(f"{removed.code} is added to {player.name}'s hand")
        return True

    def choose_opponent_forward(self) -> LuaTarget | None:
        return self.choose_forward_filtered("opponent")

    def _blocker_on_field(self) -> Permanent | None:
        """The declared blocking Forward while it is still on the field.

        ``GameState.blocker`` keeps recording the declared blocker after it
        leaves (the attack stays blocked, CR 10.1.3.2 / 10.1.4.1-.2); a
        Forward that left the field is no longer "a Forward blocking" anything
        (10.1.3.2.1), so the script helpers below only see one on the field.
        """
        blocker = self.game.state.blocker
        if blocker is None or not self.game._is_on_field(blocker):
            return None
        return blocker

    def is_blocking(self, target: LuaTarget) -> bool:
        blocker = self._blocker_on_field()
        return blocker is not None and blocker is target.permanent

    def source_is_attacker(self) -> bool:
        """The source is an attacking Forward, alone or in a party (10.1.2.4)."""
        return any(
            member is self.source_card for member in self.game._attacking_members()
        )

    def source_is_blocker(self) -> bool:
        blocker = self._blocker_on_field()
        return blocker is not None and blocker is self.source_card

    def has_blocker(self) -> bool:
        """A declared blocking Forward is still on the field."""
        return self._blocker_on_field() is not None

    def attacking_forward(self) -> LuaTarget | None:
        """The attacking Forward still on the field, if any (CR 10.1.2.4)."""
        members = self.game._attacking_members()
        return self._wrap_target(members[0]) if members else None

    def party_members(self) -> list:
        """Every Forward still on the field in the attacking party (10.1.2.4).

        A lone attacker yields a one-element array; no attack yields empty.
        """
        return self._lua_array(
            [self._wrap_target(member) for member in self.game._attacking_members()]
        )

    def blocking_forward(self) -> LuaTarget | None:
        """The blocking Forward still on the field, if any (CR 10.1.3)."""
        blocker = self._blocker_on_field()
        return self._wrap_target(blocker) if blocker is not None else None

    def has_attacking_element(self, element: str) -> bool:
        """An attacking Forward of ``element`` is still on the field."""
        return any(
            str(element) in self.game.elements_of(member)
            for member in self.game._attacking_members()
        )

    def is_party_attack(self) -> bool:
        return bool(getattr(self.event, "party", False))

    def choose_element(self, exclude_light_dark: bool = False) -> str:
        """Name an Element deterministically for headless resolution."""
        candidates = [
            "Fire",
            "Ice",
            "Wind",
            "Earth",
            "Lightning",
            "Water",
        ]
        if not exclude_light_dark:
            candidates.extend(["Light", "Dark"])
        selector = getattr(self.game, "element_selector", None)
        if selector is not None:
            chosen = selector(self.game, self.controller, self.source_card, candidates)
            if chosen in candidates:
                return chosen
        return candidates[0]

    def search_card_name(self, card_name: str) -> bool:
        """Search for one matching name; controller may find or fail to find."""
        player = self.game.state.players[self.controller]
        wanted = str(card_name)
        candidates = [card for card in player.deck if _card_name_matches(card, wanted)]
        removed = self._take_search_card(candidates, f"Card Name ({wanted})")
        if removed is None:
            return False
        self._put_searched_in_hand(player, removed)
        self.game.state.record(f"{removed.code} is added to {player.name}'s hand")
        return True

    def search_card_names(self, card_names) -> bool:
        """Search for one card whose name matches any supplied name."""
        if hasattr(card_names, "values"):
            card_names = card_names.values()
        wanted_names = [str(name) for name in card_names]
        player = self.game.state.players[self.controller]
        candidates = [
            card
            for card in player.deck
            if any(_card_name_matches(card, name) for name in wanted_names)
        ]
        removed = self._take_search_card(
            candidates, "Card Name (" + " or ".join(wanted_names) + ")"
        )
        if removed is None:
            return False
        self._put_searched_in_hand(player, removed)
        self.game.state.record(f"{removed.code} is added to {player.name}'s hand")
        return True

    def discard_card(self) -> bool:
        """Pay a scripted optional discard using the game's choice hook."""
        player = self.game.state.players[self.controller]
        if not player.hand:
            return False
        # "You may discard": selectors read ``discard_optional`` to offer a
        # way to decline (a ``None`` answer), unlike mandatory discards.
        self.game.discard_optional = True
        self.game.discard_source = self.source_card
        try:
            index = self.game.discard_selector(
                self.game, self.controller, tuple(player.hand)
            )
        finally:
            self.game.discard_optional = False
            self.game.discard_source = None
        if index is None or not 0 <= int(index) < len(player.hand):
            return False
        card = player.hand.pop(int(index))
        player.break_zone.append(card)
        self.game.state.record(f"{card.code} is discarded from hand")
        return True

    def draw(self, amount: int = 1) -> None:
        """The controller draws; drawing from an empty deck loses the game."""
        self.game.draw_cards(self.controller, int(amount))

    def _scope_players(self, scope: str | None) -> tuple[int, ...]:
        """Player indices for a printed player scope.

        ``"mine"``/``"self"`` is the controller, ``"opponent"`` the other player,
        and ``"each"``/``"all"`` both players in turn-player-first order.
        """
        scope = str(scope or "opponent")
        if scope in ("mine", "self", "you"):
            return (self.controller,)
        if scope in ("opponent", "opponents"):
            return (1 - self.controller,)
        if scope in ("each", "all", "both"):
            active = self.game.state.turn_player
            return (active, 1 - active)
        raise ValueError(f"Unknown player scope: {scope!r}")

    def discard_from_hand(self, scope: str = "opponent", count: int = 1) -> int:
        """Each scoped player discards ``count`` cards of their own choice.

        Mandatory: the discarding player (not this ability's controller)
        chooses through ``game.discard_selector``; ``None`` falls back to the
        first card for headless play. A short hand discards what it has.
        Returns the total number of cards discarded.
        """
        total = 0
        for player_index in self._scope_players(scope):
            total += self.game.discard_from_hand(player_index, int(count))
        return total

    def mill(self, scope: str = "opponent", count: int = 1) -> int:
        """Scoped players put the top ``count`` deck cards into their Break Zone.

        Cards move one at a time from the top, so the old top card ends up
        lowest of the batch in the Break Zone. An empty or short deck moves
        what it has; this is not a draw, so it never causes a loss itself.
        Returns the total number of cards moved.
        """
        total = 0
        for player_index in self._scope_players(scope):
            total += len(self.game.mill(player_index, int(count)))
        return total

    def draw_cards(self, scope: str = "mine", count: int = 1) -> int:
        """Scoped players draw ``count`` cards; returns the number drawn."""
        total = 0
        for player_index in self._scope_players(scope):
            total += len(self.game.draw_cards(player_index, int(count)))
        return total

    def discard_card_to_bottom(self) -> bool:
        player = self.game.state.players[self.controller]
        if not player.hand:
            return False
        selector = getattr(self.game, "hand_selector", None)
        index = (
            selector(self.game, self.controller, tuple(player.hand)) if selector else 0
        )
        if index is None or not 0 <= int(index) < len(player.hand):
            return False
        player.deck.append(player.hand.pop(int(index)))
        return True

    def discard_card_mandatory(self) -> bool:
        """Discard one card, defaulting to the first card when no choice hook is set."""
        player = self.game.state.players[self.controller]
        if not player.hand:
            return False
        selector = self.game.discard_selector
        index = selector(self.game, self.controller, tuple(player.hand))
        if index is None:
            index = 0
        if not 0 <= int(index) < len(player.hand):
            return False
        card = player.hand.pop(int(index))
        player.break_zone.append(card)
        self.game.state.record(f"{card.code} is discarded from hand")
        return True

    def return_card_from_break_zone(self, card_type: Any) -> bool:
        """Add a card of ``card_type`` from your Break Zone to your hand.

        With a filter table instead of a type name, the controller chooses
        among the matching cards (:meth:`_return_from_break_zone`).
        """
        if card_type is not None and not isinstance(card_type, str):
            return self._return_from_break_zone(card_type)
        player = self.game.state.players[self.controller]
        for index, card in enumerate(player.break_zone):
            if card_type == "Character" and card.card_type == "Summon":
                continue
            player.hand.append(player.break_zone.pop(index))
            return True
        return False

    def return_forward_from_each_break_zone(self) -> None:
        for player in self.game.state.players:
            for index, card in enumerate(player.break_zone):
                if card.card_type == "Forward":
                    player.hand.append(player.break_zone.pop(index))
                    break

    def choose_character(self, scope: str = "all") -> LuaTarget | None:
        refs = []
        indices = (
            (self.controller,)
            if scope in ("mine", "self")
            else (
                (1 - self.controller,)
                if scope in ("opponent", "opponents")
                else (self.controller, 1 - self.controller)
            )
        )
        for player_index in indices:
            player = self.game.state.players[player_index]
            for zone in ("forwards", "backups", "monsters"):
                refs.extend(
                    PermanentRef(player_index, zone, index)
                    for index in range(len(getattr(player, zone)))
                )
        return self._choose(tuple(refs))

    def _put_searched_in_hand(self, player, card: Card) -> None:
        """Add a searched card to hand; it was revealed (CR 15.1.1.8.1).

        Searching reveals the found card to every player, so each seat
        knows it in hand until it leaves (issue #19 persist mode).
        """
        player.hand.append(card)
        self.game.reveal_cards(
            self.game.state.players.index(player),
            "hand",
            range(len(self.game.state.players)),
            [card],
        )

    def look_at_hand(self, scope: str = "opponent") -> int:
        """The controller looks at the scoped players' hands.

        Generic primitive for "look at your opponent's hand" effects: the
        cards become known to the controller only (issue #19 persist mode)
        while they stay in that hand. Returns the number of cards seen.
        """
        seen = 0
        for player_index in self._scope_players(scope):
            if player_index == self.controller:
                continue
            seen += self.game.look_at_hand(self.controller, player_index)
        return seen

    def discard_opponent_card(self) -> bool:
        """The opponent discards 1 card of their choice from their hand."""
        return self.discard_from_hand("opponent", 1) > 0

    def may(self) -> bool:
        return bool(
            self.game.optional_selector(self.game, self.controller, self.source_card)
        )

    def event_player(self) -> int | None:
        return getattr(self.event, "player", None)

    def leave_zone(self) -> str | None:
        return getattr(self.event, "zone", None)

    def left_card_name(self) -> str | None:
        card = getattr(self.event, "card", None)
        return card.name if card is not None else None

    def left_was_backup(self) -> bool:
        return bool(getattr(self.event, "was_backup", False))

    def left_broken(self) -> bool:
        """The card that left the field was broken (not merely put)."""
        return bool(getattr(self.event, "broken", False))

    def left_cause_kind(self) -> str | None:
        """``"summon"`` / ``"ability"`` / ``"special"`` for a break by a Summon
        or ability, else ``None`` (rule processes, battle)."""
        return getattr(self.event, "cause_kind", None)

    def left_cause_controller(self) -> int | None:
        """The player whose Summon/ability broke the card (see
        :meth:`left_cause_kind`)."""
        return getattr(self.event, "cause_controller", None)

    def damage_opponent(self, amount: int = 1) -> None:
        """ "Deal your opponent N point(s) of damage" (2-015H Comet)."""
        source = self.source_card if isinstance(self.source_card, Permanent) else None
        self.game.damage_player(1 - self.controller, int(amount), source=source)

    def choose_option(self, labels: Any) -> int:
        """A choice made on resolution (not a mode declared on the stack):
        returns the 1-based option. ``game.mode_selector`` decides (default
        the first). "Name 1 Job or 1 Element" (2-087R) uses it."""
        options = [str(label) for label in _spec_strings(labels)]
        if not options:
            raise ValueError("choose_option needs at least one option")
        selector = getattr(self.game, "mode_selector", None)
        index = 0
        # A resolution choice: not asked while the effect only declares its
        # targets on a copy (3-012L Zack).
        if selector is not None and not self._recording:
            picked = selector(self.game, self.controller, self.source_card, options)
            index = int(picked) if picked is not None else 0
            if not 0 <= index < len(options):
                raise ValueError(f"Option out of range: {picked!r}")
        return index + 1

    def mark_once_per_turn(self, key: str = "default") -> bool:
        """Return True the first time this key resolves this turn."""
        source = self.source()
        if source is None:
            return True
        used = source.permanent.once_per_turn_used
        if used.get(str(key)) == self.game.state.turn:
            return False
        used[str(key)] = self.game.state.turn
        return True

    def mark_delayed_break(self, target: LuaTarget) -> None:
        """Watch a permanent: run this card's on_delayed_break on its break."""
        source = self.source_card
        if not isinstance(source, Permanent):
            return
        self.game.register_break_watch(
            target.permanent, self.controller, source, source.card.code
        )

    def at_end_of_turn(self, handler) -> None:
        """Generate "At the end of the turn, <handler>" (CR 11.8.17, 9.5.1.1).

        ``handler(ctx)`` runs once in this turn's End Phase, before the hand
        size discard and the removal of damage / until-end-of-turn effects,
        even if this ability's source has left the field (CR 6.4.2).
        """
        self.game.schedule_end_of_turn(self.controller, self.source_card, handler)

    def own_forward_count(self) -> int:
        return len(self.game.state.players[self.controller].forwards)

    def _hand_play_candidates(
        self,
        kind: str | None = None,
        element: str | None = None,
        max_cost: int | None = None,
        name: str | None = None,
        chooser: int | None = None,
        job: str | None = None,
        exclude_element: str | None = None,
    ) -> list[Card]:
        """Cards in a hand a printed play effect may put onto the field.

        ``chooser`` is the player whose hand is used (default: the controller).

        `kind` is Forward / Backup / Monster / Character (any non-Summon);
        `element` matches any printed Element; `max_cost` is inclusive;
        `job` matches the printed Job; `exclude_element` drops cards of that
        Element ("a Forward of any Element except Ice", 2-034R).
        Hand order is preserved.
        """
        player = self.game.state.players[
            self.controller if chooser is None else chooser
        ]
        wanted_kind = str(kind) if kind else "Character"
        candidates = []
        for card in player.hand:
            if card.card_type == "Summon":
                continue
            if self.game._script_flag(card, "no_effect_play_from_hand"):
                continue  # "cannot be played from your hand due to ..." (3-046H)
            if wanted_kind != "Character" and card.card_type != wanted_kind:
                continue
            if element and str(element) not in card.elements:
                continue
            if max_cost is not None and card.cost > int(max_cost):
                continue
            if name and not _card_name_matches(card, str(name)):
                continue
            if job and (card.job or "").strip().lower() != str(job).strip().lower():
                continue
            if exclude_element and str(exclude_element) in card.elements:
                continue
            candidates.append(card)
        return candidates

    @staticmethod
    def _hand_play_spec(kind: Any) -> dict[str, Any] | None:
        """A filter table passed as ``play_from_hand``'s first argument."""
        if kind is None or isinstance(kind, str):
            return None
        return {
            key: _spec_get(kind, key)
            for key in (
                "kind",
                "element",
                "max_cost",
                "dull",
                "name",
                "optional",
                "scope",
                "job",
                "exclude_element",
            )
        }

    def can_play_from_hand(
        self,
        kind: str | None = None,
        element: str | None = None,
        max_cost: int | None = None,
        name: str | None = None,
    ) -> bool:
        """True when at least one legal card could be played from hand.

        Takes the positional filters, or one table like ``play_from_hand``.
        """
        spec = self._hand_play_spec(kind)
        if spec is not None:
            return bool(
                self._hand_play_candidates(
                    spec["kind"],
                    spec["element"],
                    spec["max_cost"],
                    spec["name"],
                    job=spec["job"],
                    exclude_element=spec["exclude_element"],
                )
            )
        return bool(self._hand_play_candidates(kind, element, max_cost, name))

    def play_from_hand(
        self,
        kind: str | None = None,
        element: str | None = None,
        max_cost: int | None = None,
        dull: bool = False,
        name: str | None = None,
        optional: bool = False,
        scope: str | None = None,
    ) -> bool:
        """Play 1 matching card from hand onto the field without paying its cost.

        The playing player picks among legal cards only
        (search_choice_selector, else first legal in hand order); `optional`
        lets them decline at the chooser. ``scope="opponent"`` encodes "your
        opponent may play ... from his/her hand": the opponent chooses from
        their own hand and the card enters under their control. Returns
        False when nothing was played.

        The filters may instead be one table as the first argument:
        ``{ kind, element, max_cost, dull, name, optional, scope, job,
        exclude_element }``.
        """
        job = exclude_element = None
        spec = self._hand_play_spec(kind)
        if spec is not None:
            kind, element, max_cost = spec["kind"], spec["element"], spec["max_cost"]
            dull, name, optional = spec["dull"], spec["name"], spec["optional"]
            scope, job = spec["scope"], spec["job"]
            exclude_element = spec["exclude_element"]
        if scope in (None, "mine", "self", "own"):
            chooser = self.controller
        elif scope in ("opponent", "opponents"):
            chooser = 1 - self.controller
        else:
            raise ValueError(f"Unknown play_from_hand scope: {scope!r}")
        player = self.game.state.players[chooser]
        candidates = self._hand_play_candidates(
            kind,
            element,
            max_cost,
            name,
            chooser=chooser,
            job=job,
            exclude_element=exclude_element,
        )
        source_label = _source_label(self.source_card)
        effect = _ability_name(self.source_card)
        if not candidates:
            self.game.state.record(
                f"{source_label} - {effect}: no legal card to play from hand"
            )
            return False

        selector = self.game.search_choice_selector
        if selector is None or (len(candidates) == 1 and not optional):
            chosen: Card | None = candidates[0]
        else:
            requirement = (
                f"{element or ''} {kind or 'Character'}".strip()
                + (f" cost {int(max_cost)} or less" if max_cost is not None else "")
                + " + play from hand"
            )
            chosen = selector(
                self.game,
                chooser,
                self.source_card,
                tuple(candidates),
                requirement,
                not optional,
            )
            if chosen is None and not optional:
                chosen = candidates[0]
        if chosen is None:
            self.game.state.record(
                f"{source_label} - {effect}: {player.name} chooses not to play"
            )
            return False
        if not any(chosen is card for card in candidates):
            raise ValueError("Play selection must choose an offered legal hand card")

        for index, card in enumerate(player.hand):
            if card is chosen:
                player.hand.pop(index)
                break
        self.game.state.record(
            f"{source_label} - {effect}: {player.name} plays "
            f"{chosen.code} {chosen.name} from hand"
        )
        self.game.deploy_card(player, chosen, dull=bool(dull), from_zone="hand")
        return True

    def play_character_from_hand(
        self, name: str | None = None, dull: bool = False
    ) -> bool:
        return self.play_from_hand("Character", None, None, dull, name)

    def play_card_from_deck(self, name: str | None = None, dull: bool = False) -> bool:
        if not name:
            return False
        player = self.game.state.players[self.controller]
        wanted = str(name)
        candidates = [card for card in player.deck if _card_name_matches(card, wanted)]
        removed = self._take_search_card(
            candidates, f"Card Name ({wanted}) + play onto field", required=False
        )
        if removed is None:
            return False
        self.game.deploy_card(player, removed, dull=dull, from_zone="deck")
        return True

    def summons_on_stack(self) -> int:
        """How many Summons are on the stack waiting to resolve."""
        return sum(item.kind == "summon" for item in self.game.state.stack)

    def cancel_summon(self, predicate=None) -> bool:
        """ "Choose 1 Summon. Cancel its effect." (CR 11.10 cancel).

        The controller chooses one Summon on the stack
        (``search_choice_selector`` over the Summon cards, else the topmost);
        it is removed from the stack without resolving and put into its
        caster's Break Zone. Either player's Summon may be chosen. Returns
        False when no Summon is on the stack.
        """
        stack = self.game.state.stack
        summons = [
            item
            for item in reversed(stack)
            if item.kind == "summon" and (predicate is None or predicate(item))
        ]
        source_label = _source_label(self.source_card)
        effect = _ability_name(self.source_card)
        if not summons:
            self.game.state.record(f"{source_label} - {effect}: no Summon to cancel")
            return False
        chosen_item = summons[0]
        selector = self.game.search_choice_selector
        if selector is not None and len(summons) > 1:
            cards = tuple(item.card for item in summons)
            picked = selector(
                self.game, self.controller, self.source_card, cards, "Summon", True
            )
            chosen_item = next((item for item in summons if item.card is picked), None)
            if chosen_item is None:
                raise ValueError(f"Summon selection must choose a Summon: {picked!r}")
        stack.remove(chosen_item)
        card = chosen_item.card
        self.game.state.players[chosen_item.controller].break_zone.append(card)
        self.game.state.record(
            f"{source_label} - {effect}: cancels {card.code} {card.name}"
        )
        return True

    def search_remove_card_name(self, card_name: str) -> bool:
        """ "Search for 1 [Card Name (X)] and remove it from the game".

        The controller may fail to find (CR 15.1.1.8.2); returns True only
        when a card was found and removed.
        """
        player = self.game.state.players[self.controller]
        wanted = str(card_name)
        candidates = [card for card in player.deck if _card_name_matches(card, wanted)]
        removed = self._take_search_card(
            candidates, f"Card Name ({wanted}) + remove from the game"
        )
        if removed is None:
            return False
        player.removed_from_game.append(removed)
        self.game.state.record(f"{removed.code} is removed from the game")
        return True

    def return_source_to_field(self, dull: bool = False) -> LuaTarget | None:
        """Return this ability's source card from its Break Zone onto the field.

        For "When X is put from the field into the Break Zone, ... return X
        onto the field". The card must still be in its owner's (the
        controller's) Break Zone; otherwise nothing happens. It enters as a
        new object (entry triggers run, it entered this turn).
        """
        card = _source_card(self.source_card)
        player = self.game.state.players[self.controller]
        if card is None:
            return None
        index = next(
            (i for i, candidate in enumerate(player.break_zone) if candidate is card),
            None,
        )
        source_label = _source_label(self.source_card)
        effect = _ability_name(self.source_card)
        if index is None:
            self.game.state.record(
                f"{source_label} - {effect}: {card.name} is no longer in the Break Zone"
            )
            return None
        player.break_zone.pop(index)
        self.game.state.record(
            f"{source_label} - {effect}: returns {card.code} {card.name} onto the field"
            + (" dull" if dull else "")
        )
        permanent = self.game.deploy_card(
            player, card, dull=bool(dull), from_zone="break_zone"
        )
        if not any(
            permanent is candidate for candidate in self.game._all_permanents(player)
        ):
            return None
        return self._wrap_target(permanent)

    def divide_damage(self, targets: Any, total: int, unit: int = 1000) -> list:
        """ "Divide <total> damage among them as you like. (Unit must be <unit>.)"

        ``targets`` are chosen ``LuaTarget`` objects. The controller splits
        ``total`` with ``Game.damage_division_selector(game, controller,
        source, permanents, total, unit) -> amounts`` (default: one unit at a
        time round-robin); every chosen target receives at least ``unit``,
        amounts are multiples of ``unit`` and sum to ``total``. The damage
        is dealt simultaneously. Returns the amounts as a Lua array.
        """
        if hasattr(targets, "values"):
            targets = list(targets.values())
        targets = [target for target in targets if target is not None]
        total, unit = int(total), int(unit)
        if not targets:
            return self._lua_array([])
        if unit <= 0 or total % unit or total < unit * len(targets):
            raise ValueError("Damage cannot be divided among these targets")
        permanents = tuple(target.permanent for target in targets)
        selector = getattr(self.game, "damage_division_selector", None)
        if selector is None:
            amounts = [0] * len(targets)
            for step in range(total // unit):
                amounts[step % len(targets)] += unit
        else:
            amounts = [
                int(amount)
                for amount in selector(
                    self.game,
                    self.controller,
                    self.source_card,
                    permanents,
                    total,
                    unit,
                )
            ]
        if (
            len(amounts) != len(targets)
            or sum(amounts) != total
            or any(amount < unit or amount % unit for amount in amounts)
        ):
            raise ValueError(
                f"Damage division must give each target a positive multiple of "
                f"{unit} summing to {total}: {amounts!r}"
            )
        for target, amount in zip(targets, amounts):
            target.deal_damage(amount)
        return self._lua_array(amounts)

    def is_my_turn(self) -> bool:
        """True while the ability's controller is the turn player."""
        return self.game.state.turn_player == self.controller

    def play_from_break_zone(
        self,
        kind: str = "Forward",
        max_cost: int | None = None,
        dull: bool = False,
    ) -> LuaTarget | None:
        """Choose 1 ``kind`` card from your Break Zone and play it onto the field.

        ``kind`` is ``"Forward"`` or ``"Character"`` (Forward/Backup/Monster);
        ``max_cost`` is inclusive. Only the controller's own Break Zone is
        searched, so the played card is owned and controlled by them. Cards the
        controller could not have on the field (duplicate non-generic name,
        second Light/Dark) are not legal choices. The choice is required when
        any legal card exists; with none the effect does nothing. Entry
        triggers of the played card resolve via ``deploy_card``.
        """
        kind = str(kind)
        if kind == "Character":
            kinds = {"Forward", "Backup", "Monster"}
        elif kind in ("Forward", "Backup", "Monster"):
            kinds = {kind}
        else:
            raise ValueError(f"Unsupported Break Zone play kind: {kind}")
        player = self.game.state.players[self.controller]
        candidates = [
            card
            for card in player.break_zone
            if card.card_type in kinds
            and (max_cost is None or card.cost <= int(max_cost))
            and not self.game._duplicate_name_blocked(player, card)
            and self.game._light_dark_play_allowed(player, card)
        ]
        source_label = _source_label(self.source_card)
        effect = _ability_name(self.source_card)
        cost_text = f" of cost {int(max_cost)} or less" if max_cost is not None else ""
        requirement = f"{kind}{cost_text} from your Break Zone + play onto field"
        if not candidates:
            self.game.state.record(
                f"{source_label} - {effect}: no {kind}{cost_text} in Break Zone"
            )
            return None
        if self.game.search_choice_selector is None:
            chosen = candidates[0]
        else:
            chosen = self.game.search_choice_selector(
                self.game,
                self.controller,
                self.source_card,
                tuple(candidates),
                requirement,
                True,
            )
        if chosen is None:
            raise ValueError(f"Required choice must choose: {requirement}")
        offered = next((card for card in candidates if card is chosen), None)
        if offered is None:
            offered = next((card for card in candidates if card == chosen), None)
        if offered is None:
            raise ValueError(
                f"Break Zone selection must choose an offered card: {chosen!r}"
            )
        index = next(i for i, card in enumerate(player.break_zone) if card is offered)
        card = player.break_zone.pop(index)
        self.game.state.record(
            f"{source_label} - {effect}: chooses {card.code} {card.name} "
            "from the Break Zone"
        )
        permanent = self.game.deploy_card(
            player, card, dull=bool(dull), from_zone="break_zone"
        )
        if not any(
            permanent is candidate for candidate in self.game._all_permanents(player)
        ):
            return None
        return self._wrap_target(permanent)

    def choose_backups(
        self, count: int, scope: str = "mine", up_to: bool = False
    ) -> list:
        """Choose Backups one at a time; `up_to` lets the chooser stop early."""
        resolver = self.game.ability_resolver
        previous = resolver.target_declinable
        resolver.target_declinable = bool(up_to)
        try:
            return self._choose_backups(count, scope)
        finally:
            resolver.target_declinable = previous

    def _choose_backups(self, count: int, scope: str) -> list:
        chosen: list[LuaTarget] = []
        excluded: set[PermanentRef] = set()
        indices = (
            (self.controller,)
            if scope in ("mine", "self")
            else (
                (1 - self.controller,)
                if scope in ("opponent", "opponents")
                else (self.controller, 1 - self.controller)
            )
        )
        for _ in range(max(0, int(count))):
            refs = []
            for player_index in indices:
                for index in range(len(self.game.state.players[player_index].backups)):
                    ref = PermanentRef(player_index, "backups", index)
                    if ref not in excluded:
                        refs.append(ref)
            target = self._choose(tuple(refs))
            if target is None:
                break
            reference = next(
                ref
                for ref in refs
                if self.game.resolve_permanent(ref) is target.permanent
            )
            excluded.add(reference)
            chosen.append(target)
        return self._lua_array(chosen)

    def search_play_forwards_distinct_elements(
        self, cost: int, max_count: int = 4
    ) -> list:
        """Search + play up to N cost-N Forwards with distinct printed Elements.

        The controller chooses cards + which to omit; matching cards are not
        automatically taken. `search_choice_selector=None` retains deterministic
        first-legal fallback for automated play.
        """
        player = self.game.state.players[self.controller]
        max_count = max(0, int(max_count))
        matching = [
            card
            for card in player.deck
            if card.card_type == "Forward" and card.cost == int(cost)
        ]
        chosen: list[Card] = []
        chosen_elements: set[str] = set()
        remaining = list(matching)
        source_label = _source_label(self.source_card)
        effect = _ability_name(self.source_card)

        for _ in range(max_count):
            available = [
                card
                for card in remaining
                if card.element is not None and card.element not in chosen_elements
            ]
            if not available:
                break
            if self.game.search_choice_selector is None:
                picked = available[0]
            else:
                picked = self.game.search_choice_selector(
                    self.game,
                    self.controller,
                    self.source_card,
                    tuple(available),
                    "Forward + cost "
                    + str(cost)
                    + " + unused Element (choose up to "
                    + str(max_count)
                    + ")",
                    False,
                )
            if picked is None:
                break
            if not any(picked is card or picked == card for card in available):
                raise ValueError(
                    "Search selection must choose an offered matching card"
                )
            chosen.append(picked)
            chosen_elements.add(str(picked.element))
            remaining = [
                card for card in remaining if not (card is picked or card == picked)
            ]

        if chosen:
            self.game.state.record(
                f"{source_label} - {effect}: searches; chooses "
                + ", ".join(card.code + " " + card.name for card in chosen)
            )
        elif matching:
            self.game.state.record(f"{source_label} - {effect}: chooses not to find")
        else:
            self.game.state.record(f"{source_label} - {effect}: finds no matching card")

        # Reveal/set aside matches, shuffle, then follow printed instructions.
        for card in chosen:
            for index, deck_card in enumerate(player.deck):
                if deck_card is card or deck_card == card:
                    player.deck.pop(index)
                    break
        shuffle(self.game.rng, player.deck)

        played = []
        for card in chosen:
            permanent = self.game.deploy_card(
                player, card, suppress_auto=True, from_zone="deck"
            )
            played.append(self._wrap_target(permanent))
        return self._lua_array(played)

    def search_card_job(self, job: str) -> bool:
        player = self.game.state.players[self.controller]
        wanted_job = str(job).strip().lower()
        candidates = [
            card for card in player.deck if card.job.strip().lower() == wanted_job
        ]
        removed = self._take_search_card(candidates, f"Job ({job})")
        if removed is None:
            return False
        self._put_searched_in_hand(player, removed)
        self.game.state.record(f"{removed.code} is added to {player.name}'s hand")
        return True

    def remove_top_card_from_game(self) -> Card | None:
        player = self.game.state.players[self.controller]
        if not player.deck:
            return None
        card = player.deck.pop(0)
        player.removed_from_game.append(card)
        return card

    def play_summon_from_hand(self, max_cost: int) -> bool:
        """ "Cast 1 Summon of cost N or less from your hand without paying the
        cost" (2-128C): the controller chooses which (``search_choice_selector``
        when set; default the first in hand order). It is cast normally (uses
        the stack). Returns False when no Summon qualifies."""
        player = self.game.state.players[self.controller]
        candidates = [
            card
            for card in player.hand
            if card.card_type == "Summon" and card.cost <= int(max_cost)
        ]
        if not candidates:
            self.game.state.record(
                f"{_source_label(self.source_card)} - "
                f"{_ability_name(self.source_card)}: no Summon to cast"
            )
            return False
        chosen = candidates[0]
        selector = self.game.search_choice_selector
        if selector is not None and len(candidates) > 1:
            picked = selector(
                self.game,
                self.controller,
                self.source_card,
                tuple(candidates),
                f"Summon of cost {int(max_cost)} or less + cast without paying",
                True,
            )
            chosen = next((card for card in candidates if card is picked), None)
            if chosen is None:
                raise ValueError(f"Summon selection must choose a Summon: {picked!r}")
        index = next(i for i, card in enumerate(player.hand) if card is chosen)
        player.hand.pop(index)
        self.game.cast_summon(player, chosen, self.controller)
        return True

    # ------------------------------------------------------------------
    # Opus II helpers
    # ------------------------------------------------------------------
    def entered_from(self) -> str | None:
        """Zone the entering card came from (``"hand"``, ``"deck"``,
        ``"break_zone"``, ...)."""
        return getattr(self.event, "from_zone", None)

    def entered(self) -> LuaTarget | None:
        """The Character whose entry triggered this ability."""
        if not isinstance(self.event, CardEnteredField):
            return None
        return self._wrap_target(self.event.source)

    def chosen_target(self) -> LuaTarget | None:
        """The Character chosen in a "when chosen" auto-ability."""
        if not isinstance(self.event, CardChosen):
            return None
        return self._wrap_target(self.event.source)

    def chosen_by_summon(self) -> bool:
        """The "when chosen" choice was made by a Summon (not an ability)."""
        by = getattr(self.event, "by", None)
        return isinstance(by, Card) and by.card_type == "Summon"

    def select_mode(self, labels: Any, available: Any = None) -> int:
        """ "Select 1 of the N following actions": returns the 1-based mode.

        ``available`` (optional, parallel booleans) marks the modes that can
        be selected: a mode whose "choose" has no legal choice cannot be
        (CR 11.8.10.2, 11.3.3). ``game.mode_selector(game, controller,
        source, labels) -> index`` picks among the selectable labels
        (0-based in that list); default the first. Modes are selected as the
        Summon is cast or the auto-ability is put on the stack (11.3.4,
        11.8.10) and replayed on resolution. Returns 0 when no mode can be
        selected.
        """
        options = [str(label) for label in _spec_strings(labels)]
        if not options:
            raise ValueError("select_mode needs at least one mode")
        allowed = list(range(len(options)))
        if available is not None:
            flags = (
                [bool(flag) for _, flag in sorted(available.items())]
                if hasattr(available, "items")
                else [bool(flag) for flag in available]
            )
            allowed = [i for i in allowed if i < len(flags) and flags[i]]
        declaration = self.declaration
        if declaration is not None and not declaration.recording:
            recorded = declaration.next_mode()
            if recorded is not None:
                return recorded + 1
        if not allowed:
            self.game.state.record(
                f"{_source_label(self.source_card)} - "
                f"{_ability_name(self.source_card)}: no mode can be selected"
            )
            return 0
        selector = getattr(self.game, "mode_selector", None)
        index = allowed[0]
        if selector is not None:
            offered = [options[i] for i in allowed]
            picked = selector(self.game, self.controller, self.source_card, offered)
            position = int(picked) if picked is not None else 0
            if not 0 <= position < len(allowed):
                raise ValueError(f"Mode selection out of range: {picked!r}")
            index = allowed[position]
        if declaration is not None and declaration.recording:
            declaration.modes.append(index)
        self.game.state.record(
            f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}: "
            f'selects "{options[index]}"'
        )
        return index + 1

    def name_job(self) -> str:
        """ "Name 1 Job": ``game.job_selector`` picks among every printed Job
        in the card database (default: the first, alphabetically)."""
        jobs = _all_jobs()
        selector = getattr(self.game, "job_selector", None)
        chosen = jobs[0]
        if selector is not None:
            picked = selector(self.game, self.controller, self.source_card, jobs)
            if picked is not None:
                chosen = str(picked)
        self.game.state.record(
            f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}: "
            f"names Job {chosen}"
        )
        return chosen

    def add_turn_effect(self, kind: str, data: Any = None) -> None:
        """Start a game-level "this turn" effect (``Game.add_turn_effect``)."""
        values = {}
        if data is not None:
            for key, value in data.items() if hasattr(data, "items") else ():
                values[str(key)] = value
        self.game.add_turn_effect(self.controller, kind, values, self.source_card)
        self.game.state.record(
            f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}: "
            f"{kind} this turn"
        )

    def select_permanent(
        self, spec: Any = None, chooser: str = "mine"
    ) -> LuaTarget | None:
        """A player selects 1 of their own matching Characters (not a
        "choose": no target, "cannot be chosen" does not apply, decided on
        resolution). ``chooser``: ``"mine"`` (this ability's controller) or
        ``"opponent"`` ("Opponent puts 1 attacking Forward into the Break
        Zone", 2-044R; "your opponent puts 1 Character from his field", 2-041H).
        ``spec`` takes the ``choose_targets`` filters; its ``scope`` is the
        chooser's own field.
        """
        picker = self.controller if chooser in ("mine", "self") else 1 - self.controller
        scope = "mine" if picker == self.controller else "opponent"
        filters = {key: _spec_get(spec, key) for key in _SPEC_KEYS}
        filters["scope"] = scope
        refs = self._matching_refs(filters)
        if not refs:
            self.game.state.record(
                f"{_source_label(self.source_card)} - "
                f"{_ability_name(self.source_card)}: nothing to select"
            )
            return None
        recording = self.declaration is not None and self.declaration.recording
        if recording:
            picked = refs[0]
        else:
            picked = self.game.ability_resolver.target_selector(
                self.game, picker, self.source_card, refs
            )
            if picked is None or picked not in refs:
                raise ValueError(f"A matching Character must be selected: {picked!r}")
        permanent = self.game.resolve_permanent(picked)
        self.game.state.record(
            f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}: "
            f"{self.game.state.players[picker].name} selects {_permanent_label(permanent)}"
        )
        return self._wrap_target(permanent)

    def _break_zone_candidates(self, spec: Any) -> list[Card]:
        """Cards in your Break Zone matching a ``return_card_from_break_zone``
        filter table."""
        card_type = str(_spec_get(spec, "type") or "Character")
        elements = set(_spec_strings(_spec_get(spec, "element")))
        jobs = {job.lower() for job in _spec_strings(_spec_get(spec, "job"))}
        names = _spec_strings(_spec_get(spec, "name"))
        max_cost = _spec_get(spec, "max_cost")
        player = self.game.state.players[self.controller]
        candidates = []
        for card in player.break_zone:
            if card_type == "Character":
                if card.card_type == "Summon":
                    continue
            elif card.card_type != card_type:
                continue
            if elements and not elements & set(card.elements):
                continue
            if jobs and (card.job or "").strip().lower() not in jobs:
                continue
            if names and not any(_card_name_matches(card, name) for name in names):
                continue
            if max_cost is not None and card.cost > int(max_cost):
                continue
            candidates.append(card)
        return candidates

    def has_break_zone_card(self, spec: Any = None) -> bool:
        """Whether a "Choose 1 <filter> card from your Break Zone" has a
        legal choice (same filter table as ``return_card_from_break_zone``)."""
        return bool(self._break_zone_candidates(spec))

    def _return_from_break_zone(self, spec: Any = None) -> bool:
        """ "Choose 1 <filter> card from your Break Zone. Add it to your hand."

        ``spec``: ``type`` (Forward/Backup/Monster/Summon/Character),
        ``element``, ``job``, ``name``, ``max_cost``. The controller chooses
        through ``search_choice_selector`` (required when a card matches;
        default the first). The choice is a "choose", so it is declared as
        the Summon/ability is put on the stack and only re-checked on
        resolution (CR 11.11.2). Returns True when a card was added to the
        hand.
        """
        card_type = str(_spec_get(spec, "type") or "Character")
        player = self.game.state.players[self.controller]
        candidates = self._break_zone_candidates(spec)
        source_label = _source_label(self.source_card)
        effect = _ability_name(self.source_card)
        requirement = f"{card_type} from your Break Zone + add to hand"
        declaration = self.declaration
        if declaration is not None and not declaration.recording:
            declared, card = declaration.next_card()
            if declared:
                if card is None or not any(card is other for other in candidates):
                    self.game.state.record(
                        f"{source_label} - {effect}: the chosen card is no longer "
                        "in the Break Zone"
                    )
                    return False
                return self._take_from_break_zone(player, card)
        if not candidates:
            self.game.state.record(
                f"{source_label} - {effect}: no matching card in the Break Zone"
            )
            return False
        chosen = candidates[0]
        if declaration is not None and declaration.recording:
            if declaration.card_selector is not None:
                picked = declaration.card_selector(tuple(candidates), requirement)
                chosen = next((c for c in candidates if c is picked), candidates[0])
            declaration.cards.append(chosen)
            return self._take_from_break_zone(player, chosen)
        selector = self.game.search_choice_selector
        if selector is not None:
            picked = selector(
                self.game,
                self.controller,
                self.source_card,
                tuple(candidates),
                requirement,
                True,
            )
            chosen = next((card for card in candidates if card is picked), None)
            if chosen is None:
                raise ValueError(f"Break Zone selection must choose a card: {picked!r}")
        return self._take_from_break_zone(player, chosen)

    def _take_from_break_zone(self, player, chosen: Card) -> bool:
        source_label = _source_label(self.source_card)
        effect = _ability_name(self.source_card)
        index = next(i for i, card in enumerate(player.break_zone) if card is chosen)
        player.break_zone.pop(index)
        self._put_searched_in_hand(player, chosen)
        self.game.state.record(
            f"{source_label} - {effect}: adds {chosen.code} {chosen.name} "
            "from the Break Zone to the hand"
        )
        return True

    def may_pay(self, cost: Any, scope: str = "mine") -> bool:
        """ "You may pay <cost>": True when the scoped player chose to pay it.

        ``cost`` is a CP list like an activated ``cp_cost``. The payer is the
        controller, or the opponent with ``scope = "opponent"`` ("if your
        opponent doesn't pay", 3-045R Qun'mi). With no legal payment the
        answer is False without asking. Otherwise ``optional_selector``
        decides whether to pay and ``game.effect_payment_selector`` picks the
        payment (default first). Nothing is paid (False) while the effect is
        only declaring its targets on a copy: it is a resolution choice.
        """
        if self._recording:
            return False
        payer = self._scope_players(scope)[0]
        cp_cost = tuple(str(item) for item in _spec_strings(cost))
        payments = self.game.ability_payments(cp_cost, player_index=payer, limit=256)
        source_label = _source_label(self.source_card)
        effect = _ability_name(self.source_card)
        if payer != self.controller:
            effect = f"{effect}: {self.game.state.players[payer].name}"
        if not payments:
            self.game.state.record(f"{source_label} - {effect}: cannot pay")
            return False
        if not self.game.optional_selector(self.game, payer, self.source_card):
            self.game.state.record(f"{source_label} - {effect}: chooses not to pay")
            return False
        payment = payments[0]
        selector = getattr(self.game, "effect_payment_selector", None)
        if selector is not None:
            payment = selector(self.game, payer, self.source_card, payments)
            if payment is None:
                self.game.state.record(f"{source_label} - {effect}: chooses not to pay")
                return False
            if payment not in payments:
                raise ValueError(
                    f"Payment must be one of the offered payments: {payment!r}"
                )
        self.game.pay_ability(payment, player_index=payer)
        self.game.state.record(
            f"{source_label} - {effect}: pays " + ", ".join(payment.spent_cp)
        )
        return True

    def hand_to_bottom(self, count: int) -> int:
        """Place ``count`` cards from your hand at the bottom of your deck in
        the order chosen (``game.hand_selector``; default the first card each
        time). Returns how many were placed."""
        player = self.game.state.players[self.controller]
        selector = getattr(self.game, "hand_selector", None)
        placed = 0
        for _ in range(max(0, int(count))):
            if not player.hand:
                break
            index = (
                selector(self.game, self.controller, tuple(player.hand))
                if selector
                else 0
            )
            if index is None or not 0 <= int(index) < len(player.hand):
                index = 0
            player.deck.append(player.hand.pop(int(index)))
            placed += 1
        if placed:
            self.game.state.record(
                f"{self.game.state.players[self.controller].name} places {placed} "
                "card(s) from hand at the bottom of the deck"
            )
        return placed

    def search_summon_cast(self) -> int | None:
        """ "Search for 1 Summon and cast it without paying the cost. If you do
        not cast it, put the Summon into the Break Zone" (2-142R Lenne).

        The controller may fail to find. A found Summon is cast for free
        (it uses the stack) if ``may()`` agrees, else put into the Break
        Zone. Returns the cast Summon's cost, or ``None``.
        """
        player = self.game.state.players[self.controller]
        candidates = [card for card in player.deck if card.card_type == "Summon"]
        found = self._take_search_card(candidates, "Summon + cast without paying")
        if found is None:
            return None
        if self.may():
            self.game.state.record(
                f"{_source_label(self.source_card)} - "
                f"{_ability_name(self.source_card)}: casts {found.code} {found.name} "
                "without paying the cost"
            )
            self.game.cast_summon(player, found, self.controller)
            return found.cost
        player.break_zone.append(found)
        self.game.state.record(f"{found.code} is put in the Break Zone")
        return None

    def cancel_summon_targeting_mine(self) -> bool:
        """ "Choose 1 Summon targeting a Character you control. Cancel its
        effect." (2-080C Carbuncle): only Summons on the stack whose declared
        targets include a Character this ability's controller controls."""
        mine = self.game.state.players[self.controller]
        return self.cancel_summon(
            lambda item: any(
                any(
                    target is candidate for candidate in self.game._all_permanents(mine)
                )
                for target in item.targets
            )
        )

    def enforce_field_limits(self) -> None:
        """Re-check the one-Light/Dark and name rules after an effect changed
        Elements (2-087R naming Light or Dark)."""
        self.game._enforce_field_limits(self.game.state.players[self.controller])

    def highest_power_forward(self) -> int:
        player = self.game.state.players[self.controller]
        return max(
            (self.game.power_of(forward) for forward in player.forwards), default=0
        )

    # ------------------------------------------------------------------
    # Opus III (issue #36) shared helpers
    # ------------------------------------------------------------------
    @property
    def _recording(self) -> bool:
        """True while the effect runs on a copy to declare its targets."""
        return self.declaration is not None and self.declaration.recording

    def hand_count(self, scope: str = "mine") -> int:
        """Cards in the scoped players' hands ("for each card in your hand")."""
        return sum(
            len(self.game.state.players[index].hand)
            for index in self._scope_players(scope)
        )

    def count(self, spec: Any = None) -> int:
        """``count_matching`` for this ability's controller and source."""
        return count_matching(self.game, self.controller, self.source_card, spec)

    def condition(self, spec: Any = None) -> bool:
        """``condition_met`` for this ability's controller and source."""
        return condition_met(self.game, self.controller, self.source_card, spec)

    def damage_player(self, scope: str = "opponent", amount: int = 1) -> None:
        """Deal ``amount`` points of damage to the scoped player(s).

        The ability's source deals it (a Summon has no dealing Character).
        Uses the engine damage process (Damage Zone, EX Bursts, loss check).
        """
        source = self.source_card if isinstance(self.source_card, Permanent) else None
        for index in self._scope_players(scope):
            self.game.damage_player(index, int(amount), source=source)

    # -- the triggering event ------------------------------------------------
    def entered_controller(self) -> int | None:
        """Controller of the Character that entered (None if it left)."""
        if not isinstance(self.event, CardEnteredField):
            return None
        return self.game._owner_index(self.event.source)

    def chooser(self) -> LuaTarget | None:
        """The Character whose ability chose (``CardChosen``), on the field."""
        by = getattr(self.event, "by", None)
        if not isinstance(by, Permanent) or self.game._owner_index(by) is None:
            return None
        return self._wrap_target(by)

    def cancel_chooser_effect(self) -> bool:
        """Cancel the effect of the Summon/ability that chose (3-045R).

        It still resolves (a Summon still goes to the Break Zone) but does
        nothing. Only a choice declared as it went on the stack can be
        cancelled; returns False otherwise.
        """
        declaration = getattr(self.event, "declaration", None)
        if declaration is None:
            return False
        declaration.cancelled = True
        by = getattr(self.event, "by", None)
        self.game.state.record(
            f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}: "
            f"the effect of {_source_label(by)} will be cancelled"
        )
        return True

    # -- player choices --------------------------------------------------------
    def select_number(self, scope: str = "mine") -> int:
        """ "Select 1 number" on resolution (3-112H Exodus).

        Any non-negative integer may be selected; the options are 0 up to
        one more than the highest cost of a Forward on the field (every
        larger number has the same effect as that one). The scoped player
        picks through ``Game.mode_selector`` (default 0); returns the number.
        """
        highest = max(
            (
                forward.card.cost
                for player in self.game.state.players
                for forward in player.forwards
            ),
            default=0,
        )
        numbers = [str(number) for number in range(highest + 2)]
        selector = getattr(self.game, "mode_selector", None)
        if self._recording or selector is None:
            return 0
        chooser = self._scope_players(scope)[0]
        picked = selector(self.game, chooser, self.source_card, numbers)
        index = 0 if picked is None else int(picked)
        if not 0 <= index < len(numbers):
            raise ValueError(f"Number selection out of range: {picked!r}")
        self.game.state.record(
            f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}: "
            f"{self.game.state.players[chooser].name} selects {index}"
        )
        return index

    def _select_refs(
        self,
        refs: tuple[PermanentRef, ...],
        chooser: int,
        min_count: int,
        max_count: int,
    ) -> tuple[PermanentRef, ...]:
        """A "select" among field refs by ``chooser``: not a target choice.

        No "cannot be chosen" filtering, no "when chosen" triggers and never
        declared (CR 11.11.5.1); made on resolution.
        """
        max_count = min(max_count, len(refs))
        min_count = min(min_count, max_count)
        if max_count == 0:
            return ()
        if self._recording:
            return tuple(refs[:min_count])
        resolver = self.game.ability_resolver
        if max_count == 1:
            previous = resolver.target_declinable
            resolver.target_declinable = min_count == 0
            try:
                picked = resolver.target_selector(
                    self.game, chooser, self.source_card, refs
                )
            finally:
                resolver.target_declinable = previous
            if picked is None:
                if min_count:
                    picked = refs[0]
                else:
                    return ()
            if picked not in refs:
                raise ValueError(f"Selection must choose an offered card: {picked!r}")
            return (picked,)
        chooser_fn = resolver.multi_target_selector or sequential_target_selection
        selected = tuple(
            chooser_fn(self.game, chooser, self.source_card, refs, min_count, max_count)
            or ()
        )
        if len(set(selected)) != len(selected) or not (
            min_count <= len(selected) <= max_count
        ):
            raise ValueError(f"Selection must pick {min_count}-{max_count} cards")
        if any(ref not in refs for ref in selected):
            raise ValueError("Selection must choose offered cards")
        return selected

    def select_targets(self, spec: Any = None) -> list:
        """ "Select" field cards matching ``spec`` (not "choose").

        Same spec as ``choose_targets`` (``count``, ``up_to``) plus
        ``chooser`` (``"mine"`` default / ``"opponent"``: who selects, "your
        opponent selects 1 Forward", 3-087H). Returns a Lua array.
        """
        refs = self._matching_refs(spec)
        count = _spec_get(spec, "count")
        max_count = max(0, int(count if count is not None else 1))
        min_count = 0 if _spec_get(spec, "up_to") else max_count
        chooser = self._scope_players(str(_spec_get(spec, "chooser") or "mine"))[0]
        selected = self._select_refs(refs, chooser, min_count, max_count)
        targets = [
            self._wrap_target(self.game.resolve_permanent(ref)) for ref in selected
        ]
        if targets and not self._recording:
            labels = ", ".join(_permanent_label(t.permanent) for t in targets)
            self.game.state.record(
                f"{_source_label(self.source_card)} - "
                f"{_ability_name(self.source_card)}: "
                f"{self.game.state.players[chooser].name} selects {labels}"
            )
        return self._lua_array(targets)

    def select_target(self, spec: Any = None) -> LuaTarget | None:
        """Single-card form of ``select_targets``."""
        single = dict(_spec_to_dict(spec), count=1)
        selected = self.select_targets(single)
        values = list(selected.values()) if hasattr(selected, "values") else selected
        return values[0] if values else None

    # -- cards in hidden / public zones ----------------------------------------
    def _card_requirement(self, spec: Any, suffix: str = "") -> str:
        parts = []
        for key in ("element", "kind", "job", "category", "name"):
            values = _spec_strings(_spec_get(spec, key))
            if values:
                prefix = {"job": "Job ", "category": "Category ", "name": "Card Name "}
                parts.append(prefix.get(key, "") + " or ".join(values))
        for alternative in _spec_list(spec, "any_of"):
            parts.append("(" + self._card_requirement(alternative) + ")")
        if _spec_get(spec, "max_cost") is not None:
            parts.append(f"cost {int(_spec_get(spec, 'max_cost'))} or less")
        if _spec_get(spec, "min_cost") is not None:
            parts.append(f"cost {int(_spec_get(spec, 'min_cost'))} or more")
        if _spec_list(spec, "cost"):
            parts.append(
                "cost " + "/".join(str(int(c)) for c in _spec_list(spec, "cost"))
            )
        text = " ".join(parts) or "card"
        return text + (f" + {suffix}" if suffix else "")

    def search(self, spec: Any = None, required: bool = False) -> Card | None:
        """ "Search for 1 <spec>": returns the found card (set aside) or nil.

        The deck is searched and shuffled (CR 15.1.1.8); the controller may
        fail to find unless ``required``. The script then moves the found
        card with ``add_to_hand`` / ``play_card`` / ``put_on_top_of_deck`` /
        ``cast_free`` / ``put_card_in_break_zone``.
        """
        player = self.game.state.players[self.controller]
        candidates = [card for card in player.deck if card_matches(card, spec)]
        return self._take_search_card(
            candidates, self._card_requirement(spec), required=bool(required)
        )

    def _detach_card(self, card: Card) -> str | None:
        """Take ``card`` (by identity) out of the controller's card zones.

        Returns the zone it left, or None for a card already set aside
        (a searched card).
        """
        player = self.game.state.players[self.controller]
        for zone in ("hand", "break_zone", "deck", "removed_from_game"):
            cards = getattr(player, zone)
            for index, candidate in enumerate(cards):
                if candidate is card:
                    cards.pop(index)
                    return zone
        return None

    def add_to_hand(self, card: Card) -> None:
        """Put ``card`` into the controller's hand (it is known to all)."""
        zone = self._detach_card(card)
        player = self.game.state.players[self.controller]
        self._put_searched_in_hand(player, card)
        origin = f" from the {zone.replace('_', ' ')}" if zone else ""
        self.game.state.record(f"{card.code} is added to {player.name}'s hand{origin}")

    def play_card(self, card: Card, dull: bool = False) -> LuaTarget | None:
        """Play ``card`` (a Character) onto the field without paying its cost."""
        if card.card_type == "Summon":
            raise ValueError("play_card puts Characters onto the field")
        player = self.game.state.players[self.controller]
        if self.game._duplicate_name_blocked(
            player, card
        ) or not self.game._light_dark_play_allowed(player, card):
            self.game.state.record(f"{card.code} cannot be played onto the field")
            return None
        zone = self._detach_card(card)
        permanent = self.game.deploy_card(player, card, dull=bool(dull), from_zone=zone)
        if not any(p is permanent for p in self.game._all_permanents(player)):
            return None
        return self._wrap_target(permanent)

    def cast_free(self, card: Card) -> None:
        """Cast the Summon ``card`` without paying its cost (it goes on the
        stack; its choices are declared as it is cast)."""
        if card.card_type != "Summon":
            raise ValueError("cast_free casts Summons")
        self._detach_card(card)
        player = self.game.state.players[self.controller]
        self.game.state.record(
            f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}: "
            f"casts {card.code} {card.name} without paying its cost"
        )
        self.game.cast_summon(player, card, self.controller)

    def put_on_top_of_deck(self, card: Card) -> None:
        self._detach_card(card)
        self.game.state.players[self.controller].deck.insert(0, card)
        self.game.state.record(f"{card.code} is put on top of the deck")

    def put_on_bottom_of_deck(self, card: Card) -> None:
        self._detach_card(card)
        self.game.state.players[self.controller].deck.append(card)
        self.game.state.record(f"{card.code} is put at the bottom of the deck")

    def put_card_in_break_zone(self, card: Card) -> None:
        self._detach_card(card)
        self.game.state.players[self.controller].break_zone.append(card)
        self.game.state.record(f"{card.code} is put into the Break Zone")

    def remove_card_from_game(self, card: Card) -> None:
        """Remove ``card`` from any player's Break Zone / zones from the game."""
        for player in self.game.state.players:
            for zone in ("break_zone", "hand", "deck"):
                cards = getattr(player, zone)
                for index, candidate in enumerate(cards):
                    if candidate is card:
                        cards.pop(index)
                        player.removed_from_game.append(card)
                        self.game.state.record(f"{card.code} is removed from the game")
                        return
        raise ValueError(f"{card.code} is not in a zone it can be removed from")

    def select_cards(self, spec: Any = None) -> list:
        """Choose cards in a zone matching ``spec``; returns a Lua array.

        ``zone`` is ``"break_zone"`` (default) or ``"hand"``; ``scope``
        (default ``"mine"``; ``"all"`` for "1 card in the Break Zone");
        ``count`` (default 1), ``up_to`` (fewer, including none, allowed).
        Without ``up_to`` the controller picks ``min(count, matching)``
        cards. The controller picks one card at a time through
        ``search_choice_selector`` (default: first matching). Cards stay
        where they are; move them with ``add_to_hand`` and friends.
        """
        zone = str(_spec_get(spec, "zone") or "break_zone")
        if zone not in ("break_zone", "hand"):
            raise ValueError(f"Unknown card zone: {zone!r}")
        scope = str(_spec_get(spec, "scope") or "mine")
        candidates = [
            card
            for index in self._scope_players(scope)
            for card in getattr(self.game.state.players[index], zone)
            if card_matches(card, spec)
        ]
        count = _spec_get(spec, "count")
        max_count = min(max(0, int(count if count is not None else 1)), len(candidates))
        min_count = 0 if _spec_get(spec, "up_to") else max_count
        requirement = self._card_requirement(spec, f"from the {zone.replace('_', ' ')}")
        chosen: list[Card] = []
        remaining = list(candidates)
        while remaining and len(chosen) < max_count:
            required = len(chosen) < min_count
            selector = self.game.search_choice_selector
            if self._recording or selector is None:
                picked = remaining[0] if required else None
                if picked is None and not self._recording and selector is None:
                    picked = remaining[0]
            else:
                picked = selector(
                    self.game,
                    self.controller,
                    self.source_card,
                    tuple(remaining),
                    requirement,
                    required,
                )
            if picked is None:
                if required:
                    raise ValueError(f"Required choice must choose: {requirement}")
                break
            offered = next((c for c in remaining if c is picked), None)
            if offered is None:
                offered = next((c for c in remaining if c == picked), None)
            if offered is None:
                raise ValueError(f"Selection must choose an offered card: {picked!r}")
            chosen.append(offered)
            remaining = [card for card in remaining if card is not offered]
        if chosen and not self._recording:
            self.game.state.record(
                f"{_source_label(self.source_card)} - "
                f"{_ability_name(self.source_card)}: chooses "
                + ", ".join(f"{card.code} {card.name}" for card in chosen)
                + f" in the {zone.replace('_', ' ')}"
            )
        return self._lua_array(chosen)

    def cards(self, spec: Any = None) -> list:
        """Every card matching ``spec`` in a zone, without a choice.

        ``zone`` (``"break_zone"`` default, ``"hand"``, ``"removed_from_game"``)
        and ``scope`` as for ``select_cards`` ("all the cards in the Break
        Zone", 3-100L). Returns a Lua array; the cards stay where they are.
        """
        zone = str(_spec_get(spec, "zone") or "break_zone")
        if zone not in ("break_zone", "hand", "removed_from_game"):
            raise ValueError(f"Unknown card zone: {zone!r}")
        scope = str(_spec_get(spec, "scope") or "mine")
        return self._lua_array(
            [
                card
                for index in self._scope_players(scope)
                for card in getattr(self.game.state.players[index], zone)
                if card_matches(card, spec)
            ]
        )

    def reveal_hand_select_discard(self, scope: str = "opponent") -> Card | None:
        """ "Your opponent reveals his/her hand. Select 1 card from their hand.
        Your opponent discards this card." (3-056H).

        The whole hand is revealed to both players; the controller selects
        the card through ``search_choice_selector`` (default: the first
        card) and its owner discards it. Returns the discarded card, or nil
        for an empty hand.
        """
        owner = self._scope_players(scope)[0]
        player = self.game.state.players[owner]
        if not player.hand:
            self.game.state.record(f"{player.name} reveals an empty hand")
            return None
        if self._recording:
            return None
        self.game.reveal_cards(owner, "hand", (0, 1))
        self.game.state.record(
            f"{player.name} reveals their hand: "
            + ", ".join(f"{card.code} {card.name}" for card in player.hand)
        )
        hand = tuple(player.hand)
        selector = self.game.search_choice_selector
        picked = (
            selector(
                self.game,
                self.controller,
                self.source_card,
                hand,
                f"card in {player.name}'s hand to discard",
                True,
            )
            if selector is not None
            else None
        )
        if picked is None:
            picked = hand[0]
        index = next((i for i, card in enumerate(player.hand) if card is picked), None)
        if index is None:
            index = next(
                (i for i, card in enumerate(player.hand) if card == picked), None
            )
        if index is None:
            raise ValueError(f"Selection must choose a card in hand: {picked!r}")
        card = player.hand.pop(index)
        player.break_zone.append(card)
        self.game.state.record(f"{player.name} discards {card.code} {card.name}")
        return card

    def has_card(self, spec: Any = None) -> bool:
        """Whether ``select_cards(spec)`` has any matching card."""
        zone = str(_spec_get(spec, "zone") or "break_zone")
        scope = str(_spec_get(spec, "scope") or "mine")
        return any(
            card_matches(card, spec)
            for index in self._scope_players(scope)
            for card in getattr(self.game.state.players[index], zone)
        )

    def play_from_hand_spec(self, spec: Any = None) -> LuaTarget | None:
        """ "Play 1 <spec> from your hand onto the field" (free).

        Card spec (``card_matches``; default kind Character) plus ``dull``,
        ``optional`` ("you may") and ``scope`` (``"opponent"``: "your
        opponent may play ..."). Cards that could not be on the field (same
        Card Name, second Light/Dark) or that cannot be played from the hand
        by effects (``no_effect_play_from_hand``, 3-046H) are not offered.
        The playing player picks through ``search_choice_selector``.
        """
        scope = str(_spec_get(spec, "scope") or "mine")
        chooser = self._scope_players(scope)[0]
        player = self.game.state.players[chooser]
        kind = _spec_get(spec, "kind") or "Character"
        match_spec = dict(_spec_to_dict(spec), kind=kind)
        candidates = [
            card
            for card in player.hand
            if card.card_type != "Summon"
            and card_matches(card, match_spec)
            and not self.game._script_flag(card, "no_effect_play_from_hand")
            and not self.game._duplicate_name_blocked(player, card)
            and self.game._light_dark_play_allowed(player, card)
        ]
        label = f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}"
        if not candidates:
            self.game.state.record(f"{label}: no legal card to play from hand")
            return None
        optional = bool(_spec_get(spec, "optional"))
        if self._recording:
            return None
        selector = self.game.search_choice_selector
        if selector is None or (len(candidates) == 1 and not optional):
            chosen = candidates[0]
        else:
            chosen = selector(
                self.game,
                chooser,
                self.source_card,
                tuple(candidates),
                self._card_requirement(match_spec, "play from hand"),
                not optional,
            )
            if chosen is None and not optional:
                chosen = candidates[0]
        if chosen is None:
            self.game.state.record(f"{label}: {player.name} chooses not to play")
            return None
        offered = next((card for card in candidates if card is chosen), None)
        if offered is None:
            raise ValueError("Play selection must choose an offered legal hand card")
        for index, card in enumerate(player.hand):
            if card is offered:
                player.hand.pop(index)
                break
        self.game.state.record(
            f"{label}: {player.name} plays {offered.code} {offered.name} from hand"
        )
        permanent = self.game.deploy_card(
            player, offered, dull=bool(_spec_get(spec, "dull")), from_zone="hand"
        )
        if not any(p is permanent for p in self.game._all_permanents(player)):
            return None
        return self._wrap_target(permanent)

    def cast_summon_from_hand(self, spec: Any = None) -> bool:
        """ "Cast 1 Summon <spec> from your hand without paying its cost".

        ``optional`` lets the controller decline. Returns True when cast.
        """
        player = self.game.state.players[self.controller]
        match_spec = dict(_spec_to_dict(spec), kind="Summon")
        candidates = [card for card in player.hand if card_matches(card, match_spec)]
        label = f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}"
        if not candidates:
            self.game.state.record(f"{label}: no Summon to cast from hand")
            return False
        if self._recording:
            return False
        optional = bool(_spec_get(spec, "optional"))
        selector = self.game.search_choice_selector
        if selector is None:
            chosen = candidates[0]
        else:
            chosen = selector(
                self.game,
                self.controller,
                self.source_card,
                tuple(candidates),
                self._card_requirement(match_spec, "cast without paying the cost"),
                not optional,
            )
            if chosen is None and not optional:
                chosen = candidates[0]
        if chosen is None:
            self.game.state.record(f"{label}: chooses not to cast")
            return False
        offered = next((card for card in candidates if card is chosen), None)
        if offered is None:
            raise ValueError("Cast selection must choose an offered Summon")
        self.cast_free(offered)
        return True

    def reveal_top(self, count: int) -> list:
        """Reveal the top ``count`` cards of the controller's deck (to all).

        Returns them (top first) as a Lua array; they stay on the deck.
        """
        player = self.game.state.players[self.controller]
        cards = list(player.deck[: max(0, int(count))])
        self.game.reveal_cards(
            self.controller, "deck", range(len(self.game.state.players)), cards
        )
        self.game.state.record(
            f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}: "
            "reveals "
            + (", ".join(f"{card.code} {card.name}" for card in cards) or "nothing")
        )
        return self._lua_array(cards)

    def count_cards(self, cards: Any, spec: Any = None) -> int:
        """How many of ``cards`` (a Lua array of cards) match ``spec``."""
        return sum(card_matches(card, spec) for card in _spec_list({"c": cards}, "c"))

    def put_cards_on_bottom(self, cards: Any) -> int:
        """Put ``cards`` at the bottom of their owner's deck in any order.

        The controller orders them: each ``search_choice_selector`` pick
        (required) goes to the bottom next; the default keeps their order.
        Returns how many were moved.
        """
        remaining = [card for card in _spec_list({"c": cards}, "c")]
        player = self.game.state.players[self.controller]
        order: list[Card] = []
        selector = self.game.search_choice_selector
        while remaining:
            if len(remaining) == 1 or selector is None or self._recording:
                picked = remaining[0]
            else:
                picked = selector(
                    self.game,
                    self.controller,
                    self.source_card,
                    tuple(remaining),
                    "next card to put at the bottom of your deck",
                    True,
                )
            offered = next((card for card in remaining if card is picked), None)
            if offered is None:
                raise ValueError(
                    f"Order selection must pick an offered card: {picked!r}"
                )
            order.append(offered)
            remaining = [card for card in remaining if card is not offered]
        for card in order:
            self._detach_card(card)
            player.deck.append(card)
        if order:
            self.game.state.record(
                f"{_source_label(self.source_card)} - "
                f"{_ability_name(self.source_card)}: puts {len(order)} card(s) "
                "at the bottom of the deck"
            )
        return len(order)

    def hand_to_bottom_any(self) -> int:
        """ "Place any number of cards from your hand at the bottom of your
        deck in any order" (3-122C): the controller picks cards one at a time
        (``search_choice_selector``, may stop at any point; the pick order is
        the bottom order). Returns how many were placed."""
        player = self.game.state.players[self.controller]
        selector = self.game.search_choice_selector
        if self._recording or selector is None:
            return 0
        picked_cards: list[Card] = []
        while True:
            remaining = [
                card
                for card in player.hand
                if not any(card is chosen for chosen in picked_cards)
            ]
            if not remaining:
                break
            picked = selector(
                self.game,
                self.controller,
                self.source_card,
                tuple(remaining),
                "card from your hand to put at the bottom of your deck",
                False,
            )
            if picked is None:
                break
            offered = next((card for card in remaining if card is picked), None)
            if offered is None:
                raise ValueError(f"Selection must pick an offered card: {picked!r}")
            picked_cards.append(offered)
        for card in picked_cards:
            self._detach_card(card)
            player.deck.append(card)
        self.game.state.record(
            f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}: "
            f"puts {len(picked_cards)} card(s) from hand at the bottom of the deck"
        )
        return len(picked_cards)

    # -- the stack ----------------------------------------------------------------
    def _stack_abilities(self, spec: Any = None) -> list:
        """Stack objects matching ``{ special = bool, auto = bool }`` kinds."""
        want_special = bool(_spec_get(spec, "special"))
        want_auto = bool(_spec_get(spec, "auto"))
        items = []
        for item in reversed(self.game.state.stack):
            if item.kind == "trigger" and want_auto:
                items.append(item)
            elif item.kind == "ability" and want_special and item.special:
                items.append(item)
        return items

    def has_stack_ability(self, spec: Any = None) -> bool:
        """Whether ``cancel_stack_ability(spec)`` has anything to cancel."""
        return bool(self._stack_abilities(spec))

    def cancel_stack_ability(self, spec: Any = None) -> bool:
        """ "Choose 1 special ability or auto ability. Cancel its effect."

        ``spec`` keys ``special`` / ``auto`` pick which kinds qualify (3-057R
        Seven). The controller picks among their source cards (topmost by
        default); the chosen ability leaves the stack without resolving.
        """
        items = self._stack_abilities(spec)
        label = f"{_source_label(self.source_card)} - {_ability_name(self.source_card)}"
        if not items:
            self.game.state.record(f"{label}: no ability to cancel")
            return False
        chosen = items[0]
        selector = self.game.search_choice_selector
        if selector is not None and len(items) > 1 and not self._recording:
            cards = tuple(item.source.card for item in items)
            picked = selector(
                self.game, self.controller, self.source_card, cards, "ability", True
            )
            chosen = next((item for item in items if item.source.card is picked), None)
            if chosen is None:
                raise ValueError(f"Ability selection must choose one: {picked!r}")
        if self._recording:
            return True
        self.game.state.stack.remove(chosen)
        self.game.state.record(f"{label}: cancels {chosen.label}")
        return True


def _character_enter_matches(
    game: Game, permanent: Permanent, controller: int, event: GameEvent
) -> bool:
    """The ``character_enter_filter`` of ``permanent``'s script, if any.

    A :func:`permanent_matches` spec for the entering Character, plus
    ``scope`` (``"mine"`` / ``"opponent"``: who controls it, relative to the
    trigger's controller) and ``exclude_self`` ("other than <this>"),
    checked when the trigger would trigger ("When one of your Water
    Characters other than Ceodore enters the field", 3-138H).
    """
    if _get_registry is None:
        return True
    script = _get_registry().get(permanent.card.code)
    spec = script.spec("character_enter_filter") if script is not None else None
    if not spec:
        return True
    entered = getattr(event, "source", None)
    if not isinstance(entered, Permanent):
        return False
    owner = game._owner_index(entered)
    if owner is None:
        return False
    scope = spec.get("scope")
    if scope in ("mine", "self") and owner != controller:
        return False
    if scope in ("opponent", "opponents") and owner == controller:
        return False
    return permanent_matches(game, controller, permanent, entered, spec)


def _is_self_scoped_leave(permanent: Permanent) -> bool:
    """True for cards whose leave-field trigger is self-only."""
    if _get_registry is None:
        return True
    script = _get_registry().get(permanent.card.code)
    if script is None:
        return True
    # default self-scoped unless the script opts into global observation
    if script.value("global_leave"):
        return False
    return True


def _own_backup_leave_applies(controller: int, event: CardLeftField) -> bool:
    """Any Backup controlled by this ability's controller left the field."""
    return event.was_backup and event.player == controller


SECOND_TRIGGER_KEYS = frozenset({"attack", "block"})
"""Trigger keys that may carry a second handler (``on_attack_2``...)."""


def _lua_key(event_name: str) -> str:
    return {
        "enter_field": "on_enter",
        "attack": "on_attack",
        "play": "on_play",
        "leave_field": "on_leave_field",
    }.get(event_name, event_name)


def notify_chosen(
    game: Game,
    permanent: Permanent,
    chooser: int,
    by: Permanent | Card | None = None,
) -> None:
    """Fire "when chosen by your opponent's Summon or ability" auto-abilities.

    Targets are declared as the choosing Summon/ability goes on the stack
    (:class:`TargetDeclaration`), but this "when chosen" trigger still
    resolves immediately at that moment, which keeps the printed order (it
    resolves before the choosing Summon/ability's effect) without resolving
    unrelated pending triggers.
    """
    owner = game._owner_index(permanent)
    if owner is None or _get_registry is None:
        return
    registry = _get_registry()
    event = CardChosen(owner, permanent, chooser, by)

    def live(candidate: Permanent) -> bool:
        return not (
            candidate.abilities_suppressed_turn == game.state.turn
            or candidate.auto_abilities_suppressed
        )

    if live(permanent):
        # "When <this> is chosen by a Summon or ability" (any player's).
        handler = registry.handler(permanent.card.code, "chosen")
        if handler is not None:
            run_lua_effect(game, handler, owner, permanent, event)
    if owner == chooser:
        return
    if live(permanent) and game._owner_index(permanent) is not None:
        handler = registry.handler(permanent.card.code, "chosen_by_opponent")
        if handler is not None:
            run_lua_effect(game, handler, owner, permanent, event)
    # "When a Forward you control is chosen by your opponent's Summon or
    # ability" (2-086C Lulu's observer form): the chosen card's controller's
    # other permanents see it.
    player = game.state.players[owner]
    for observer in tuple(game._all_permanents(player)):
        if not live(observer):
            continue
        handler = registry.handler(observer.card.code, "ally_chosen_by_opponent")
        if handler is not None:
            run_lua_effect(game, handler, owner, observer, event)


def run_lua_effect(
    game: Game,
    handler: Any,
    controller: int,
    source: Permanent | Card,
    event: GameEvent | None = None,
    x_value: int = 0,
    declaration: TargetDeclaration | None = None,
    paid_power: int | None = None,
    effect_kind: str | None = None,
) -> None:
    """Run a Lua effect handler.

    ``declaration`` holds the targets chosen when the Summon/ability went on
    the stack: the effect replays them instead of choosing again, and is
    cancelled when every declared target is gone (CR 11.11.2).
    """
    if declaration is not None and not declaration.recording:
        declaration.rewind()
        if declaration.cancelled:
            game.state.record(
                f"{_source_label(source)} - {_ability_name(source)}: "
                "its effect is cancelled"
            )
            return
        cancelled = declaration.all_invalid(game)
    else:
        cancelled = False
    if not cancelled:
        try:
            handler(
                LuaEffectContext(
                    game,
                    controller,
                    source,
                    event,
                    x_value,
                    declaration,
                    paid_power=paid_power,
                    effect_kind=effect_kind,
                )
            )
        except EffectCancelled:
            cancelled = True
    if cancelled:
        game.state.record(
            f"{_source_label(source)} - {_ability_name(source)}: "
            "no valid target remains; it is cancelled"
        )


# Cards normally live as Lua scripts in crystalvision/simulation/cards/.
# These registries remain as an extension point for Python-defined abilities
# (and for tests); they are empty by default.
TRIGGERED_ABILITIES: dict[str, AbilityDefinition] = {}
ACTIVATED_ABILITIES: dict[str, AbilityDefinition] = {}


def _script_entries(script, key: str) -> list:
    """Materialize a Lua table of records (missing key -> empty list)."""
    data = getattr(script, "data", None)
    if data is None:
        return []
    table = script.value(key) if hasattr(script, "value") else data[key]
    if table is None:
        return []
    return [entry for _, entry in table.items()]


def temporary_keyword_active(permanent: Permanent, keyword: str, turn: int) -> bool:
    """Whether a granted (``temporary_keywords``) keyword applies on ``turn``."""
    expires = permanent.temporary_keywords.get(keyword, -1)
    return expires == NO_EXPIRY or expires >= turn


def static_keyword_grants(
    game: Game, permanent: Permanent, turn: int, owner: int | None
):
    """Yield ``(keyword, source, controller)`` for continuous Lua grants.

    One entry per ``static_grants`` row of each unsuppressed permanent its
    controller (``owner``) controls that matches ``permanent``. Shared by
    :func:`has_keyword` and ``Game.applied_effects`` (issue #69).
    """
    if owner is None:
        return
    if _get_registry is None:
        return
    registry = _get_registry()
    player = game.state.players[owner]
    for source in field_index(player, registry).rows.get("static_grants", ()):
        if source.abilities_suppressed_turn == turn:
            continue
        for grant in registry.get(source.card.code).static_grants:
            if grant.kind == "Forward" and not permanent.is_forward:
                continue
            if grant.exclude_self and permanent is source:
                continue
            # ``|`` separates alternative Card Names (3-008C, 3-090R).
            name_match = grant.card_name is not None and any(
                _card_name_matches(permanent.card, name)
                for name in grant.card_name.split("|")
            )
            if grant.card_name is not None and grant.job is not None:
                # "[Job (X)] and [Card Name (X)] Forwards": either matches.
                if not (name_match or game.has_job(permanent, grant.job)):
                    continue
            elif grant.card_name is not None and not name_match:
                continue
            elif grant.job is not None and not game.has_job(permanent, grant.job):
                continue
            if grant.max_cost is not None and permanent.card.cost > grant.max_cost:
                continue
            if (
                grant.category is not None
                and grant.category not in permanent.card.categories
            ):
                continue
            if grant.element is not None and grant.element not in game.elements_of(
                permanent
            ):
                continue
            if grant.min_damage is not None and player.damage < grant.min_damage:
                continue
            if grant.condition is not None and not condition_met(
                game, owner, source, grant.condition
            ):
                continue
            yield grant.keyword, source, owner


def _conditional_keyword_met(
    game: Game, player, entry, permanent: Permanent | None = None
) -> bool:
    """Check a ``conditional_keywords`` row; every listed condition must hold.

    ``control_name``: "if you control [Card Name (X)]" (``|`` separates
    alternatives); ``min_damage``: "if you have received N points of damage
    or more" (1-098R Gabranth); ``require``: an "if you control ..."
    ``CountSpec`` table relative to ``permanent`` (2-091C Yang);
    ``min_power``: "if the power of X is N or more" (2-090R Yang);
    ``condition``: a declarative condition (:func:`condition_met`, e.g. "if
    you control a [Category (VII)] Forward other than Cloud", 3-008C). A row
    with no condition never applies.
    """
    required = entry["control_name"]
    min_damage = entry["min_damage"]
    min_power = entry["min_power"]
    require = entry["require"]
    condition = entry["condition"]
    if (
        not required
        and min_damage is None
        and min_power is None
        and require is None
        and condition is None
    ):
        return False
    if required and not game._controls_name(player, str(required)):
        return False
    if min_damage is not None and player.damage < int(min_damage):
        return False
    if require is not None and permanent is not None:
        from .scripting import count_spec

        spec = count_spec(require)
        if game.count_spec_matches(spec, permanent, player) < spec.min_count:
            return False
    if min_power is not None and (
        permanent is None or game.power_of(permanent) < int(min_power)
    ):
        return False
    if condition is not None:
        controller = game.state.players.index(player)
        if not condition_met(game, controller, permanent, condition):
            return False
    return True


def has_keyword(
    permanent: Permanent, keyword: str, turn: int, game: Game | None = None
) -> bool:
    """Check temporary, Lua-scripted and printed keywords."""
    if permanent.abilities_suppressed_turn == turn:
        return False
    # "It loses Haste and First Strike until the end of the turn" (2-040C):
    # every earlier grant and the printed keyword are lost; a later grant
    # of the same keyword clears the mark (LuaTarget.grant_keyword).
    if permanent.lost_keywords and permanent.lost_keywords.get(keyword) == turn:
        return False
    if (
        game is not None
        and permanent.is_forward
        and keyword in _forward_keyword_losses(game, turn)
    ):
        return False
    if permanent.temporary_keywords and temporary_keyword_active(
        permanent, keyword, turn
    ):
        return True

    # Without lupa (simulation group) there are no scripts: card text only.
    if _get_registry is not None:
        registry = _get_registry()
        if registry.has_keyword(permanent.card.code, keyword):
            return True
        if game is not None:
            info = card_info(permanent.card, registry)
            conditional = "conditional_keywords" in info.keys
            if conditional or any(
                "static_grants" in field_index(player, registry).rows
                for player in game.state.players
            ):
                owner = game._owner_index(permanent)
                if owner is not None and conditional:
                    player = game.state.players[owner]
                    for entry in _script_entries(info.script, "conditional_keywords"):
                        if str(entry["keyword"]) != keyword:
                            continue
                        if _conditional_keyword_met(game, player, entry, permanent):
                            return True
                for granted, _source, _controller in static_keyword_grants(
                    game, permanent, turn, owner
                ):
                    if granted == keyword:
                        return True
            if registry.party_keyword_grants and _party_grants_keyword(
                game, registry, permanent, keyword, turn
            ):
                return True

    # Printed keywords: ``Card.has_keyword`` reads only printed keyword
    # paragraphs, so a keyword that the text merely grants ("gains First
    # Strike until the end of the turn", a Special, a damage threshold) is
    # never treated as permanent. The grant paths above decide those.
    return permanent.card.has_keyword(keyword)


def _forward_keyword_losses(game: Game, turn: int) -> frozenset[str]:
    """Keywords every Forward loses (and cannot gain) right now (2-031C)."""
    registry = _lua_registry()
    if registry is None:
        return frozenset()
    lost: set[str] = set()
    for player in game.state.players:
        rows = field_index(player, registry).rows
        for source in rows.get("forwards_lose_keywords", ()):
            keywords = registry.forward_keyword_losses.get(source.card.code)
            if keywords and source.abilities_suppressed_turn != turn:
                lost |= keywords
    return frozenset(lost)


def _party_grants_keyword(
    game: Game, registry: Any, permanent: Permanent, keyword: str, turn: int
) -> bool:
    """ "The Forwards forming a party with <member> gain <keyword>" (2-060C)."""
    party = game.state.party
    if not any(member is permanent for member in party):
        return False
    for member in party:
        if member is permanent or member.abilities_suppressed_turn == turn:
            continue
        granted = registry.party_keyword_grants.get(member.card.code)
        if granted and keyword in granted and game._is_on_field(member):
            return True
    return False


def legal_targets(game: Game, controller: int) -> tuple[PermanentRef, ...]:
    """Return current Forward targets, controller's field first."""
    refs = []
    for player_index in (controller, 1 - controller):
        refs.extend(
            PermanentRef(player_index, "forwards", index)
            for index, _ in enumerate(game.state.players[player_index].forwards)
        )
    return game.filter_target_refs(controller, tuple(refs), None)


@lru_cache(maxsize=None)
def _event_handlers(event_type: type) -> frozenset[str]:
    """Field index keys of every handler ``event_type`` can trigger."""
    names = {EVENT_NAMES.get(event_type, "")}
    if event_type is CardLeftField:
        names |= {"broken", "backup_broken", "damaged_forward_break_zone"}
    elif event_type is CardBlocked:
        names.add("blocked")
    elif event_type is CardEnteredField:
        names.add("character_enter")
    elif event_type is PlayerReceivedDamage:
        names.add("opponent_receive_damage")
    names |= {f"{name}_2" for name in names & SECOND_TRIGGER_KEYS}
    return frozenset(f"@{name}" for name in names)


def _any_granted_trigger(player: PlayerState) -> bool:
    """Whether another card gave one of ``player``'s cards an auto-ability."""
    for zone in (player.forwards, player.backups, player.monsters):
        for permanent in zone:
            if permanent.granted_triggers:
                return True
    return False


class AbilityResolver:
    """Collect triggers APNAP, push them, and resolve the stack LIFO.

    The target selector is a seam for interactive choice. Its default picks the
    first legal target so simulations can run headlessly; a UI can provide a
    selector that suspends for player input. Pending triggers are stacked
    turn player's first, then non-turn player's, whatever event each came
    from (CR 11.8.7). Within a controlling player they are collected in
    stable field order; inside :meth:`Game.apply` the game's priority loop
    asks ``Game.trigger_order_selector`` for that player's order and applies
    it with :meth:`order_own_triggers` before placing them. Because the stack
    resolves LIFO, the order a player places their triggers reverses for
    resolution.
    """

    def __init__(self, target_selector: TargetSelector | None = None):
        # Triggered auto-abilities not yet placed on the game stack.
        self.stack: list[PendingAbility] = []
        self.target_selector = target_selector or self._first_target
        # Optional (game, controller, source, refs, min, max) -> refs chooser
        # for multi/optional selections; None uses sequential_target_selection.
        self.multi_target_selector: MultiTargetSelector | None = None
        # True while an "up to N" choice may be ended early by the chooser.
        self.target_declinable = False

    @staticmethod
    def _first_target(
        _game: Game,
        _controller: int,
        _source: Permanent | Card,
        targets: tuple[PermanentRef, ...],
    ) -> PermanentRef | None:
        return targets[0] if targets else None

    @staticmethod
    def _lua_handler(permanent: Permanent, event: GameEvent):
        event_name = EVENT_NAMES.get(type(event))
        if event_name is None:
            return None
        if _get_registry is None:
            return None
        registry = _get_registry()
        if isinstance(event, CardLeftField):
            handler = registry.handler(permanent.card.code, "leave_field")
            if handler is not None:
                return handler
            if event.broken:
                handler = registry.handler(permanent.card.code, "broken")
                if handler is not None:
                    return handler
            if event.was_backup and event.broken:
                return registry.handler(permanent.card.code, "backup_broken")
            return None
        if isinstance(event, CardBlocked) and event.blocked(permanent):
            return registry.handler(permanent.card.code, "blocked")
        return registry.handler(permanent.card.code, event_name)

    @staticmethod
    def _lua_key_for(permanent: Permanent, event: GameEvent) -> str:
        # engine event names match the scripting layer's handler keys;
        # scoped variants report themselves when they are the handler in play
        if isinstance(event, CardLeftField):
            if _get_registry is None:
                return "leave_field"
            registry = _get_registry()
            if registry.handler(permanent.card.code, "leave_field"):
                return "leave_field"
            if event.broken and registry.handler(permanent.card.code, "broken"):
                return "broken"
            if (
                event.was_backup
                and event.broken
                and registry.handler(permanent.card.code, "backup_broken")
            ):
                return "backup_broken"
            return "leave_field"
        if isinstance(event, CardBlocked) and event.blocked(permanent):
            return "blocked"
        return EVENT_NAMES.get(type(event), "")

    @staticmethod
    def _trigger_applies(
        permanent: Permanent, controller: int, event: GameEvent, lua_key: str
    ) -> bool:
        """Source scoping for Lua triggers."""
        source = getattr(event, "source", None)
        self_scoped = {"enter_field", "attack", "block", "damage_opponent", "broken"}
        if (
            lua_key == "attack"
            and source is not permanent
            and _get_registry is not None
        ):
            script = _get_registry().get(permanent.card.code)
            if script is not None and script.value("global_attack"):
                return getattr(event, "player", None) == controller
        if (
            lua_key == "enter_field"
            and isinstance(event, CardEnteredField)
            and _get_registry is not None
        ):
            # "Whenever one of your Backups enters the field" (2-065L).
            script = _get_registry().get(permanent.card.code)
            watch = script.value("global_enter") if script is not None else None
            if watch:
                kind = _spec_get(watch, "kind")
                entered_under = (
                    event.controller if event.controller is not None else event.player
                )
                return entered_under == controller and (
                    kind is None or event.source.card.card_type == str(kind)
                )
        if lua_key in self_scoped and source is not permanent:
            return False
        if lua_key == "summon_cast" and _get_registry is not None:
            # ``summon_cast_scope = "mine"``: "When you cast a Summon" (3-129L).
            script = _get_registry().get(permanent.card.code)
            if (
                script is not None
                and script.value("summon_cast_scope") == "mine"
                and getattr(event, "player", None) != controller
            ):
                return False
        if lua_key == "blocked":
            return isinstance(event, CardBlocked) and event.blocked(permanent)
        if lua_key == "leave_field" and isinstance(event, CardLeftField):
            if permanent is source:
                return True
            if _is_self_scoped_leave(permanent):
                return False
            return event.player == controller
        if lua_key == "backup_broken":
            if not isinstance(event, CardLeftField) or not (
                event.was_backup and event.broken
            ):
                return False
        if lua_key == "opponent_receive_damage":
            return isinstance(event, PlayerReceivedDamage) and (
                event.player != controller
            )
        if isinstance(event, PlayerReceivedDamage):
            return event.player == controller
        if lua_key in ("attack_phase_start", "main_phase_1_start"):
            return getattr(event, "player", None) == controller
        if lua_key == "broken":
            if not isinstance(event, CardLeftField) or not event.broken:
                return False
        return True

    def collect(self, game: Game, event: GameEvent) -> None:
        """Queue matching triggers in turn-player-first (APNAP) order."""
        active = game.state.turn_player
        registry = _lua_registry()
        handlers = _event_handlers(type(event))
        left_field = isinstance(event, CardLeftField)
        for player_index in (active, 1 - active):
            player = game.state.players[player_index]
            if (
                not left_field
                and not TRIGGERED_ABILITIES
                and field_index(player, registry).rows.keys().isdisjoint(handlers)
                and not _any_granted_trigger(player)
            ):
                continue  # no card of this player reacts to such an event
            permanents: list[Permanent] = [
                *player.forwards,
                *player.backups,
                *player.monsters,
            ]
            # a permanent that just left the field can still trigger its own
            # zone-move ability (CR 11.5.4, 11.8.16); it is in the break
            # zone when its trigger is collected
            if (
                left_field
                and event.source is not None
                and player_index == event.player
                and not any(candidate is event.source for candidate in permanents)
            ):
                permanents = permanents + [event.source]
            if left_field:
                # A damage watcher broken in the same rule-process pass still
                # sees this simultaneous zone move (CR 11.1.3 / 11.11.4).
                for index, leaver in getattr(game, "rule_process_leavers", ()):
                    if (
                        index == player_index
                        and leaver.abilities_suppressed_turn != game.state.turn
                        and not leaver.auto_abilities_suppressed
                        and not any(leaver is candidate for candidate in permanents)
                    ):
                        self._collect_damaged_forward_trigger(
                            game, player_index, leaver, event
                        )
            if not TRIGGERED_ABILITIES:
                # The rest can have no trigger for this event.
                permanents = [
                    permanent
                    for permanent in permanents
                    if permanent.granted_triggers
                    or not handlers.isdisjoint(card_info(permanent.card, registry).keys)
                ]
            for permanent in permanents:
                if (
                    permanent.abilities_suppressed_turn == game.state.turn
                    or permanent.auto_abilities_suppressed
                ):
                    continue
                for definition in TRIGGERED_ABILITIES.values():
                    if (
                        definition.card_code
                        in (permanent.card.code, permanent.card.rules_code)
                        and definition.trigger is type(event)
                        and (
                            not definition.trigger_source_only
                            or getattr(event, "source", None) is permanent
                        )
                    ):
                        self.stack.append(
                            PendingAbility(definition, player_index, permanent, event)
                        )

                self._collect_damaged_forward_trigger(
                    game, player_index, permanent, event
                )
                lua_key = self._lua_key_for(permanent, event)
                lua_handler = self._lua_handler(permanent, event)
                if isinstance(event, PlayerReceivedDamage) and (
                    event.player != player_index
                ):
                    lua_key = "opponent_receive_damage"
                    lua_handler = self._lua_handler_named(permanent, lua_key)
                # ``(trigger key, handler, ability id key)``. A second printed
                # auto-ability with the same trigger (``on_attack_2``; 2-078R
                # Vincent, 3-030L Kuja) is its own trigger, so its controller
                # orders the two (CR 11.8.7).
                triggers = [(lua_key, lua_handler, lua_key)]
                if lua_key in SECOND_TRIGGER_KEYS:
                    triggers.append(
                        (
                            lua_key,
                            self._lua_handler_named(permanent, f"{lua_key}_2"),
                            f"{lua_key}_2",
                        )
                    )
                if isinstance(event, CardEnteredField):
                    triggers.append(
                        (
                            "character_enter",
                            self._lua_handler_named(permanent, "character_enter"),
                            "character_enter",
                        )
                    )
                for trigger_key, trigger_handler, ability_key in triggers:
                    if trigger_handler is None or not self._trigger_applies(
                        permanent, player_index, event, trigger_key
                    ):
                        continue
                    if (
                        trigger_key == "character_enter"
                        and not _character_enter_matches(
                            game, permanent, player_index, event
                        )
                    ):
                        continue
                    definition = AbilityDefinition(
                        id=f"{permanent.card.code}:{ability_key}",
                        card_code=permanent.card.code,
                        trigger=type(event),
                    )
                    self.stack.append(
                        PendingAbility(
                            definition,
                            player_index,
                            permanent,
                            event,
                            lua_handler=trigger_handler,
                        )
                    )
                for granted_key, handler, expires, _card in list(
                    permanent.granted_triggers
                ):
                    if expires < game.state.turn or granted_key != lua_key:
                        continue
                    if not self._trigger_applies(
                        permanent, player_index, event, lua_key
                    ):
                        continue
                    definition = AbilityDefinition(
                        id=f"{permanent.card.code}:granted-{lua_key}",
                        card_code=permanent.card.code,
                        trigger=type(event),
                    )
                    self.stack.append(
                        PendingAbility(
                            definition,
                            player_index,
                            permanent,
                            event,
                            lua_handler=handler,
                        )
                    )

    def _collect_damaged_forward_trigger(
        self, game: Game, player_index: int, permanent: Permanent, event: GameEvent
    ) -> None:
        """Queue ``on_damaged_forward_break_zone`` for ``permanent``.

        Trigger: "When the Forward that took damage from <this> is put from
        the field into the Break Zone on the same turn". It fires once per
        such Forward when it was damaged by ``permanent`` this turn.
        """
        if not (
            isinstance(event, CardLeftField)
            and event.zone == "break_zone"
            and event.was_forward
            and event.source is not permanent
        ):
            return
        handler = self._lua_handler_named(permanent, "damaged_forward_break_zone")
        if handler is None:
            return
        turn = game.state.turn
        if not any(
            dealt_turn == turn and dealer is permanent
            for dealt_turn, dealer in event.source.damaged_by
        ):
            return
        definition = AbilityDefinition(
            id=f"{permanent.card.code}:damaged_forward_break_zone",
            card_code=permanent.card.code,
            trigger=CardLeftField,
        )
        self.stack.append(
            PendingAbility(
                definition, player_index, permanent, event, lua_handler=handler
            )
        )

    @staticmethod
    def _lua_handler_named(permanent: Permanent, event_name: str):
        if _get_registry is None:
            return None
        return _get_registry().handler(permanent.card.code, event_name)

    def order_own_triggers(self, game: Game, controller: int, order: list[int]) -> None:
        """Reorder a controller's pending triggers (CR 11.8.7 any order).

        `order` lists the controller's own stack indices in desired placement
        order; other controllers' triggers keep their relative order. The
        stack resolves LIFO afterwards.
        """
        own = [
            i
            for i, pending in enumerate(self.stack)
            if pending.controller == controller
        ]
        if sorted(order) != sorted(own):
            raise ValueError("order must be a permutation of your own trigger indices")
        reordered = [self.stack[i] for i in order]
        # reorder only within the controller's own slots; other controllers'
        # triggers keep their positions (turn-player-first placement order)
        slots = sorted(own)
        new_stack = list(self.stack)
        for slot, pending in zip(slots, reordered):
            new_stack[slot] = pending
        self.stack = new_stack

    def resolve_all(self, game: Game) -> None:
        """Resolve pending effects from the top of the LIFO stack.

        Inside :meth:`Game.apply` they are left queued instead, so the game's
        priority loop places them on the stack where players may respond.
        Elsewhere (direct engine calls) they resolve here, without priority:
        stacked turn player's first, then non-turn player's (11.8.7), so the
        non-turn player's resolve first.
        """
        if game._triggers_wait():
            return
        turn = game.state.turn_player
        self.stack = [item for item in self.stack if item.controller == turn] + [
            item for item in self.stack if item.controller != turn
        ]
        while self.stack:
            self.resolve_pending(game, self.stack.pop())

    def resolve_pending(
        self,
        game: Game,
        pending: PendingAbility,
        declaration: TargetDeclaration | None = None,
    ) -> None:
        """Resolve one triggered ability (``declaration``: its declared targets)."""
        definition = pending.definition
        if pending.lua_handler is not None:
            run_lua_effect(
                game,
                pending.lua_handler,
                pending.controller,
                pending.source,
                pending.event,
                declaration=declaration,
            )
            return
        targets = (
            legal_targets(game, pending.controller)
            if definition.target_forwards
            else ()
        )
        if pending.target is None:
            target = self.target_selector(
                game, pending.controller, pending.source, targets
            )
        else:
            target = pending.target
        if target is not None and target not in targets:
            if pending.target is not None:
                # 11.11.2: the locked target became illegal -> cancelled.
                game.state.record(f"{_source_label(pending.source)}: target lost")
                return
            raise ValueError(f"Ability target is no longer legal: {target!r}")
        if definition.effect is not None:
            definition.effect(game, pending.controller, pending.source, target)


def _field_sources(player):
    for zone in ("forwards", "backups", "monsters"):
        for index, permanent in enumerate(getattr(player, zone)):
            yield zone, index, permanent


def _lua_registry() -> LuaCardRegistry | None:
    """Return the Lua card registry, or None when lupa is unavailable."""
    return _get_registry() if _get_registry is not None else None


WINDOW_ABILITY_SCOPES: dict[str | None, tuple[str | None, ...]] = {
    # Main Phase / Attack Phase preparation: ordinary action abilities only.
    None: (None,),
    # Defender before choosing a blocker (no Opus I card uses it today).
    "blocker_declaration": ("blocker_declaration",),
    # After an attack is declared both players receive priority, so ordinary
    # action/Special abilities are usable as well as "while attacking" ones.
    "attack_declaration": (None, "attack_declaration"),
    # After a blocker is declared: ordinary, "while attacking" and "while
    # blocking" abilities. Each script's ``condition`` narrows its source.
    "block_response": (None, "attack_declaration", "block_response"),
    # Damage Resolution Step priority (10.1.4.4): "each player may use a
    # Summon, an action ability or a special ability". Forwards keep their
    # attacking/blocking status through this step (attackers until the party
    # disbands, 10.1.4.5), so "while attacking" and "while blocking"
    # abilities stay available; each script's ``condition`` still requires
    # its source (and any blocker it names) to be on the field.
    "damage_response": (None, "attack_declaration", "block_response"),
}
"""Lua ``window`` values usable in each engine activation window."""


def activated_actions(
    game: Game,
    controller: int | None = None,
    window: str | None = None,
    sources: CpSources | None = None,
) -> list[ActivateAbility]:
    """Build actions for affordable activations and their valid targets.

    ``controller`` defaults to the turn player. ``window`` selects the engine
    activation window: ``None`` is the Main/Attack phase window,
    ``"attack_declaration"`` is the attack response step,
    ``"blocker_declaration"`` the defender's block step and
    ``"block_response"`` the block response step and ``"damage_response"``
    the Damage Resolution Step. ``WINDOW_ABILITY_SCOPES``
    lists which script windows each one exposes. Abilities flagged
    ``turn_only`` ("You can only use this ability during your turn") are
    never offered to the non-turn player. ``sources`` is what the controller
    can pay with, when the caller already worked it out.
    """
    if controller is None:
        controller = game.state.turn_player
    scopes = WINDOW_ABILITY_SCOPES.get(window, (window,))
    player = game.state.players[controller]
    registry = _lua_registry()
    if registry is not None and not ACTIVATED_ABILITIES:
        # Most windows find no field card with an ability and end here.
        activated = field_index(player, registry).activated
        if not _any_granted_ability(player):
            if not activated or abilities_locked(game, controller):
                return []
            return _printed_activations(game, controller, activated, scopes, sources)
    if abilities_locked(game, controller):
        return []
    # Only Python-defined abilities (ACTIVATED_ABILITIES, empty unless a test
    # or extension registers one) use these targets; skip the scan otherwise.
    targets = legal_targets(game, controller) if ACTIVATED_ABILITIES else ()
    actions: list[ActivateAbility] = []
    for zone, source_index, source in _field_sources(player):
        if source.abilities_suppressed_turn == game.state.turn:
            continue
        excluded = source_index if zone == "backups" else None

        def add_activation(ability_id, payment, target):
            actions.append(
                ActivateAbility(
                    ability_id,
                    PermanentRef(controller, zone, source_index),
                    target,
                    payment,
                )
            )

        if None in scopes:
            for definition in ACTIVATED_ABILITIES.values():
                if definition.card_code not in (
                    source.card.code,
                    source.card.rules_code,
                ):
                    continue
                if definition.dull_source and (
                    source.dull or not _may_use_dull_ability(game, source, zone)
                ):
                    continue
                ability_targets = targets if definition.target_forwards else (None,)
                if definition.target_forwards and not targets:
                    continue
                payments = game.ability_payments(
                    definition.cp_cost,
                    excluded_backup=excluded,
                    player_index=controller,
                    limit=1,  # only checking whether any legal payment exists
                )
                if payments:
                    for target in ability_targets:
                        add_activation(definition.id, None, target)

        lua_abilities = registry.activations(source.card.code) if registry else ()
        offered = [
            (lua_ability.id, lua_ability, False) for lua_ability in lua_abilities
        ]
        for granted in active_granted_abilities(game, source):
            lua_ability = (
                registry.activated_by_id(granted.ability_id) if registry else None
            )
            if lua_ability is not None:
                offered.append((granted.action_id, lua_ability, granted.free))
        for action_id, lua_ability, free in offered:
            if lua_ability.handler is not None and _ability_usable(
                game,
                controller,
                (zone, source_index, source),
                lua_ability,
                scopes,
                sources,
                free,
            ):
                add_activation(action_id, None, None)
    return actions


def _any_granted_ability(player: PlayerState) -> bool:
    """Whether another card gave one of ``player``'s cards an ability."""
    for zone in (player.forwards, player.backups, player.monsters):
        for permanent in zone:
            if permanent.granted_abilities:
                return True
    return False


def _printed_activations(
    game: Game,
    controller: int,
    activated: Sequence[tuple[str, int, Permanent, tuple[LuaActivatedAbility, ...]]],
    scopes: tuple[str | None, ...],
    sources: CpSources | None,
) -> list[ActivateAbility]:
    """:func:`activated_actions` for the abilities of the cards' own scripts
    (:attr:`~.state.FieldIndex.activated`), the only ones in nearly every
    game state."""
    turn = game.state.turn
    return [
        ActivateAbility(
            ability.id, PermanentRef(controller, zone, position), None, None
        )
        for zone, position, source, abilities in activated
        if source.abilities_suppressed_turn != turn
        for ability in abilities
        if _ability_usable(
            game, controller, (zone, position, source), ability, scopes, sources
        )
    ]


def _ability_usable(
    game: Game,
    controller: int,
    place: tuple[str, int, Permanent],
    ability: LuaActivatedAbility,
    scopes: tuple[str | None, ...],
    sources: CpSources | None,
    free: bool = False,
) -> bool:
    """Whether the card at ``place`` (zone, position, card) may use
    ``ability`` now: its window, limits, costs (unless ``free``), condition."""
    state = game.state
    zone, position, source = place
    if (ability.window or None) not in scopes:
        return False
    if ability.turn_only and controller != state.turn_player:
        return False
    if (
        ability.min_controller_damage
        and state.players[controller].damage < ability.min_controller_damage
    ):
        return False
    if ability.once_per_turn and source.abilities_used_turn == state.turn:
        return False
    if not free:
        if ability.dull_source and source.dull:
            return False
        if _character_cost_candidates(game, controller, source, ability) == ():
            return False
        if ability.dull_source and not _may_use_dull_ability(game, source, zone):
            return False
        # Paying is checked before the script's condition, which costs a
        # call into Lua; both only read the game.
        if not game.ability_payable(ability, controller, zone, position, sources):
            return False
    if ability.condition is not None:
        return bool(ability.condition(LuaEffectContext(game, controller, source)))
    return True


def extra_cost_spec(
    lua_ability: LuaActivatedAbility | None, source_ref: PermanentRef
) -> dict[str, Any]:
    """:class:`PaymentSpec` fields for a Lua ability's non-CP field costs.

    A Backup source that is itself put into the Break Zone (or removed) as
    part of the cost cannot also be the sacrificed Backup ("put <this> and
    1 Backup other than <this> into the Break Zone").
    """
    if lua_ability is None:
        return {}
    extra: dict[str, Any] = {}
    if lua_ability.discard_cost_name:
        extra["discard_cost_name"] = lua_ability.discard_cost_name
    if (
        lua_ability.sacrifice_backup
        and (lua_ability.discard_source or lua_ability.remove_source)
        and source_ref.zone == "backups"
    ):
        extra["excluded_sacrifice"] = source_ref.index
    if lua_ability.sacrifice_forward:
        extra["sacrifice_forward"] = True
    if lua_ability.dull_character_name:
        extra["dull_character_name"] = lua_ability.dull_character_name
    return extra


def abilities_locked(game: Game, controller: int) -> bool:
    """ "The Characters opponent controls cannot use special or action
    abilities" (2-147L): a field card of the other player with the
    ``opponent_cannot_use_abilities`` flag (and its abilities) is present."""
    return bool(
        game._field_script_values("opponent_cannot_use_abilities", 1 - controller)
    )


def _character_cost_candidates(
    game: Game,
    controller: int,
    source: Permanent,
    lua_ability: LuaActivatedAbility,
    payment: Payment | None = None,
) -> tuple[PermanentRef, ...] | None:
    """Characters that can pay a "Dull 1 active [Card Name (X)]" or "put 1
    [Card Name (X)] into the Break Zone" cost.

    Returns ``None`` when the ability has no such cost, an empty tuple when
    it cannot be paid. The source itself never pays it (it is a different
    Card Name), and a Backup already dulled for CP cannot also be dulled.
    """
    if lua_ability.dull_named:
        names: tuple[str, ...] = (lua_ability.dull_named,)
        need_active = True
    elif lua_ability.sacrifice_named:
        names = lua_ability.sacrifice_named
        need_active = False
    else:
        return None
    player = game.state.players[controller]
    cp_backups = set(payment.backups) if payment is not None else set()
    refs = []
    for zone in ("forwards", "backups", "monsters"):
        for index, permanent in enumerate(getattr(player, zone)):
            if permanent is source:
                continue
            if need_active and (
                permanent.dull or (zone == "backups" and index in cp_backups)
            ):
                continue
            if any(_card_name_matches(permanent.card, name) for name in names):
                refs.append(PermanentRef(controller, zone, index))
    return tuple(refs)


def active_granted_abilities(game: Game, source: Permanent) -> list[GrantedAbility]:
    """Activated abilities ``source`` gained from other cards and can still use."""
    if source.abilities_suppressed_turn == game.state.turn:
        return []
    return [
        granted
        for granted in source.granted_abilities
        if granted.expires_turn >= game.state.turn
        and source.granted_uses_left.get(granted.group, 1) > 0
    ]


def find_granted_ability(
    game: Game, source: Permanent, action_id: str
) -> GrantedAbility | None:
    """The usable granted ability behind a ``granted:`` action id, if any."""
    return next(
        (
            granted
            for granted in active_granted_abilities(game, source)
            if granted.action_id == action_id
        ),
        None,
    )


def lua_ability_for_action(
    game: Game, ability_id: str, source: Permanent | None
) -> tuple[LuaActivatedAbility | None, GrantedAbility | None]:
    """Resolve an action id to its Lua ability (and granted entry, if any)."""
    registry = _lua_registry()
    if registry is None:
        return None, None
    if ability_id.startswith(GRANTED_PREFIX):
        granted = (
            find_granted_ability(game, source, ability_id)
            if source is not None
            else None
        )
        if granted is None:
            return None, None
        return registry.activated_by_id(granted.ability_id), granted
    return registry.activated_by_id(ability_id), None


def _use_granted_ability(source: Permanent, granted: GrantedAbility) -> None:
    """Count one use of a granted ability; drop its group when exhausted."""
    left = source.granted_uses_left.get(granted.group)
    if left is None:
        return
    left -= 1
    source.granted_uses_left[granted.group] = left
    if left <= 0:
        source.granted_abilities[:] = [
            other for other in source.granted_abilities if other.group != granted.group
        ]
        source.granted_uses_left.pop(granted.group, None)


def _may_use_dull_ability(game: Game, source: Permanent, zone: str) -> bool:
    """Characters other than Monsters need start-of-turn control for dull costs."""
    return (
        zone == "monsters"
        or source.entered_turn != game.state.turn
        or has_keyword(source, "Haste", game.state.turn, game)
    )


def resolve_activation(game: Game, action: ActivateAbility) -> None:
    """Pay costs, then place and resolve the activated ability."""
    definition = ACTIVATED_ABILITIES.get(action.ability_id)
    source = game.resolve_permanent(action.source)
    lua_ability, granted = lua_ability_for_action(game, action.ability_id, source)
    if definition is None and lua_ability is None:
        raise ValueError(f"Unknown activated ability: {action.ability_id}")

    if source.abilities_suppressed_turn == game.state.turn:
        raise ValueError("The ability source's abilities are suppressed")
    if abilities_locked(game, action.source.player):
        raise ValueError("Your Characters cannot use special or action abilities")
    free = granted is not None and granted.free
    cp_cost = definition.cp_cost if definition is not None else lua_ability.cp_cost
    special_discard = bool(lua_ability and lua_ability.special_discard)
    special_alt = lua_ability.special_discard_alt if special_discard else None
    if free:
        # "use this ability without paying any cost": no CP, discard,
        # dull or other cost is paid.
        cp_cost = ()
        special_discard = False
    if (
        lua_ability is not None
        and lua_ability.once_per_turn
        and source.abilities_used_turn == game.state.turn
    ):
        raise ValueError("This ability has already been used this turn")
    if (
        lua_ability is not None
        and lua_ability.turn_only
        and action.source.player != game.state.turn_player
    ):
        raise ValueError("This ability can only be used during your turn")
    if (
        lua_ability is not None
        and game.state.players[action.source.player].damage
        < lua_ability.min_controller_damage
    ):
        raise ValueError("The ability's damage condition is not met")
    dull_source = (
        definition.dull_source if definition is not None else lua_ability.dull_source
    ) and not free
    sacrifice_backup = bool(lua_ability and lua_ability.sacrifice_backup) and not free
    discard_source = bool(lua_ability and lua_ability.discard_source) and not free
    remove_source = bool(lua_ability and lua_ability.remove_source) and not free
    target_forwards = definition.target_forwards if definition is not None else False

    if dull_source and source.dull:
        raise ValueError("The ability source cannot pay its dull cost")
    if dull_source and not _may_use_dull_ability(game, source, action.source.zone):
        raise ValueError("The ability source cannot use a dull-cost ability this turn")
    # The id prefix is the script's code: the canonical card's for a reprint
    # (issue #68), or the printing's own for a printing override.
    if granted is None and action.ability_id.split(":")[0] not in (
        source.card.code,
        source.card.rules_code,
    ):
        raise ValueError("The ability source no longer matches")
    if target_forwards:
        if action.target is None or action.target not in legal_targets(
            game, action.source.player
        ):
            raise ValueError("The ability target is no longer legal")
    excluded = action.source.index if action.source.zone == "backups" else None
    payment = action.payment or Payment()
    if not game._trusted and not game.can_pay_ability(
        cp_cost,
        payment,
        excluded_backup=excluded,
        special_discard_name=source.card.name if special_discard else None,
        sacrifice_backup=sacrifice_backup,
        player_index=action.source.player,
        discard_cost=bool(lua_ability and lua_ability.discard_cost) and not free,
        x_cost=bool(lua_ability and lua_ability.x_cost),
        **({} if free else extra_cost_spec(lua_ability, action.source)),
        special_discard_alt=special_alt if special_discard else None,
    ):
        raise ValueError("The ability cost cannot be paid")
    # "Dull 1 active [Card Name (X)]" / "put 1 [Card Name (X)] into the Break
    # Zone": the Character is chosen as the cost is paid (CR 11.6.3).
    cost_character: Permanent | None = None
    character_refs = (
        _character_cost_candidates(
            game, action.source.player, source, lua_ability, payment
        )
        if lua_ability is not None and not free
        else None
    )
    if character_refs is not None:
        if not character_refs:
            raise ValueError("The ability's Character cost cannot be paid")
        picked = character_refs[0]
        if len(character_refs) > 1:
            choice = game.ability_resolver.target_selector(
                game, action.source.player, source, character_refs
            )
            if choice is not None:
                if choice not in character_refs:
                    raise ValueError(
                        f"Not a Character that can pay the cost: {choice!r}"
                    )
                picked = choice
        cost_character = game.resolve_permanent(picked)

    source_label = _source_label(source)
    effect_name = _ability_name(source)
    player = game.state.players[action.source.player]
    paid_details = list(payment.spent_cp)
    if payment.special_discard is not None:
        special_card = player.hand[payment.special_discard]
        paid_details.append(
            f"discard {special_card.code} {special_card.name} for Special"
        )
    if payment.cost_discard is not None:
        discarded = player.hand[payment.cost_discard]
        paid_details.append(f"discard {discarded.code} {discarded.name}")
    if payment.sacrifice_backup is not None:
        sacrificed = player.backups[payment.sacrifice_backup]
        paid_details.append(f"sacrifice {sacrificed.card.code} {sacrificed.card.name}")
    paid_power = None
    if payment.sacrifice_forward is not None:
        sacrificed_forward = player.forwards[payment.sacrifice_forward]
        paid_power = game.power_of(sacrificed_forward)
        paid_details.append(
            f"put {sacrificed_forward.card.code} {sacrificed_forward.card.name} "
            "in Break Zone"
        )
    if payment.dull_character is not None:
        zone, index = payment.dull_character
        dulled = getattr(player, zone)[index]
        paid_details.append(f"dull {dulled.card.code} {dulled.card.name}")
    if dull_source:
        paid_details.append("dull source")
    if cost_character is not None:
        verb = "dull" if lua_ability.dull_named else "put in Break Zone"
        paid_details.append(
            f"{verb} {cost_character.card.code} {cost_character.card.name}"
        )
    if discard_source:
        paid_details.append("put source in Break Zone")
    if remove_source:
        paid_details.append("remove source from the game")
    paid_text = "; paid " + ", ".join(paid_details) if paid_details else ""
    if free:
        paid_text = "; without paying any cost"
    if granted is not None:
        effect_name = f"gained {_ability_name(granted.card)} of {granted.card.code}"
    game.state.record(f"{source_label} - {effect_name}: activates{paid_text}")

    game.pay_ability(payment, player_index=action.source.player)
    if dull_source:
        source.dull = True
    if cost_character is not None:
        if lua_ability.dull_named:
            cost_character.dull = True
        else:
            LuaTarget(game, cost_character, action.source.player).discard_source()

    controller = action.source.player
    info = describe_activation(
        granted.ability_id if granted is not None else action.ability_id,
        granted.card if granted is not None else source.card,
    )
    label = f"{source_label} - " + (
        f"Special {info.name}" if info.special and info.name else effect_name
    )
    if granted is not None:
        _use_granted_ability(source, granted)
    declaration: TargetDeclaration | None = None
    if lua_ability is not None:
        if lua_ability.once_per_turn:
            source.abilities_used_turn = game.state.turn
        if discard_source:
            LuaTarget(game, source, controller).discard_source()
        if remove_source:
            LuaTarget(game, source, controller).remove_from_game()
        handler = lua_ability.handler

        x_value = (
            max(0, len(payment.spent_cp) - len(cp_cost)) if lua_ability.x_cost else 0
        )

        declaration = game.declare_targets(
            handler, controller, source, x_value=x_value, paid_power=paid_power
        )
        # A Special Ability's damage is "damage by a special ability" (2-126R).
        effect_kind = "special" if info.special else None
        resolve = Later(
            run_lua_effect,
            game,
            handler,
            controller,
            source,
            None,
            x_value,
            declaration,
            paid_power,
            effect_kind,
        )
    else:
        pending = PendingAbility(
            definition, controller, source, None, target=action.target
        )
        resolve = Later(_resolve_defined, game, pending)

    # Costs are paid and locked; the ability goes on the stack (11.6, 11.7).
    from .rules import StackObject

    game.push_stack(
        StackObject(
            "ability",
            controller,
            label,
            resolve,
            source=source,
            declaration=declaration,
            special=bool(info.special),
        )
    )


def _resolve_defined(game: Game, pending: PendingAbility) -> None:
    game.ability_resolver.resolve_pending(game, pending)


# ----------------------------------------------------------------------
# Display helpers (interactive UI, logs)
# ----------------------------------------------------------------------
_ICON_WORDS = {
    "火": "Fire",
    "氷": "Ice",
    "風": "Wind",
    "土": "Earth",
    "雷": "Lightning",
    "水": "Water",
    "光": "Light",
    "闇": "Dark",
    "ダル": "Dull",
    "S": "Special",
    "C": "Crystal",
}


def plain_markup(text: str) -> str:
    """Flatten FFTCG printed markup to plain text for one-line labels."""

    def icon(match: re.Match) -> str:
        name = match.group(1).strip()
        return f"[{_ICON_WORDS.get(name, name)}]"

    text = re.sub(r"《(.*?)》", icon, text)
    text = re.sub(r"\[\[br\]\]", " ", text)
    text = re.sub(r"\[\[[a-z/]*\]\]", "", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class ActivationInfo:
    """Printed details of one activated ability, for labels and grouping."""

    ability_id: str
    special: bool
    name: str | None
    cost: str
    effect: str
    turn_only: bool = False
    window: str | None = None


def _activation_index(ability_id: str) -> int:
    suffix = ability_id.split(":", 1)[-1]
    match = re.fullmatch(r"lua-activated(\d*)", suffix)
    if match is None:
        return 0
    return int(match.group(1) or 1) - 1


def _printed_activation_segments(card: Card | None) -> list[str]:
    """Printed ability paragraphs that have a cost before a colon."""
    if card is None or not card.text:
        return []
    segments = []
    for segment in re.split(r"\[\[br\]\]|\n", card.text):
        segment = segment.strip()
        head, sep, _tail = segment.partition(":")
        if sep and "《" in head:
            segments.append(segment)
    return segments


@lru_cache(maxsize=None)  # one entry per printed ability
def _printed_activation(segment: str) -> tuple[str | None, str, str]:
    """The Special name (None if there is none), cost and effect it prints."""
    head, _sep, effect = segment.partition(":")
    name_match = re.search(r"\[\[s\]\](.*?)\[\[/\]\]", head, re.DOTALL)
    name = name_match.group(1).strip() if name_match else None
    cost = head[name_match.end() :] if name_match else head
    return name, plain_markup(cost), plain_markup(effect)


def describe_activation(ability_id: str, card: Card | None) -> ActivationInfo:
    """Return the printed name/cost/effect of ``ability_id`` on ``card``.

    ``activated``/``activated2``/``activated3`` map to the card's first,
    second and third printed cost-colon paragraphs. Specials are identified by
    the engine's same-name discard cost, falling back to printed ``[[s]]``.
    """
    registry = _lua_registry()
    lua_ability = registry.activated_by_id(ability_id) if registry else None
    segments = _printed_activation_segments(card)
    index = _activation_index(ability_id)
    segment = segments[index] if index < len(segments) else ""
    name, cost, effect = _printed_activation(segment)
    special = bool(lua_ability and lua_ability.special_discard) or (
        lua_ability is None and name is not None
    )
    return ActivationInfo(
        ability_id=ability_id,
        special=special,
        name=name or None,
        cost=cost,
        effect=effect,
        turn_only=bool(lua_ability and lua_ability.turn_only),
        window=lua_ability.window if lua_ability else None,
    )
