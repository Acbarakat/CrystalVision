"""Small, typed hooks for FFTCG card abilities.

Card definitions stay in the CSV. This module registers executable Python
handlers by card code; a declarative effect format can be layered on later
without changing the event and stack interface.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, TypeAlias

from .actions import Payment
from .cards import Card
from .state import Permanent

if TYPE_CHECKING:
    from .rules import Game


@dataclass(frozen=True)
class PermanentRef:
    """Stable-enough reference to a field permanent for one action window."""

    player: int
    zone: str
    index: int


@dataclass(frozen=True)
class CardEnteredField:
    player: int
    source: Permanent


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
    player: int
    source: Permanent
    attacker: Permanent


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


GameEvent: TypeAlias = (
    CardEnteredField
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
    CardAttacked: "attack",
    AttackPhaseStart: "attack_phase_start",
    CardBlocked: "block",
    CardDamagedOpponent: "damage_opponent",
    PlayerReceivedDamage: "receive_damage",
    SummonCast: "summon_cast",
    CardLeftField: "leave_field",
}

# Sentinel expiry for keywords that are never removed automatically.
NO_EXPIRY = 10**9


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
    printed = card.text or ""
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


def _card_name_matches(card: Card, wanted: str) -> bool:
    wanted = wanted.strip().lower()
    names = {part.strip().lower() for part in card.name.split("/")}
    return wanted in names or card.name.strip().lower() == wanted


class LuaTarget:
    """Card operations exposed to Lua scripts (one resolution window)."""

    def __init__(
        self, game: Game, permanent: Permanent, controller: int | None = None
    ) -> None:
        self.game = game
        self.permanent = permanent
        self.controller = controller
        self.source = None
        self.effect = None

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

    def power(self) -> int:
        return self.game.power_of(self.permanent)

    def dull(self) -> None:
        self.permanent.dull = True
        self._record_effect("dulls")

    def activate(self) -> None:
        self.permanent.dull = False
        self._record_effect("activates")

    def freeze(self) -> None:
        self.permanent.frozen = True
        self._record_effect("freezes")

    def deal_damage(self, amount: int) -> None:
        requested = int(amount)
        applied = self.game.deal_damage(self.permanent, requested)
        self._record_effect(
            "deals damage to", f"[{requested} requested; {applied} applied]"
        )

    def gain_power(self, amount: int) -> None:
        change = int(amount)
        self.permanent.power_bonus += change
        self._record_effect("gives", f"{change:+d} power")

    def set_power(self, amount: int) -> None:
        self.permanent.power_override = int(amount)
        self.permanent.power_override_until = self.game.state.turn
        self.permanent.power_bonus = 0
        self._record_effect("sets power", f"to {int(amount)}")

    def prevent_break(self) -> None:
        self.permanent.cannot_break_turn = self.game.state.turn

    def prevent_next_damage(self) -> None:
        self.permanent.next_damage_zero_turn = self.game.state.turn

    def allow_attack_twice(self) -> None:
        self.permanent.attack_limit = 2

    def set_attack_limit(self, amount: int) -> None:
        self.permanent.attack_limit = max(0, int(amount))

    def force_block(self, attacker: LuaTarget) -> None:
        self.permanent.must_block_attacker = attacker.permanent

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

    def set_named_element(self, element: str) -> None:
        """Set this permanent's Element until end of turn (CR 11.12)."""
        self.permanent.named_element = str(element)
        self.permanent.named_element_turn = self.game.state.turn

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
        self.game.become_forward(
            self.permanent,
            power,
            expire_end_of_turn=(duration or "permanent") == "end_of_turn",
        )

    def destroy(self) -> None:
        self._record_effect("breaks")
        player = self.game.state.players[self._player_index]
        self.game.break_permanent(player, self.permanent)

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
            try:
                from .scripting import get_registry
            except ImportError:
                script = None
            else:
                script = get_registry().get(self.permanent.card.code)
            if script is not None and script.data["unreturnable_by_opponent"]:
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

    def __init__(
        self,
        game: Game,
        controller: int,
        source: Permanent | Card,
        event: GameEvent | None = None,
    ) -> None:
        self.game = game
        self.controller = controller
        self.source_card = source
        self.event = event

    def source(self) -> LuaTarget | None:
        if not isinstance(self.source_card, Permanent):
            return None
        target = LuaTarget(self.game, self.source_card, self.controller)
        target.source = self.source_card
        target.effect = _ability_name(self.source_card)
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

        self.game.rng.shuffle(player.deck)
        return removed

    def _choose(self, refs: tuple[PermanentRef, ...]) -> LuaTarget | None:
        refs = self.game.filter_target_refs(self.controller, refs, self.source_card)
        if isinstance(self.source_card, Permanent):
            refs = tuple(
                reference
                for reference in refs
                if self.game.resolve_permanent(reference) is not self.source_card
            )
        if not refs:
            return None
        reference = self.game.ability_resolver.target_selector(
            self.game, self.controller, self.source_card, refs
        )
        if reference is None:
            return None
        permanent = self.game.resolve_permanent(reference)
        source_label = _source_label(self.source_card)
        effect = _ability_name(self.source_card)
        target_label = _permanent_label(permanent)
        self.game.state.record(f"{source_label} - {effect}: chooses {target_label}")
        return self._wrap_target(permanent)

    @staticmethod
    def _lua_array(values):
        try:
            from .scripting import get_registry
        except ImportError:
            return values
        return get_registry()._runtime.table_from(values)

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
        return (
            LuaTarget(self.game, source, self.controller)
            if source is not None
            else None
        )

    def controls_card_name(self, name: str) -> bool:
        wanted = str(name).strip().lower()
        player = self.game.state.players[self.controller]
        for permanent in (
            *player.forwards,
            *player.backups,
            *player.monsters,
        ):
            names = {part.strip().lower() for part in permanent.card.name.split("/")}
            if wanted in names or permanent.card.name.strip().lower() == wanted:
                return True
        return False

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
        player.hand.append(removed)
        self.game.state.record(f"{removed.code} is added to {player.name}'s hand")
        return True

    def choose_opponent_forward(self) -> LuaTarget | None:
        return self.choose_forward_filtered("opponent")

    def is_blocking(self, target: LuaTarget) -> bool:
        return self.game.state.blocker is target.permanent

    def source_is_attacker(self) -> bool:
        return self.game.state.attacker is self.source_card

    def source_is_blocker(self) -> bool:
        return self.game.state.blocker is self.source_card

    def has_blocker(self) -> bool:
        return self.game.state.blocker is not None

    def attacking_forward(self) -> LuaTarget | None:
        """The Forward currently attacking, if any (CR 9.4)."""
        attacker = self.game.state.attacker
        return (
            LuaTarget(self.game, attacker, self.controller)
            if attacker is not None
            else None
        )

    def blocking_forward(self) -> LuaTarget | None:
        """The Forward currently blocking, if any (CR 10.1.3)."""
        blocker = self.game.state.blocker
        return (
            LuaTarget(self.game, blocker, self.controller)
            if blocker is not None
            else None
        )

    def has_attacking_element(self, element: str) -> bool:
        attacker = self.game.state.attacker
        return attacker is not None and str(element) in self.game.elements_of(attacker)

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
        player.hand.append(removed)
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
        player.hand.append(removed)
        self.game.state.record(f"{removed.code} is added to {player.name}'s hand")
        return True

    def discard_card(self) -> bool:
        """Pay a scripted optional discard using the game's choice hook."""
        player = self.game.state.players[self.controller]
        if not player.hand:
            return False
        index = self.game.discard_selector(
            self.game, self.controller, tuple(player.hand)
        )
        if index is None or not 0 <= int(index) < len(player.hand):
            return False
        card = player.hand.pop(int(index))
        player.break_zone.append(card)
        self.game.state.record(f"{card.code} is discarded from hand")
        return True

    def draw(self, amount: int = 1) -> None:
        self.game.state.players[self.controller].draw(int(amount))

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

    def return_card_from_break_zone(self, card_type: str) -> bool:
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

    def discard_opponent_card(self) -> bool:
        player = self.game.state.players[1 - self.controller]
        if not player.hand:
            return False
        selector = getattr(self.game, "discard_selector", None)
        index = (
            selector(self.game, 1 - self.controller, tuple(player.hand))
            if selector
            else 0
        )
        if index is None:
            index = 0
        if not 0 <= int(index) < len(player.hand):
            return False
        player.break_zone.append(player.hand.pop(int(index)))
        return True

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

    def own_forward_count(self) -> int:
        return len(self.game.state.players[self.controller].forwards)

    def play_character_from_hand(
        self, name: str | None = None, dull: bool = False
    ) -> bool:
        player = self.game.state.players[self.controller]
        wanted = str(name).strip().lower() if name else None
        for index, card in enumerate(player.hand):
            if card.card_type == "Summon":
                continue
            names = {part.strip().lower() for part in card.name.split("/")}
            if (
                wanted is not None
                and wanted not in names
                and card.name.lower() != wanted
            ):
                continue
            player.hand.pop(index)
            self.game.deploy_card(player, card, dull=dull)
            return True
        return False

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
        self.game.deploy_card(player, removed, dull=dull)
        return True

    def choose_backups(self, count: int, scope: str = "mine") -> list:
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
        self.game.rng.shuffle(player.deck)

        played = []
        for card in chosen:
            permanent = self.game.deploy_card(player, card, suppress_auto=True)
            played.append(LuaTarget(self.game, permanent, self.controller))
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
        player.hand.append(removed)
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
        player = self.game.state.players[self.controller]
        for index, card in enumerate(player.hand):
            if card.card_type == "Summon" and card.cost <= int(max_cost):
                player.hand.pop(index)
                self.game._resolve_summon(player, card)
                return True
        return False

    def highest_power_forward(self) -> int:
        player = self.game.state.players[self.controller]
        return max(
            (self.game.power_of(forward) for forward in player.forwards), default=0
        )


def _is_self_scoped_leave(permanent: Permanent) -> bool:
    """True for cards whose leave-field trigger is self-only."""
    try:
        from .scripting import get_registry
    except ImportError:
        return True
    registry = get_registry()
    script = registry.get(permanent.card.code)
    if script is None:
        return True
    data = script.data
    # default self-scoped unless the script opts into global observation
    if data is not None and data["global_leave"]:
        return False
    return True


def _own_backup_leave_applies(controller: int, event: CardLeftField) -> bool:
    """Any Backup controlled by this ability's controller left the field."""
    return event.was_backup and event.player == controller


def _lua_key(event_name: str) -> str:
    return {
        "enter_field": "on_enter",
        "attack": "on_attack",
        "play": "on_play",
        "leave_field": "on_leave_field",
    }.get(event_name, event_name)


def run_lua_effect(
    game: Game,
    handler: Any,
    controller: int,
    source: Permanent | Card,
    event: GameEvent | None = None,
) -> None:
    handler(LuaEffectContext(game, controller, source, event))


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
    table = data[key]
    if table is None:
        return []
    return [entry for _, entry in table.items()]


def has_keyword(
    permanent: Permanent, keyword: str, turn: int, game: Game | None = None
) -> bool:
    """Check temporary, Lua-scripted and printed keywords."""
    if permanent.abilities_suppressed_turn == turn:
        return False
    expires = permanent.temporary_keywords.get(keyword, -1)
    if expires == NO_EXPIRY or expires >= turn:
        return True

    try:
        from .scripting import get_registry
    except ImportError:
        # lupa (simulation group) is not installed; fall back to card text.
        pass
    else:
        if get_registry().has_keyword(permanent.card.code, keyword):
            return True
        if game is not None:
            owner = next(
                (
                    index
                    for index, player in enumerate(game.state.players)
                    if any(
                        candidate is permanent
                        for candidate in (
                            *player.forwards,
                            *player.backups,
                            *player.monsters,
                        )
                    )
                ),
                None,
            )
            if owner is not None:
                player = game.state.players[owner]
                own_script = get_registry().get(permanent.card.code)
                if own_script is not None:
                    for entry in _script_entries(own_script, "conditional_keywords"):
                        if str(entry["keyword"]) != keyword:
                            continue
                        required = entry["control_name"]
                        if required and game._controls_name(player, str(required)):
                            return True
            for index, player in enumerate(game.state.players):
                if owner is None or index != owner:
                    continue
                for source in (*player.forwards, *player.backups, *player.monsters):
                    if source.abilities_suppressed_turn == turn:
                        continue
                    script = get_registry().get(source.card.code)
                    if script is None:
                        continue
                    for (
                        granted_keyword,
                        card_name,
                        max_cost,
                        job,
                        category,
                    ) in script.static_grants:
                        if granted_keyword != keyword:
                            continue
                        if (
                            card_name is not None
                            and permanent.card.name.lower() != card_name.lower()
                        ):
                            continue
                        if max_cost is not None and permanent.card.cost > max_cost:
                            continue
                        if job is not None and permanent.card.job != job:
                            continue
                        if (
                            category is not None
                            and category not in permanent.card.categories
                        ):
                            continue
                        return True

    return permanent.card.has_keyword(keyword)


def legal_targets(game: Game, controller: int) -> tuple[PermanentRef, ...]:
    """Return current Forward targets, controller's field first."""
    refs = []
    for player_index in (controller, 1 - controller):
        refs.extend(
            PermanentRef(player_index, "forwards", index)
            for index, _ in enumerate(game.state.players[player_index].forwards)
        )
    return game.filter_target_refs(controller, tuple(refs), None)


class AbilityResolver:
    """Collect triggers APNAP, push them, and resolve the stack LIFO.

    The target selector is a seam for interactive choice. Its default picks the
    first legal target so simulations can run headlessly; a UI can provide a
    selector that suspends for player input. Simultaneous triggers are stacked
    turn-player first, then non-turn-player; within a controlling player,
    triggers are currently collected in stable field order, but the player
    should be able to order their own triggers (CR 11.8.7; pending engine
    support for a choice step). Because the stack resolves LIFO, the order
    a player places their triggers reverses for resolution.
    """

    def __init__(self, target_selector: TargetSelector | None = None):
        self.stack: list[PendingAbility] = []
        self.target_selector = target_selector or self._first_target

    @staticmethod
    def _first_target(
        _game: Game,
        _controller: int,
        _source: Permanent,
        targets: tuple[PermanentRef, ...],
    ) -> PermanentRef | None:
        return targets[0] if targets else None

    @staticmethod
    def _lua_handler(permanent: Permanent, event: GameEvent):
        event_name = EVENT_NAMES.get(type(event))
        if event_name is None:
            return None
        try:
            from .scripting import get_registry
        except ImportError:
            return None
        registry = get_registry()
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
        return registry.handler(permanent.card.code, event_name)

    @staticmethod
    def _lua_key_for(permanent: Permanent, event: GameEvent) -> str:
        # engine event names match the scripting layer's handler keys;
        # scoped variants report themselves when they are the handler in play
        if isinstance(event, CardLeftField):
            try:
                from .scripting import get_registry
            except ImportError:
                return "leave_field"
            registry = get_registry()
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
        return EVENT_NAMES.get(type(event), "")

    @staticmethod
    def _trigger_applies(
        permanent: Permanent, controller: int, event: GameEvent, lua_key: str
    ) -> bool:
        """Source scoping for Lua triggers."""
        source = getattr(event, "source", None)
        self_scoped = {"enter_field", "attack", "block", "damage_opponent", "broken"}
        if lua_key == "attack" and source is not permanent:
            try:
                from .scripting import get_registry

                script = get_registry().get(permanent.card.code)
                if script is not None and script.data["global_attack"]:
                    return getattr(event, "player", None) == controller
            except ImportError:
                pass
        if lua_key in self_scoped and source is not permanent:
            return False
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
        if isinstance(event, PlayerReceivedDamage):
            return event.player == controller
        if lua_key == "attack_phase_start":
            return getattr(event, "player", None) == controller
        if lua_key == "broken":
            if not isinstance(event, CardLeftField) or not event.broken:
                return False
        return True

    def collect(self, game: Game, event: GameEvent) -> None:
        """Queue matching triggers in turn-player-first (APNAP) order."""
        active = game.state.turn_player
        for player_index in (active, 1 - active):
            player = game.state.players[player_index]
            permanents = [*player.forwards, *player.backups, *player.monsters]
            # a permanent that just left the field can still trigger its own
            # zone-move ability (CR 11.5.4, 11.8.16); it is in the break
            # zone when its trigger is collected
            if (
                isinstance(event, CardLeftField)
                and event.source is not None
                and player_index == event.player
                and event.source not in permanents
            ):
                permanents = permanents + [event.source]
            for permanent in permanents:
                if (
                    permanent.abilities_suppressed_turn == game.state.turn
                    or permanent.auto_abilities_suppressed
                ):
                    continue
                for definition in TRIGGERED_ABILITIES.values():
                    if (
                        definition.card_code == permanent.card.code
                        and definition.trigger is type(event)
                        and (
                            not definition.trigger_source_only
                            or getattr(event, "source", None) is permanent
                        )
                    ):
                        self.stack.append(
                            PendingAbility(definition, player_index, permanent, event)
                        )

                lua_key = self._lua_key_for(permanent, event)
                lua_handler = self._lua_handler(permanent, event)
                if lua_handler is not None and self._trigger_applies(
                    permanent, player_index, event, lua_key
                ):
                    definition = AbilityDefinition(
                        id=f"{permanent.card.code}:{lua_key}",
                        card_code=permanent.card.code,
                        trigger=type(event),
                    )
                    self.stack.append(
                        PendingAbility(
                            definition,
                            player_index,
                            permanent,
                            event,
                            lua_handler=lua_handler,
                        )
                    )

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
        """Resolve pending effects from the top of the LIFO stack."""
        while self.stack:
            pending = self.stack.pop()
            definition = pending.definition

            if pending.lua_handler is not None:
                run_lua_effect(
                    game,
                    pending.lua_handler,
                    pending.controller,
                    pending.source,
                    pending.event,
                )
                continue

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
                raise ValueError(f"Ability target is no longer legal: {target!r}")
            if definition.effect is not None:
                definition.effect(game, pending.controller, pending.source, target)


def _field_sources(player):
    for zone in ("forwards", "backups", "monsters"):
        for index, permanent in enumerate(getattr(player, zone)):
            yield zone, index, permanent


def _lua_registry():
    """Return the Lua card registry, or None when lupa is unavailable."""
    try:
        from .scripting import get_registry
    except ImportError:
        return None
    return get_registry()


def activated_actions(
    game: Game,
    controller: int | None = None,
    window: str | None = None,
) -> list[ActivateAbility]:
    """Build actions for affordable activations and their valid targets.

    ``controller`` defaults to the turn player. ``window`` selects ability
    windows: ``None`` is the Main/Attack phase window, ``"blocker_declaration"``
    and ``"block_response"`` expose abilities usable only in those steps.
    """
    if controller is None:
        controller = game.state.turn_player
    player = game.state.players[controller]
    targets = legal_targets(game, controller)
    actions: list[ActivateAbility] = []
    registry = _lua_registry()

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

        if window is None:
            for definition in ACTIVATED_ABILITIES.values():
                if definition.card_code != source.card.code:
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
                )
                if payments:
                    for target in ability_targets:
                        add_activation(definition.id, None, target)

        lua_abilities = registry.activations(source.card.code) if registry else ()
        for lua_ability in lua_abilities:
            if lua_ability.handler is None:
                continue
            if (lua_ability.window or None) != window:
                continue
            if player.damage < lua_ability.min_controller_damage:
                continue
            if (
                lua_ability.once_per_turn
                and source.abilities_used_turn == game.state.turn
            ):
                continue
            if lua_ability.dull_source and (
                source.dull or not _may_use_dull_ability(game, source, zone)
            ):
                continue
            if lua_ability.condition is not None:
                condition_ctx = LuaEffectContext(game, controller, source)
                if not lua_ability.condition(condition_ctx):
                    continue
            payments = game.ability_payments(
                lua_ability.cp_cost,
                excluded_backup=excluded,
                special_discard_name=(
                    source.card.name if lua_ability.special_discard else None
                ),
                sacrifice_backup=lua_ability.sacrifice_backup,
                player_index=controller,
            )
            if payments:
                add_activation(lua_ability.id, None, None)
    return actions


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
    registry = _lua_registry()
    lua_ability = (
        registry.activated_by_id(action.ability_id) if registry is not None else None
    )
    if definition is None and lua_ability is None:
        raise ValueError(f"Unknown activated ability: {action.ability_id}")

    source = game.resolve_permanent(action.source)
    if source.abilities_suppressed_turn == game.state.turn:
        raise ValueError("The ability source's abilities are suppressed")
    cp_cost = definition.cp_cost if definition is not None else lua_ability.cp_cost
    special_discard = bool(lua_ability and lua_ability.special_discard)
    if (
        lua_ability is not None
        and lua_ability.once_per_turn
        and source.abilities_used_turn == game.state.turn
    ):
        raise ValueError("This ability has already been used this turn")
    if (
        lua_ability is not None
        and game.state.players[action.source.player].damage
        < lua_ability.min_controller_damage
    ):
        raise ValueError("The ability's damage condition is not met")
    dull_source = (
        definition.dull_source if definition is not None else lua_ability.dull_source
    )
    target_forwards = definition.target_forwards if definition is not None else False

    if dull_source and source.dull:
        raise ValueError("The ability source cannot pay its dull cost")
    if dull_source and not _may_use_dull_ability(game, source, action.source.zone):
        raise ValueError("The ability source cannot use a dull-cost ability this turn")
    if source.card.code != action.ability_id.split(":")[0]:
        raise ValueError("The ability source no longer matches")
    if target_forwards:
        if action.target is None or action.target not in legal_targets(
            game, action.source.player
        ):
            raise ValueError("The ability target is no longer legal")
    excluded = action.source.index if action.source.zone == "backups" else None
    payment = action.payment or Payment()
    if not game.can_pay_ability(
        cp_cost,
        payment,
        excluded_backup=excluded,
        special_discard_name=source.card.name if special_discard else None,
        sacrifice_backup=bool(lua_ability and lua_ability.sacrifice_backup),
        player_index=action.source.player,
    ):
        raise ValueError("The ability cost cannot be paid")

    source_label = _source_label(source)
    effect_name = _ability_name(source)
    player = game.state.players[action.source.player]
    paid_details = list(payment.spent_cp)
    if payment.special_discard is not None:
        special_card = player.hand[payment.special_discard]
        paid_details.append(
            f"discard {special_card.code} {special_card.name} for Special"
        )
    if payment.sacrifice_backup is not None:
        sacrificed = player.backups[payment.sacrifice_backup]
        paid_details.append(f"sacrifice {sacrificed.card.code} {sacrificed.card.name}")
    if dull_source:
        paid_details.append("dull source")
    if lua_ability is not None and lua_ability.discard_source:
        paid_details.append("put source in Break Zone")
    paid_text = "; paid " + ", ".join(paid_details) if paid_details else ""
    game.state.record(f"{source_label} - {effect_name}: activates{paid_text}")

    game.pay_ability(payment, player_index=action.source.player)
    if dull_source:
        source.dull = True

    if lua_ability is not None:
        if lua_ability.once_per_turn:
            source.abilities_used_turn = game.state.turn
        source_target = LuaTarget(game, source, action.source.player)
        if lua_ability.discard_source:
            source_target.discard_source()
        run_lua_effect(game, lua_ability.handler, action.source.player, source)
        return

    game.ability_resolver.stack.append(
        PendingAbility(
            definition, action.source.player, source, None, target=action.target
        )
    )
    game.ability_resolver.resolve_all(game)
