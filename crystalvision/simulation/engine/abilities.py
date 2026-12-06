"""Small, typed hooks for FFTCG card abilities.

Card definitions stay in the CSV. This module registers executable Python
handlers by card code; a declarative effect format can be layered on later
without changing the event and stack interface.
"""

from __future__ import annotations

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


GameEvent: TypeAlias = CardEnteredField | CardAttacked | CardLeftField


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
    CardLeftField: "leave_field",
}

# Sentinel expiry for keywords that are never removed automatically.
NO_EXPIRY = 10**9


class LuaTarget:
    """Card operations exposed to Lua scripts (one resolution window)."""

    def __init__(self, game: Game, permanent: Permanent) -> None:
        self.game = game
        self.permanent = permanent

    def __repr__(self) -> str:
        return f"<LuaTarget {self.permanent.card.code}>"

    def dull(self) -> None:
        self.permanent.dull = True

    def activate(self) -> None:
        self.permanent.dull = False

    def freeze(self) -> None:
        self.permanent.frozen = True

    def deal_damage(self, amount: int) -> None:
        self.permanent.damage += int(amount)

    def gain_power(self, amount: int) -> None:
        self.permanent.power_bonus += int(amount)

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

    def return_to_hand(self) -> None:
        """Return this permanent to its owner's hand."""
        found = self._find_source()
        if found is None:
            return
        player, permanents, index = found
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
        return LuaTarget(self.game, self.source_card)

    def _choose(self, refs: tuple[PermanentRef, ...]) -> LuaTarget | None:
        reference = self.game.ability_resolver.target_selector(
            self.game, self.controller, self.source_card, refs
        )
        if reference is None:
            return None
        return LuaTarget(self.game, self.game.resolve_permanent(reference))

    @staticmethod
    def _lua_array(values):
        try:
            from .scripting import get_registry
        except ImportError:
            return values
        return get_registry()._runtime.table_from(values)

    def power(self) -> int:
        return self.permanent.power

    def deal_damage_opponent_forwards(self, amount: int) -> None:
        """Deal damage to every Forward the opponent controls."""
        opponent = self.game.state.players[1 - self.controller]
        for forward in opponent.forwards:
            forward.damage += int(amount)

    def put_card_in_damage_zone(self, card: Card, by_damage: bool = False) -> None:
        """Move a card to the controller's Damage Zone through the engine hook."""
        self.game.put_card_in_damage_zone(
            self.controller, card, by_damage=bool(by_damage)
        )

    def activate_backups(self) -> None:
        for backup in self.game.state.players[self.controller].backups:
            backup.dull = False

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
        return max((forward.power for forward in player.forwards), default=0)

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
                result.append(LuaTarget(self.game, forward))
        return self._lua_array(result)

    def choose_forward(self) -> LuaTarget | None:
        return self.choose_forward_filtered()

    def choose_forward_filtered(
        self,
        scope: str = "all",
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
            for index, forward in enumerate(
                self.game.state.players[player_index].forwards
            ):
                if max_cost is None or forward.card.cost <= int(max_cost):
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

    def choose_opponent_forward(self) -> LuaTarget | None:
        return self.choose_forward_filtered("opponent")

    def is_blocking(self, target: LuaTarget) -> bool:
        return self.game.state.blocker is target.permanent

    def search_card_name(self, card_name: str) -> bool:
        """Search the controller's deck for a matching card name."""
        player = self.game.state.players[self.controller]
        wanted = str(card_name).strip().lower()
        for index, card in enumerate(player.deck):
            names = {part.strip().lower() for part in card.name.split("/")}
            if wanted in names or card.name.strip().lower() == wanted:
                player.hand.append(player.deck.pop(index))
                self.game.state.record(f"{card.code} is added to {player.name}'s hand")
                return True
        return False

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

    def highest_power_forward(self) -> int:
        player = self.game.state.players[self.controller]
        return max((forward.power for forward in player.forwards), default=0)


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


def has_keyword(
    permanent: Permanent, keyword: str, turn: int, game: Game | None = None
) -> bool:
    """Check temporary, Lua-scripted and printed keywords."""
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
            for index, player in enumerate(game.state.players):
                if owner is None or index != owner:
                    continue
                for source in (*player.forwards, *player.backups, *player.monsters):
                    script = get_registry().get(source.card.code)
                    if script is None:
                        continue
                    for granted_keyword, card_name, max_cost in script.static_grants:
                        if granted_keyword != keyword:
                            continue
                        if (
                            card_name is not None
                            and permanent.card.name.lower() != card_name.lower()
                        ):
                            continue
                        if max_cost is not None and permanent.card.cost > max_cost:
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
    return tuple(refs)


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
        self_scoped = {"enter_field", "attack", "broken"}
        if lua_key in self_scoped and source is not permanent:
            return False
        if lua_key == "leave_field" and isinstance(event, CardLeftField):
            if permanent is source:
                return True
            if _is_self_scoped_leave(permanent):
                return False
            return _own_backup_leave_applies(controller, event)
        if lua_key == "backup_broken":
            if not isinstance(event, CardLeftField) or not (
                event.was_backup and event.broken
            ):
                return False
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


def activated_actions(game: Game) -> list[ActivateAbility]:
    """Build actions for affordable activations and their valid targets."""
    controller = game.state.turn_player
    player = game.state.players[controller]
    targets = legal_targets(game, controller)
    actions: list[ActivateAbility] = []
    registry = _lua_registry()

    for zone, source_index, source in _field_sources(player):
        if source.dull:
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

        for definition in ACTIVATED_ABILITIES.values():
            if definition.card_code != source.card.code:
                continue
            if definition.dull_source and not _may_use_dull_ability(game, source, zone):
                continue
            ability_targets = targets if definition.target_forwards else (None,)
            if definition.target_forwards and not targets:
                continue
            payments = game.ability_payments(
                definition.cp_cost, excluded_backup=excluded
            )
            if payments:
                for target in ability_targets:
                    add_activation(definition.id, None, target)

        lua_ability = registry.activated(source.card.code) if registry else None
        if lua_ability is not None and lua_ability.handler is not None:
            if (
                lua_ability.once_per_turn
                and source.abilities_used_turn == game.state.turn
            ):
                continue
            if lua_ability.dull_source and not _may_use_dull_ability(
                game, source, zone
            ):
                continue
            payments = game.ability_payments(
                lua_ability.cp_cost,
                excluded_backup=excluded,
                special_discard_code=(
                    source.card.code if lua_ability.special_discard else None
                ),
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
    cp_cost = definition.cp_cost if definition is not None else lua_ability.cp_cost
    special_discard = bool(lua_ability and lua_ability.special_discard)
    if (
        lua_ability is not None
        and lua_ability.once_per_turn
        and source.abilities_used_turn == game.state.turn
    ):
        raise ValueError("This ability has already been used this turn")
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
        special_discard_code=source.card.code if special_discard else None,
    ):
        raise ValueError("The ability cost cannot be paid")

    game.pay_ability(payment)
    if dull_source:
        source.dull = True

    if lua_ability is not None:
        if lua_ability.once_per_turn:
            source.abilities_used_turn = game.state.turn
        source_target = LuaTarget(game, source)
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
