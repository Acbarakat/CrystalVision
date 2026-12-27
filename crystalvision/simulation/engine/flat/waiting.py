"""What waits on the stack, and temporary effects, between objects and block.

A Summon or an ability on the stack is a :class:`~..rules.StackObject` for the engine
and an entry (``E_``) in the block; an auto-ability that is not on the stack yet is a
:class:`~..abilities.PendingAbility`. An object is only made when the objects of a game
are brought up to date, and an entry never changes, so each belongs to a serial number.
What the block has no words for becomes an ``OPAQUE`` entry: the engine plays it.
"""

# ruff: noqa: F405
from __future__ import annotations

from typing import Any

from ..abilities import (
    CANNOT_BE_BROKEN,
    LOSES_ABILITIES,
    LOSES_KEYWORD,
    NEXT_DAMAGE_ZERO,
    AbilityDefinition,
    AttackPhaseStart,
    CardAttacked,
    CardBlocked,
    CardDamagedOpponent,
    CardEnteredField,
    CardLeftField,
    DeclaredPick,
    MainPhaseStart,
    PendingAbility,
    PlayerReceivedDamage,
    SummonCast,
    TargetDeclaration,
    _ability_name,
    describe_activation,
    run_lua_effect,
)
from ..cards import Card
from ..clone import clone
from ..rules import Game, StackObject, _resolve_cast, _resolve_trigger
from ..state import AppliedEffect, GameState, Later, Permanent, expiry_duration
from .arrays import equal, identity
from .layout import *  # noqa: F403
from .printings import NotFlat, Printings
from .programs import KEYWORDS
from .schema import HANDLERS

EVENTS = {
    CardEnteredField: EVENT_ENTERS,
    CardAttacked: EVENT_ATTACKS,
    AttackPhaseStart: EVENT_ATTACK_PHASE,
    CardBlocked: EVENT_BLOCKS,
    CardDamagedOpponent: EVENT_DAMAGES,
    PlayerReceivedDamage: EVENT_DAMAGED,
    SummonCast: EVENT_SUMMON,
    CardLeftField: EVENT_LEAVES,
    MainPhaseStart: EVENT_MAIN_1,
}
WITHOUT_SOURCE = {EVENT_ATTACK_PHASE, EVENT_DAMAGED, EVENT_SUMMON, EVENT_MAIN_1}
CAUSES = {None: BY_NOTHING, "summon": BY_SUMMON, "ability": BY_ABILITY}
CAUSES["special"] = BY_SPECIAL
CAUSE_OF = {number: cause for cause, number in CAUSES.items()}
KEYWORD_OF = {bit: name for name, bit in KEYWORDS.items()}
#: Notes about an effect that is not a number of the engine: its words
OTHERS = {
    NOTE_LOST: LOSES_KEYWORD,
    NOTE_SUPPRESSED: LOSES_ABILITIES,
    NOTE_UNBREAKABLE: CANNOT_BE_BROKEN,
    NOTE_SHIELD: NEXT_DAMAGE_ZERO,
}


class Waiting:
    """The objects that belong to the entries of one block.

    ``bridge`` is the :class:`~.bridge.Bridge` of the block ``S``; it knows the numbers
    of cards and permanents."""

    __slots__ = ("bridge", "objects", "serials")

    def __init__(self, bridge: Any) -> None:
        self.bridge = bridge
        self.objects: dict[int, Any] = {}  # serial number -> object
        self.serials: dict[int, int] = {}  # id(object) -> serial number

    def forget(self, known: int) -> None:
        """Drop the objects from the serial number ``known`` on: what made them was
        taken back."""
        for serial in [serial for serial in self.objects if serial >= known]:
            del self.serials[identity(self.objects.pop(serial))]

    def copy_from(self, like: Waiting, memo: dict) -> None:
        """Take copies of the objects of ``like``, with the same serial numbers."""
        for serial, item in like.objects.items():
            copy = self.objects[serial] = clone(item, memo)
            self.serials[identity(copy)] = serial

    def clear(self) -> None:
        if self.objects:
            self.objects, self.serials = {}, {}

    # ------------------------------------------------------------------
    # From the objects to the block
    # ------------------------------------------------------------------
    def write(self, S, state: GameState, pending: list) -> None:
        """The stack and the auto-abilities that are not there yet."""
        stack = state.stack
        if len(stack) > STACK_MAX or len(pending) > PENDING_MAX:
            raise NotFlat("Too much on the stack")
        S[S_NSTACK], S[S_NPENDING] = len(stack), len(pending)
        if S[S_NEXT_SERIAL] == 0:
            S[S_NEXT_SERIAL] = 1
        e = S_STACK
        for item in stack:
            self.start(S, e, item)
            if not self.write_object(S, e, state, item):
                self.start(S, e, item)
                S[e + E_KIND] = OPAQUE
            e += E_SIZE
        e = S_PENDING
        for item in pending:
            self.start(S, e, item)
            if not self.write_pending(S, e, item):
                self.start(S, e, item)
                S[e + E_KIND] = OPAQUE
            e += E_SIZE

    def start(self, S, e, item: Any) -> None:
        """An entry that only says whose the object is, and its serial number."""
        known = self.serials.get(identity(item))
        if known is not None:
            serial = known
        else:
            serial = S[S_NEXT_SERIAL]
            S[S_NEXT_SERIAL] = serial + 1
            self.objects[serial] = item
            self.serials[identity(item)] = serial
        for i in range(E_SIZE):
            S[e + i] = 0
        S[e + E_SERIAL] = serial
        S[e + E_SEAT] = item.controller

    def write_object(self, S, e, state: GameState, item: Any) -> bool:
        """An object on the stack. Returns False if there is no such entry."""
        table: Printings = self.bridge.printings
        if type(item.resolve) is not Later:
            return False
        function, arguments = item.resolve.function, item.resolve.arguments
        if function is _resolve_trigger:
            return self.write_pending(S, e, arguments[1]) and (
                self.write_targets(S, e, arguments[2])
            )
        if function is _resolve_cast:
            _game, player, card, controller, declaration = arguments
            number = self.bridge.code(card)
            if state.players[controller] is not player:
                return False
            place = Q_ON + ON_PLAY_HANDLER
            S[e + E_KIND] = IS_SUMMON
            S[e + E_CARD] = number
            S[e + E_UID] = NONE
            S[e + E_HANDLER] = table.table[(number & PRINTING) * Q_SIZE + place]
            return self.write_targets(S, e, declaration)
        if function is not run_lua_effect:
            return False
        _, handler, _, source, event, x, declaration, power, _ = arguments
        if type(source) is not Permanent or event is not None:
            return False
        number = self.bridge.code(source.card)
        for i in range(len(table.abilities[number & PRINTING])):
            row = (number & PRINTING) * Q_SIZE + Q_ABILITIES + i * A_SIZE
            place = table.table[row + A_HANDLER]
            if table.handlers[place][0] is handler:
                label, special = ability_label(table, number & PRINTING, i)
                if label == item.label and special == item.special:
                    S[e + E_KIND] = IS_ABILITY
                    S[e + E_CARD] = number
                    S[e + E_UID] = self.bridge.uid(source)
                    S[e + E_HANDLER] = place
                    S[e + E_ABILITY] = i
                    S[e + E_SPECIAL] = special
                    S[e + E_X] = x
                    S[e + E_POWER] = power or 0
                    return self.write_targets(S, e, declaration)
        return False  # an ability that another card gave it

    def write_pending(self, S, e, item: PendingAbility) -> bool:
        """The same for an auto-ability."""
        table: Printings = self.bridge.printings
        key = item.definition.id.partition(":")[2]
        if item.lua_handler is None or key not in HANDLERS:
            return False
        number = self.bridge.code(item.source.card)
        place = (number & PRINTING) * Q_SIZE + Q_ON + HANDLERS.index(key)
        place = table.table[place]
        if not place or table.handlers[place][0] is not item.lua_handler:
            return False
        S[e + E_KIND] = IS_TRIGGER
        S[e + E_CARD] = number
        S[e + E_UID] = self.bridge.uid(item.source)
        S[e + E_HANDLER] = place
        return self.write_event(S, e + E_EVENT, item.event)

    def write_targets(self, S, e, declaration: TargetDeclaration | None) -> bool:
        """What was chosen for an entry already."""
        if declaration is None:
            return True
        if declaration.cards or len(declaration.modes) > MODES_MAX:
            return False
        for i, mode in enumerate(declaration.modes):
            S[e + E_MODES + i] = mode
        S[e + E_NMODES] = len(declaration.modes)
        S[e + E_DECLARED] = 1
        S[e + E_CANCELLED] = declaration.cancelled
        count = chosen = 0
        for pick in declaration.picks:
            permanents = pick.permanents or ()
            if count >= PICKS_MAX or chosen + len(permanents) > CHOSEN_MAX:
                return False
            flags = len(permanents)
            if pick.permanents is None:
                flags |= UNDECLARED
            if pick.notify:
                flags |= NOTIFIES
            if pick.unfulfilled:
                flags |= UNFULFILLED
            if pick.snapshot:
                flags |= SNAPSHOT
            S[e + E_PICKS + count] = flags
            count += 1
            for permanent in permanents:
                S[e + E_CHOSEN + 2 * chosen] = self.bridge.uid(permanent)
                S[e + E_CHOSEN + 2 * chosen + 1] = self.bridge.code(permanent.card)
                chosen += 1
        S[e + E_NPICKS], S[e + E_NCHOSEN] = count, chosen
        return True

    def write_event(self, S, v, event: Any) -> bool:
        """The event that an auto-ability saw, at ``v``."""
        what = EVENTS.get(type(event))
        if what is None:
            return False
        S[v + EV_WHAT] = what
        S[v + EV_PLAYER] = event.player
        S[v + EV_UID] = S[v + EV_CAUSER] = NONE
        if what == EVENT_SUMMON:
            S[v + EV_CARD] = self.bridge.code(event.card)
        if what in WITHOUT_SOURCE:
            return True
        S[v + EV_UID] = self.bridge.uid(event.source)
        S[v + EV_CARD] = self.bridge.code(event.source.card)
        if what == EVENT_ENTERS:
            S[v + EV_ZONE] = self.bridge.printings.text(event.from_zone or "")
            if event.controller is not None:
                S[v + EV_CAUSER] = event.controller
        elif what == EVENT_ATTACKS:
            S[v + EV_FLAGS] = AS_PARTY if event.party else 0
        elif what == EVENT_BLOCKS:
            if len(event.attackers) > MEMBERS_MAX:
                return False
            S[v + EV_CAUSER] = self.bridge.uid(event.attacker)
            S[v + EV_NMEMBERS] = len(event.attackers)
            for i, member in enumerate(event.attackers):
                S[v + EV_MEMBERS + i] = self.bridge.uid(member)
        elif what == EVENT_LEAVES:
            S[v + EV_ZONE] = self.bridge.printings.text(event.zone)
            flags = BROKEN if event.broken else 0
            if event.was_backup:
                flags |= WAS_BACKUP
            if event.was_monster:
                flags |= WAS_MONSTER
            if event.was_forward:
                flags |= WAS_FORWARD
            S[v + EV_FLAGS] = flags
            S[v + EV_CAUSE] = CAUSES[event.cause_kind]
            if event.cause_controller is not None:
                S[v + EV_CAUSER] = event.cause_controller
        return True

    # ------------------------------------------------------------------
    # From the block to the objects
    # ------------------------------------------------------------------
    def read(self, S, B, state: GameState, game: Game) -> None:
        """Bring the stack and the auto-abilities that wait up to date with ``S``. As
        the objects have them, they are in ``B``."""
        n = S[S_NSTACK]
        if n != B[S_NSTACK] or not equal(S, B, S_STACK, n * E_SIZE):
            state.stack[:] = [
                self.object_of(S, S_STACK + i * E_SIZE, state, game) for i in range(n)
            ]
        n = S[S_NPENDING]
        if n != B[S_NPENDING] or not equal(S, B, S_PENDING, n * E_SIZE):
            game.ability_resolver.stack = [
                self.object_of(S, S_PENDING + i * E_SIZE, None, None) for i in range(n)
            ]

    def object_of(self, S, e, state: GameState | None, game: Game | None) -> Any:
        """The object of the entry at ``e``. A ``game`` means that it is on the
        stack."""
        serial = S[e + E_SERIAL]
        item = self.objects.get(serial)
        if item is not None:
            return item
        if game is None:
            item = self.pending(S, e)
        else:
            item = self.on_stack(S, e, state, game)
        self.objects[serial] = item
        self.serials[identity(item)] = serial
        return item

    def on_stack(self, S, e, state: GameState, game: Game) -> StackObject:
        bridge, table = self.bridge, self.bridge.printings
        kind, seat = S[e + E_KIND], S[e + E_SEAT]
        targets = self.targets(S, e)
        if kind == IS_TRIGGER:
            item = self.pending(S, e)
            code, name = item.source.card.code, item.source.card.name
            return StackObject(
                "trigger",
                seat,
                f"{code} {name} auto-ability",
                Later(_resolve_trigger, game, item, targets),
                source=item.source,
                declaration=targets,
            )
        if kind == IS_SUMMON:
            card: Card = bridge.cards[S[e + E_CARD] // COPY]
            player = state.players[seat]
            return StackObject(
                "summon",
                seat,
                f"{card.code} {card.name} (Summon)",
                Later(_resolve_cast, game, player, card, seat, targets),
                card=card,
                declaration=targets,
            )
        if kind != IS_ABILITY:
            raise NotFlat("Only the engine knows what this is")
        source: Permanent = bridge.permanents[S[e + E_UID]]
        number = S[e + E_CARD] & PRINTING
        label, special = ability_label(table, number, S[e + E_ABILITY])
        handler = table.handlers[S[e + E_HANDLER]][0]
        resolve = Later(
            run_lua_effect,
            game,
            handler,
            seat,
            source,
            None,
            S[e + E_X],
            targets,
            S[e + E_POWER] or None,
            "special" if special else None,
        )
        return StackObject(
            "ability",
            seat,
            label,
            resolve,
            source=source,
            declaration=targets,
            special=special,
        )

    def pending(self, S, e) -> PendingAbility:
        table: Printings = self.bridge.printings
        source: Permanent = self.bridge.permanents[S[e + E_UID]]
        function, key = table.handlers[S[e + E_HANDLER]]
        event = self.event(S, e + E_EVENT)
        code = source.card.code
        definition = AbilityDefinition(f"{code}:{key}", code, type(event))
        seat = S[e + E_SEAT]
        return PendingAbility(definition, seat, source, event, lua_handler=function)

    def targets(self, S, e) -> TargetDeclaration | None:
        if not S[e + E_DECLARED]:
            return None
        found = TargetDeclaration()
        found.cancelled = S[e + E_CANCELLED] != 0
        found.modes = [S[e + E_MODES + i] for i in range(S[e + E_NMODES])]
        place = e + E_CHOSEN
        for k in range(S[e + E_NPICKS]):
            pick = S[e + E_PICKS + k]
            permanents = []
            for _ in range(pick & PICKED):
                permanents.append(self.bridge.permanents[S[place]])
                place += 2
            found.picks.append(
                DeclaredPick(
                    None if pick & UNDECLARED else tuple(permanents),
                    pick & NOTIFIES != 0,
                    pick & UNFULFILLED != 0,
                    pick & SNAPSHOT != 0,
                )
            )
        return found

    def event(self, S, v) -> Any:
        """The event that is written at ``v``."""
        what, player = S[v + EV_WHAT], S[v + EV_PLAYER]
        if what == EVENT_SUMMON:
            return SummonCast(player, self.bridge.cards[S[v + EV_CARD] // COPY])
        if what == EVENT_DAMAGED:
            return PlayerReceivedDamage(player)
        if what == EVENT_MAIN_1:
            return MainPhaseStart(player)
        if what == EVENT_ATTACK_PHASE:
            return AttackPhaseStart(player)
        permanents, causer = self.bridge.permanents, S[v + EV_CAUSER]
        source: Permanent = permanents[S[v + EV_UID]]
        flags = S[v + EV_FLAGS]
        if what == EVENT_DAMAGES:
            return CardDamagedOpponent(player, source)
        if what == EVENT_ATTACKS:
            return CardAttacked(player, source, flags & AS_PARTY != 0)
        if what == EVENT_BLOCKS:
            members = [
                permanents[S[v + EV_MEMBERS + i]] for i in range(S[v + EV_NMEMBERS])
            ]
            return CardBlocked(player, source, permanents[causer], tuple(members))
        zone = self.bridge.printings.texts[S[v + EV_ZONE]]
        by = None if causer == NONE else causer
        if what == EVENT_ENTERS:
            return CardEnteredField(player, source, by, zone or None)
        return CardLeftField(
            player,
            source,
            self.bridge.cards[S[v + EV_CARD] // COPY],
            zone,
            flags & BROKEN != 0,
            flags & WAS_BACKUP != 0,
            flags & WAS_MONSTER != 0,
            flags & WAS_FORWARD != 0,
            CAUSE_OF[S[v + EV_CAUSE]],
            by,
        )


def ability_label(table: Printings, number: int, i: int) -> tuple[str, bool]:
    """What an activated ability of a printing is called on the stack, and whether it
    is a Special."""
    found = table.labels.get((number, i))
    if found is None:
        card: Card = table.cards[number]
        info = describe_activation(table.abilities[number][i], card)
        name = _ability_name(card)
        if info.special and info.name:
            name = f"Special {info.name}"
        found = f"{card.code} {card.name} - {name}", bool(info.special)
        table.labels[number, i] = found
    return found


def apply_note(
    permanent: Permanent, card: Card, seat, what, value, turn, table
) -> None:
    """Write down in the lists of ``permanent`` what an effect of ``card`` did to it,
    as ``LuaTarget`` does. The numbers that it changed are in the row."""
    records: list = permanent.effect_records
    if what == NOTE_LOST:
        permanent.lost_keywords[KEYWORD_OF[value]] = turn
    if what == NOTE_ONCE:
        for key in table.once_keys(value):
            permanent.once_per_turn_used[key] = turn
        return
    if what == NOTE_KEYWORD:
        name = KEYWORD_OF[value]
        permanent.temporary_keywords[name] = turn
        permanent.lost_keywords.pop(name, None)
        records[:] = [r for r in records if r.kind != "keyword" or r.value != name]
        kind, amount, text = "keyword", None, name
    elif what == NOTE_POWER:
        kind, amount, text = "power", value, None
    elif what == NOTE_OVERRIDE:
        records[:] = [r for r in records if r.kind not in ("power", "override")]
        kind, amount, text = "override", value, None
    else:
        kind, amount, text = "other", None, OTHERS[what]
        if what != NOTE_LOST:
            records[:] = [r for r in records if r.kind != "other" or r.value != text]
    records.append(
        AppliedEffect(
            kind=kind,
            amount=amount,
            value=text,
            source_name=card.name,
            source_code=card.code,
            source_controller=seat,
            duration=expiry_duration(turn, turn),
            expires_turn=turn,
            applied_turn=turn,
            ability=_ability_name(card),
            source_card=card,
        )
    )
