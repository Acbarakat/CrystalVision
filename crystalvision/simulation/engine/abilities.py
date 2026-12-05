"""Small, typed hooks for FFTCG card abilities.

Card definitions stay in the CSV. This module registers executable Python
handlers by card code; a declarative effect format can be layered on later
without changing the event and stack interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, TypeAlias

from .actions import Payment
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


GameEvent: TypeAlias = CardEnteredField | CardAttacked


@dataclass(frozen=True)
class ActivateAbility:
    """Activate a registered ability and choose its target in one action."""

    ability_id: str
    source: PermanentRef
    target: PermanentRef | None
    payment: Payment = Payment()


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


def _grant_brave_until_end_of_turn(
    game: Game, _controller: int, _source: Permanent, target: PermanentRef | None
) -> None:
    if target is not None:
        game.resolve_permanent(target).temporary_keywords["Brave"] = game.state.turn


def _grant_haste_until_end_of_turn(
    game: Game, _controller: int, _source: Permanent, target: PermanentRef | None
) -> None:
    if target is not None:
        game.resolve_permanent(target).temporary_keywords["Haste"] = game.state.turn


GEOMANCER_BRAVE = AbilityDefinition(
    id="1-115C:enters-grant-brave",
    card_code="1-115C",
    trigger=CardEnteredField,
    target_forwards=True,
    effect=_grant_brave_until_end_of_turn,
)
RED_MAGE_HASTE = AbilityDefinition(
    id="1-121C:dull-pay-lightning-grant-haste",
    card_code="1-121C",
    cp_cost=("Lightning",),
    dull_source=True,
    target_forwards=True,
    effect=_grant_haste_until_end_of_turn,
)

TRIGGERED_ABILITIES = {GEOMANCER_BRAVE.id: GEOMANCER_BRAVE}
ACTIVATED_ABILITIES = {RED_MAGE_HASTE.id: RED_MAGE_HASTE}

# These are also present in the card text. Keeping an explicit code registry
# makes static keyword support testable and permits structured data to replace
# text parsing incrementally. Unknown cards continue to use their printed text.
STATIC_KEYWORDS = {
    "1-014C": frozenset({"Brave"}),
    "1-029C": frozenset({"First Strike"}),
}


def has_keyword(permanent: Permanent, keyword: str, turn: int) -> bool:
    if permanent.temporary_keywords.get(keyword, -1) >= turn:
        return True
    static = keyword in STATIC_KEYWORDS.get(permanent.card.code, ())
    return static or permanent.card.has_keyword(keyword)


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
    turn-player first, then non-turn-player, in stable field order.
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

    def collect(self, game: Game, event: GameEvent) -> None:
        """Queue matching triggers in turn-player-first (APNAP) order."""
        active = game.state.turn_player
        for player_index in (active, 1 - active):
            player = game.state.players[player_index]
            permanents = [*player.forwards, *player.backups, *player.monsters]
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

    def resolve_all(self, game: Game) -> None:
        """Resolve pending effects from the top of the LIFO stack."""
        while self.stack:
            pending = self.stack.pop()
            definition = pending.definition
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


def activated_actions(game: Game) -> list[ActivateAbility]:
    """Build actions for affordable activations and their valid targets."""
    controller = game.state.turn_player
    player = game.state.players[controller]
    targets = legal_targets(game, controller)
    actions: list[ActivateAbility] = []

    for zone, source_index, source in _field_sources(player):
        if source.dull:
            continue
        for definition in ACTIVATED_ABILITIES.values():
            if definition.card_code != source.card.code:
                continue
            ability_targets = targets if definition.target_forwards else (None,)
            if definition.target_forwards and not targets:
                continue
            excluded = source_index if zone == "backups" else None
            for payment in game.ability_payments(
                definition.cp_cost, excluded_backup=excluded
            ):
                for target in ability_targets:
                    actions.append(
                        ActivateAbility(
                            definition.id,
                            PermanentRef(controller, zone, source_index),
                            target,
                            payment,
                        )
                    )
    return actions


def resolve_activation(game: Game, action: ActivateAbility) -> None:
    """Pay costs, then place and resolve the activated ability."""
    definition = ACTIVATED_ABILITIES.get(action.ability_id)
    if definition is None or definition.effect is None:
        raise ValueError(f"Unknown activated ability: {action.ability_id}")
    source = game.resolve_permanent(action.source)
    if definition.dull_source and source.dull:
        raise ValueError("The ability source cannot pay its dull cost")
    if source.card.code != definition.card_code:
        raise ValueError("The ability source no longer matches")
    if definition.target_forwards:
        if action.target is None or action.target not in legal_targets(
            game, action.source.player
        ):
            raise ValueError("The ability target is no longer legal")
    excluded = action.source.index if action.source.zone == "backups" else None
    if not game.can_pay_ability(
        definition.cp_cost, action.payment, excluded_backup=excluded
    ):
        raise ValueError("The ability cost cannot be paid")

    game.pay_ability(action.payment)
    if definition.dull_source:
        source.dull = True
    game.ability_resolver.stack.append(
        PendingAbility(
            definition, action.source.player, source, None, target=action.target
        )
    )
    game.ability_resolver.resolve_all(game)
