"""Basic 1v1 FFTCG rules engine.

Implements the core game loop from Comprehensive Rules v3.3: setup and
mulligan hook, turn phases, CP payment, playing characters, combat with
blockers, party attacks, damage, field limits and the loss conditions.

Out of scope for this first version: Limit Break, Warp/Priming, and the
priority/stack loop for Summon effects. Damage-revealed EX Bursts resolve
immediately; Summons played from hand still resolve without responses.
Brave, Haste, First Strike and Freeze affect the core loop. Party attacks and
the simplified attack/block activation windows are implemented for the Opus I
cards that need them.
"""

from __future__ import annotations

import itertools
import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from .actions import (
    Action,
    Attack,
    Block,
    EndTurn,
    PartyAttack,
    Pass,
    Payment,
    PaymentSpec,
    PlayCard,
)
from .abilities import (
    ACTIVATED_ABILITIES,
    AbilityResolver,
    ActivateAbility,
    CardAttacked,
    CardEnteredField,
    CardLeftField,
    PermanentRef,
    SummonCast,
    TargetSelector,
    NO_EXPIRY,
    activated_actions,
    has_keyword,
    _lua_registry,
    resolve_activation,
    run_lua_effect,
)
from .cards import Card
from .state import GameState, Permanent, Phase, PlayerState, Step

LIGHT_DARK = {"Light", "Dark"}
GameAction = Action | ActivateAbility


class IllegalAction(ValueError):
    """Raised when an action is not legal in the current state."""


@dataclass(frozen=True)
class GameRules:
    """Rule knobs; defaults follow Comprehensive Rules v3.3."""

    starting_hand: int = 5
    damage_to_lose: int = 7
    cp_per_discard: int = 2
    first_player_draws_one: bool = True
    require_matching_element: bool = True
    max_backups: int = 5
    hand_limit: int = 5
    max_turns: int = 100
    enforce_field_limits: bool = True
    ex_burst_on_lethal_damage: bool = True


def _is_light_or_dark(card: Card) -> bool:
    return bool(set(card.elements) & LIGHT_DARK)


def _forward_label(permanent: Permanent) -> str:
    card = permanent.card
    kind = "Forward" if permanent.is_forward else card.card_type
    return f"{card.code} {card.name} ({kind})"


_PARTY_ANY_ELEMENT_RE = re.compile(
    r"\bcan form a party with (?:1 )?Forwards? of any Element\b(?!\s+this turn)",
    re.IGNORECASE,
)
_PARTY_RESTRICTED_ANY_ELEMENT_RE = re.compile(
    r"\b(?P<kind>Job|Category)\s+(?P<name>.+?)\s+Forwards\s+you\s+control\s+"
    r"can\s+form\s+a\s+party\s+with\s+"
    r"(?:(?P=kind)\s+(?P=name)\s+)?Forwards\s+of\s+any\s+Element\b",
    re.IGNORECASE,
)


def _plain_party_printed(printed: str) -> str:
    printed = printed.replace("[[br]]", "\n")
    printed = re.sub(r"\[\[(?:i|b|s|ex)\]\]", "", printed)
    printed = printed.replace("[[/]]", "")
    return printed


def _printed_party_any_element(permanent: Permanent) -> bool:
    printed = _plain_party_printed(permanent.card.text or "")
    if _PARTY_RESTRICTED_ANY_ELEMENT_RE.search(printed):
        return False
    return bool(
        _PARTY_ANY_ELEMENT_RE.search(printed)
        or re.search(r"\bcan form a party with any Element\b", printed, re.I)
    )


def _printed_party_restricted_any_element(
    permanent: Permanent,
) -> tuple[str, str] | None:
    printed = _plain_party_printed(permanent.card.text or "")
    match = _PARTY_RESTRICTED_ANY_ELEMENT_RE.search(printed)
    if match is None:
        return None
    return match.group("kind").lower(), match.group("name").strip().lower()


def _member_matches_party_scope(member: Permanent, kind: str, value: str) -> bool:
    if kind == "job":
        return (member.card.job or "").strip().lower() == value
    if kind == "category":
        return value in {
            category.strip().lower() for category in member.card.categories
        }
    return False


class Game:
    """A two-player basic FFTCG game."""

    def __init__(
        self,
        decks: Sequence[Sequence[Card]],
        names: Sequence[str] = ("Player 1", "Player 2"),
        seed: int | None = None,
        rules: GameRules | None = None,
        first_player: int = 0,
        auto_start: bool = True,
        target_selector: TargetSelector | None = None,
        ex_burst_selector: Callable[[Game, int, Card], bool] | None = None,
        discard_selector: (
            Callable[[Game, int, tuple[Card, ...]], int | None] | None
        ) = None,
        optional_selector: Callable[[Game, int, Permanent | Card], bool] | None = None,
        element_selector: (
            Callable[[Game, int, Permanent | Card, Sequence[str]], str | None] | None
        ) = None,
        backup_overflow_selector: (
            Callable[[Game, int, tuple[Permanent, ...]], Permanent | None] | None
        ) = None,
        search_choice_selector: (
            Callable[
                [Game, int, Permanent | Card, tuple[Card, ...], str, bool],
                Card | None,
            ]
            | None
        ) = None,
    ) -> None:
        if len(decks) != 2:
            raise ValueError("Exactly two decks are required")

        self.rules = rules or GameRules()
        self.ability_resolver = AbilityResolver(target_selector)
        self.ex_burst_selector = ex_burst_selector or (
            lambda _game, _player, _card: True
        )
        self.discard_selector = discard_selector or (lambda _game, _player, _hand: None)
        self.optional_selector = optional_selector or (
            lambda _game, _player, _source: True
        )
        self.element_selector = element_selector
        self.backup_overflow_selector = backup_overflow_selector or (
            lambda _game, _player, choices: choices[0] if choices else None
        )
        self.search_choice_selector = search_choice_selector
        self.rng = random.Random(seed)
        self.state = GameState(
            players=[
                PlayerState(name=names[index], deck=list(deck))
                for index, deck in enumerate(decks)
            ],
            turn_player=first_player,
        )
        for player in self.state.players:
            self.rng.shuffle(player.deck)
            player.draw(self.rules.starting_hand)

        self._mulligans = [False, False]
        self._started = False
        # (turn, target permanent, controller, source permanent, card code)
        self.delayed_break_watches: list[
            tuple[int, Permanent, int, Permanent, str]
        ] = []
        if auto_start:
            self.start()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def start(self) -> None:
        if self._started:
            raise IllegalAction("The game has already started")
        self._started = True
        self._start_turn(first=True)

    def mulligan(self, player_index: int) -> None:
        """Put the whole opening hand on the deck bottom in hand order, then redraw.

        The current UI does not expose bottom ordering, so preserving the
        opening hand's order gives a deterministic interpretation of CR 8.2.1.4.
        """
        if self._started:
            raise IllegalAction("Mulligan must happen before the first turn")
        if self._mulligans[player_index]:
            raise IllegalAction("Already mulliganed")
        player = self.state.players[player_index]
        player.deck.extend(player.hand)
        player.hand.clear()
        player.draw(self.rules.starting_hand)
        self._mulligans[player_index] = True

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    @property
    def over(self) -> bool:
        return self.state.winner is not None or self.state.draw

    def active_player(self) -> PlayerState:
        return self.state.players[self.state.turn_player]

    def opponent(self) -> PlayerState:
        return self.state.players[1 - self.state.turn_player]

    @property
    def decision_player(self) -> int:
        """Seat that makes the current decision (defender during block step)."""
        if self.state.step is Step.BLOCKER_DECLARATION:
            return 1 - self.state.turn_player
        if self.state.step is Step.BLOCK_RESPONSE:
            if self.state.block_response_player is not None:
                return self.state.block_response_player
        return self.state.turn_player

    @staticmethod
    def _has_temporary_keyword(permanent: Permanent, keyword: str, turn: int) -> bool:
        expiry = permanent.temporary_keywords.get(keyword, -1)
        return expiry == NO_EXPIRY or expiry >= turn

    @staticmethod
    def _text_clauses(card: Card) -> list[str]:
        text = re.sub(r"\[\[/?(?:br|i|ex|s)[^]]*\]\]", " ", card.text or "")
        text = re.sub(r"<[^>]+>", " ", text)
        return [
            clause.strip().rstrip(".").lower()
            for clause in re.split(r"[\n;.]", text)
            if clause.strip()
        ]

    def _has_unconditional_block_text(self, permanent: Permanent, phrase: str) -> bool:
        """Recognize direct printed cannot-block clauses, excluding qualifiers."""
        names = {permanent.card.name.lower(), "this forward", "it"}
        for clause in self._text_clauses(permanent.card):
            for name in names:
                prefix = f"{name} {phrase}"
                if clause.startswith(prefix):
                    qualifier = clause[len(prefix) :]
                    if not qualifier.startswith(
                        " by a forward"
                    ) and not qualifier.startswith(" a forward"):
                        return True
        return False

    def _is_block_legal(self, attacker: Permanent, blocker: Permanent) -> bool:
        turn = self.state.turn
        if not blocker.is_forward or blocker.dull:
            return False
        if self._has_temporary_keyword(blocker, "Cannot Block", turn):
            return False
        if self._has_unconditional_block_text(blocker, "cannot block"):
            return False
        if self._has_temporary_keyword(attacker, "Cannot Be Blocked", turn):
            return False
        if self._has_unconditional_block_text(attacker, "cannot be blocked"):
            return False

        # Common printed cost/power limitations from CR 10.1.3.1.2.
        for clause in self._text_clauses(attacker.card):
            if "cannot be blocked by a forward" not in clause:
                continue
            cost_limit = re.search(r"cost (\d+) or more", clause)
            if cost_limit and blocker.card.cost >= int(cost_limit.group(1)):
                return False
            if "power greater than his" in clause and self.power_of(
                blocker
            ) > self.power_of(attacker):
                return False
            if "power greater than hers" in clause and self.power_of(
                blocker
            ) > self.power_of(attacker):
                return False
        for clause in self._text_clauses(blocker.card):
            if "cannot block a forward" not in clause:
                continue
            cost_limit = re.search(r"cost (\d+) or more", clause)
            if cost_limit and attacker.card.cost >= int(cost_limit.group(1)):
                return False
            if "power greater than his" in clause and self.power_of(
                attacker
            ) > self.power_of(blocker):
                return False
            if "power greater than hers" in clause and self.power_of(
                attacker
            ) > self.power_of(blocker):
                return False
        return True

    def power_of(self, permanent: Permanent) -> int:
        """Return current power, including continuous Lua card grants."""
        power = permanent.power
        try:
            from .scripting import get_registry
        except ImportError:
            return power
        for player in self.state.players:
            if not any(candidate is permanent for candidate in player.forwards):
                continue
            for source in (*player.forwards, *player.backups, *player.monsters):
                if source.abilities_suppressed_turn == self.state.turn:
                    continue
                script = get_registry().get(source.card.code)
                if not script:
                    continue
                for amount, element, job, scale, control_name in script.power_grants:
                    if control_name and not self._controls_name(player, control_name):
                        continue
                    if element and element not in self.elements_of(permanent):
                        continue
                    if job and permanent.card.job != job:
                        continue
                    if scale == "self" and source is not permanent:
                        continue
                    if scale == "backups":
                        power += (
                            amount * len(player.backups) if source is permanent else 0
                        )
                    elif scale == "other_forwards":
                        power += (
                            amount
                            * sum(target is not permanent for target in player.forwards)
                            if source is permanent
                            else 0
                        )
                    else:
                        power += amount
        return power

    def elements_of(self, permanent: Permanent) -> tuple[str, ...]:
        """Return current Elements: named override, else printed plus gains."""
        if (
            permanent.named_element is not None
            and permanent.named_element_turn == self.state.turn
        ):
            return (permanent.named_element,)
        if not any(
            permanent in self._all_permanents(player) for player in self.state.players
        ):
            return permanent.card.elements
        try:
            from .scripting import get_registry
        except ImportError:
            return permanent.card.elements
        if permanent.abilities_suppressed_turn == self.state.turn:
            return permanent.card.elements
        script = get_registry().get(permanent.card.code)
        if script is None:
            return permanent.card.elements
        return tuple(dict.fromkeys((*permanent.card.elements, *script.gained_elements)))

    def is_broken(self, permanent: Permanent) -> bool:
        power = self.power_of(permanent)
        return (
            permanent.is_forward
            and power <= 0
            or (power > 0 and permanent.damage >= power)
        )

    def _all_permanents(self, player: PlayerState) -> Iterable[Permanent]:
        yield from player.forwards
        yield from player.backups
        yield from player.monsters

    @staticmethod
    def _script_for(card_or_permanent: Card | Permanent):
        try:
            from .scripting import get_registry
        except ImportError:
            return None
        card = (
            card_or_permanent.card
            if isinstance(card_or_permanent, Permanent)
            else card_or_permanent
        )
        return get_registry().get(card.code)

    def _script_flag(self, card_or_permanent: Card | Permanent, flag: str) -> bool:
        script = self._script_for(card_or_permanent)
        return bool(
            script is not None and script.data is not None and script.data[flag]
        )

    def _field_script_flag(self, flag: str, controller: int | None = None) -> bool:
        indices = (0, 1) if controller is None else (controller,)
        for index in indices:
            for permanent in self._all_permanents(self.state.players[index]):
                if permanent.abilities_suppressed_turn == self.state.turn:
                    continue
                if self._script_flag(permanent, flag):
                    return True
        return False

    def _owner_index(self, permanent: Permanent) -> int | None:
        for index, player in enumerate(self.state.players):
            if any(
                candidate is permanent
                for candidate in (*player.forwards, *player.backups, *player.monsters)
            ):
                return index
        return None

    def _target_is_unselectable(
        self,
        permanent: Permanent,
        by_summon: bool,
        controller: int,
    ) -> bool:
        script = self._script_for(permanent)
        if script is None or script.data is None:
            return False
        owner = self._owner_index(permanent)
        if owner is None:
            return False
        table = script.data["unselectable_by"]
        if table is None:
            return False
        for _, entry in table.items():
            kind = str(entry["kind"])
            if kind == "summon" and not by_summon:
                continue
            if kind == "ability" and by_summon:
                continue
            required = entry["control_name"]
            if required and not self._controls_name(
                self.state.players[owner], str(required)
            ):
                continue
            return True
        return False

    def filter_target_refs(
        self,
        controller: int,
        refs: tuple[PermanentRef, ...],
        source: Permanent | Card | None,
    ) -> tuple[PermanentRef, ...]:
        """Apply unselectable restrictions and forced-target rules."""
        by_summon = isinstance(source, Card) and source.card_type == "Summon"
        allowed = tuple(
            ref
            for ref in refs
            if not self._target_is_unselectable(
                self.resolve_permanent(ref), by_summon, controller
            )
        )
        forced: list[PermanentRef] = []
        for ref in allowed:
            permanent = self.resolve_permanent(ref)
            owner = self._owner_index(permanent)
            if owner is None or owner == controller:
                continue
            if self._script_flag(permanent, "force_target"):
                forced.append(ref)
        return tuple(forced) if forced else allowed

    def register_break_watch(
        self,
        target: Permanent,
        controller: int,
        source: Permanent,
        card_code: str,
    ) -> None:
        self.delayed_break_watches = [
            watch
            for watch in self.delayed_break_watches
            if watch[0] == self.state.turn and watch[1] is not target
        ]
        self.delayed_break_watches.append(
            (self.state.turn, target, controller, source, card_code)
        )

    def _resolve_break_watches(self, event: CardLeftField) -> None:
        if event.zone != "break_zone":
            return
        matches = [
            watch
            for watch in self.delayed_break_watches
            if watch[0] == self.state.turn and watch[1] is event.source
        ]
        self.delayed_break_watches = [
            watch for watch in self.delayed_break_watches if watch not in matches
        ]
        for _turn, _target, controller, source, code in matches:
            script = self._script_for(source)
            if script is None:
                continue
            handler = script.handlers.get("delayed_break")
            if handler is not None:
                run_lua_effect(self, handler, controller, source, event)

    def _can_attack(self, permanent: Permanent) -> bool:
        if permanent.dull:
            return False
        attack_limit = (
            permanent.attack_limit if permanent.attack_limit is not None else 1
        )
        if (
            permanent.attacked_turn == self.state.turn
            and permanent.attacks_this_turn >= attack_limit
        ):
            return False
        if permanent.entered_turn == self.state.turn:
            return has_keyword(permanent, "Haste", self.state.turn, self)
        return True

    # ------------------------------------------------------------------
    # Cost payment
    # ------------------------------------------------------------------
    def _cp_from_payment(self, player: PlayerState, payment: Payment) -> list[str]:
        if len(payment.backup_elements) != len(payment.backups):
            raise IllegalAction("Declare the element produced by each Backup")
        if len(payment.discard_elements) != len(payment.discards):
            raise IllegalAction("Declare the element produced by each discarded card")
        cp: list[str] = []
        for index, element in zip(payment.backups, payment.backup_elements):
            if not self._backup_can_produce(player.backups[index], element):
                raise IllegalAction(f"Backup {index} cannot produce {element} CP")
            cp.append(element)
        for index, element in zip(payment.discards, payment.discard_elements):
            if element not in player.hand[index].elements:
                raise IllegalAction(f"Discard {index} cannot produce {element} CP")
            cp.extend([element] * self.rules.cp_per_discard)
        return cp

    def _backup_can_produce(self, backup: Permanent, element: str) -> bool:
        return element in backup.card.elements or self._script_flag(
            backup, "backup_any_element"
        )

    def _validate_payment(
        self, player: PlayerState, payment: Payment, hand_index: int | None = None
    ) -> None:
        if len(set(payment.backups)) != len(payment.backups):
            raise IllegalAction("Duplicate backup in payment")
        if len(set(payment.discards)) != len(payment.discards):
            raise IllegalAction("Duplicate discard in payment")
        if hand_index is not None and hand_index in payment.discards:
            raise IllegalAction("Cannot discard the card being played")
        if payment.special_discard is not None:
            if not 0 <= payment.special_discard < len(player.hand):
                raise IllegalAction("Special ability discard is not in hand")
            if payment.special_discard == hand_index:
                raise IllegalAction("Cannot discard the card being played")
            if payment.special_discard in payment.discards:
                raise IllegalAction("One card cannot pay both discard costs")
        if payment.sacrifice_backup is not None:
            if not 0 <= payment.sacrifice_backup < len(player.backups):
                raise IllegalAction("No Backup to sacrifice")
            if payment.sacrifice_backup in payment.backups:
                raise IllegalAction("A Backup cannot produce CP and be sacrificed")

        for index in payment.backups:
            if not 0 <= index < len(player.backups):
                raise IllegalAction(f"No backup at index {index}")
            if player.backups[index].dull:
                raise IllegalAction(f"Backup {index} is already dull")
        for index in payment.discards:
            if not 0 <= index < len(player.hand):
                raise IllegalAction(f"No card in hand at index {index}")
            if set(player.hand[index].elements) & LIGHT_DARK:
                raise IllegalAction("Light/Dark cards cannot be discarded for CP")
        if len(payment.backup_elements) != len(payment.backups):
            raise IllegalAction("Declare the element produced by each Backup")
        if len(payment.discard_elements) != len(payment.discards):
            raise IllegalAction("Declare the element produced by each discarded card")
        for index, element in zip(payment.backups, payment.backup_elements):
            if not self._backup_can_produce(player.backups[index], element):
                raise IllegalAction(f"Backup {index} cannot produce {element} CP")
        for index, element in zip(payment.discards, payment.discard_elements):
            if element not in player.hand[index].elements:
                raise IllegalAction(f"Discard {index} cannot produce {element} CP")

    @staticmethod
    def _covers_requirements(spent: Sequence[str], required: Sequence[str]) -> bool:
        available = Counter(spent)
        for element in required:
            if element == "any":
                if not any(available.values()):
                    return False
                chosen = next(key for key, count in available.items() if count)
                available[chosen] -= 1
            elif available[element] > 0:
                available[element] -= 1
            else:
                return False
        return True

    def _can_pay_spec(
        self, spec: PaymentSpec, payment: Payment, player_index: int | None = None
    ) -> bool:
        player = (
            self.active_player()
            if player_index is None
            else self.state.players[player_index]
        )
        try:
            self._validate_payment(player, payment, spec.excluded_hand)
        except IllegalAction:
            return False
        needs_special = (
            spec.special_discard_code is not None
            or spec.special_discard_name is not None
        )
        if needs_special != (payment.special_discard is not None):
            return False
        if payment.special_discard is not None:
            special_card = player.hand[payment.special_discard]
            if spec.special_discard_name is not None:
                if special_card.name != spec.special_discard_name:
                    return False
            elif special_card.code != spec.special_discard_code:
                return False
        if spec.excluded_backup in payment.backups:
            return False
        if spec.sacrifice_backup != (payment.sacrifice_backup is not None):
            return False
        if len(payment.spent_cp) != spec.required_total:
            return False
        if spec.required_total == 0:
            return not payment.backups and not payment.discards and not payment.spent_cp
        try:
            generated = self._cp_from_payment(player, payment)
        except IllegalAction:
            return False
        available = Counter(generated)
        spent = Counter(payment.spent_cp)
        if any(count > available[element] for element, count in spent.items()):
            return False
        return self._covers_requirements(payment.spent_cp, spec.required_elements)

    def can_pay(
        self, card: Card, payment: Payment, hand_index: int | None = None
    ) -> bool:
        return self._can_pay_spec(self.card_payment_spec(card, hand_index), payment)

    def can_pay_action(
        self,
        action: Action,
        payment: Payment,
        player_index: int | None = None,
    ) -> bool:
        if player_index is None:
            if isinstance(action, ActivateAbility):
                player_index = action.source.player
            else:
                player_index = self.state.turn_player
        return self._can_pay_spec(
            self.payment_spec_for_action(action), payment, player_index
        )

    def card_payment_spec(
        self, card: Card, hand_index: int | None = None
    ) -> PaymentSpec:
        required_total = 0 if card.cost == 0 else max(card.cost, len(card.elements))
        requirements = (
            ()
            if (
                required_total == 0
                or not self.rules.require_matching_element
                or _is_light_or_dark(card)
            )
            else card.elements
        )
        player = self.active_player()
        script = self._script_for(card)
        data = script.data if script is not None else None
        if data is not None:
            reduction = data["cost_reduction"]
            if reduction is not None:
                required_name = reduction["control_name"]
                if not required_name or self._controls_name(player, str(required_name)):
                    required_total = max(
                        0, required_total - int(reduction["amount"] or 0)
                    )
            per_category = data["cost_reduction_per_category"]
            if per_category is not None:
                category = str(per_category["category"])
                amount = int(per_category["amount"] or 1)
                reduction_count = sum(
                    category in forward.card.categories for forward in player.forwards
                )
                required_total = max(0, required_total - amount * reduction_count)
        required_total = self._summon_cost_reduction(player, card, required_total)
        return PaymentSpec(required_total, requirements, excluded_hand=hand_index)

    def _summon_cost_reduction(
        self, player: PlayerState, card: Card, required_total: int
    ) -> int:
        if card.card_type != "Summon" or required_total <= 0:
            return required_total
        for permanent in self._all_permanents(player):
            script = self._script_for(permanent)
            if script is None or script.data is None:
                continue
            reduction = script.data["summon_cost_reduction"]
            if reduction is None:
                continue
            element = reduction["element"]
            if element and str(element) not in card.elements:
                continue
            amount = int(reduction["amount"] or 0)
            floor = int(reduction["floor"] or 0)
            required_total = max(floor, required_total - amount)
        return required_total

    @staticmethod
    def _controls_name(player: PlayerState, name: str) -> bool:
        wanted = name.lower()
        return any(
            wanted in {part.strip().lower() for part in permanent.card.name.split("/")}
            for permanent in (*player.forwards, *player.backups, *player.monsters)
        )

    def _pay(self, player: PlayerState, payment: Payment) -> None:
        for index in payment.backups:
            player.backups[index].dull = True

    def payment_options_for_spec(
        self,
        spec: PaymentSpec,
        *,
        include_extra_sources: bool = False,
        limit: int | None = None,
        player_index: int | None = None,
    ) -> list[Payment]:
        """Enumerate legal declared payments for agents and headless callers.

        Interactive callers can instead collect sources and spent CP separately,
        allowing deliberate over-generation. The default list keeps generated CP
        close to the exact cost to avoid noisy agent action spaces.
        """
        player = (
            self.active_player()
            if player_index is None
            else self.state.players[player_index]
        )
        backups = [
            index
            for index, source in enumerate(player.backups)
            if not source.dull and index != spec.excluded_backup
        ]
        discards = [
            index
            for index, card in enumerate(player.hand)
            if index != spec.excluded_hand and not set(card.elements) & LIGHT_DARK
        ]
        special_indices = (
            [
                index
                for index, card in enumerate(player.hand)
                if (
                    card.name == spec.special_discard_name
                    if spec.special_discard_name is not None
                    else card.code == spec.special_discard_code
                )
                and index != spec.excluded_hand
            ]
            if spec.special_discard_code is not None
            or spec.special_discard_name is not None
            else [None]
        )
        sacrifice_indices = (
            list(range(len(player.backups))) if spec.sacrifice_backup else [None]
        )
        options: list[Payment] = []
        for backup_count in range(len(backups) + 1):
            for backup_indices in itertools.combinations(backups, backup_count):
                backup_elements_options = itertools.product(
                    *(
                        ("Fire", "Ice", "Wind", "Earth", "Lightning", "Water")
                        if self._script_flag(
                            player.backups[index], "backup_any_element"
                        )
                        else player.backups[index].card.elements
                        for index in backup_indices
                    )
                )
                for backup_elements in backup_elements_options:
                    for discard_count in range(len(discards) + 1):
                        for discard_indices in itertools.combinations(
                            discards, discard_count
                        ):
                            for discard_elements in itertools.product(
                                *(
                                    player.hand[index].elements
                                    for index in discard_indices
                                )
                            ):
                                generated = list(backup_elements)
                                for element in discard_elements:
                                    generated.extend(
                                        [element] * self.rules.cp_per_discard
                                    )
                                if len(generated) < spec.required_total:
                                    continue
                                if (
                                    not include_extra_sources
                                    and len(generated) > spec.required_total + 1
                                ):
                                    continue
                                spent_options = {
                                    tuple(
                                        sorted(generated[token] for token in token_ids)
                                    )
                                    for token_ids in itertools.combinations(
                                        range(len(generated)), spec.required_total
                                    )
                                }
                                for spent_cp in spent_options:
                                    if not self._covers_requirements(
                                        spent_cp, spec.required_elements
                                    ):
                                        continue
                                    for special_discard in special_indices:
                                        if (
                                            special_discard is not None
                                            and special_discard in discard_indices
                                        ):
                                            continue
                                        for sacrifice_backup in sacrifice_indices:
                                            if sacrifice_backup in backup_indices:
                                                continue
                                            payment = Payment(
                                                backups=backup_indices,
                                                discards=discard_indices,
                                                backup_elements=tuple(backup_elements),
                                                discard_elements=tuple(
                                                    discard_elements
                                                ),
                                                spent_cp=spent_cp,
                                                special_discard=special_discard,
                                                sacrifice_backup=sacrifice_backup,
                                            )
                                            if self._can_pay_spec(
                                                spec, payment, player_index
                                            ):
                                                if payment not in options:
                                                    options.append(payment)
                                                    if (
                                                        limit is not None
                                                        and len(options) >= limit
                                                    ):
                                                        return options
        return options

    def payment_options(self, hand_index: int) -> list[Payment]:
        """List declared payments for a card in hand (for non-interactive agents)."""
        card = self.active_player().hand[hand_index]
        return self.payment_options_for_spec(
            self.card_payment_spec(card, hand_index), limit=256
        )

    def payment_spec_for_action(self, action: Action) -> PaymentSpec:
        if isinstance(action, PlayCard):
            card = self.active_player().hand[action.hand_index]
            return self.card_payment_spec(card, action.hand_index)
        if isinstance(action, ActivateAbility):
            definition = ACTIVATED_ABILITIES.get(action.ability_id)
            registry = _lua_registry()
            lua_ability = (
                registry.activated_by_id(action.ability_id)
                if registry is not None
                else None
            )
            if definition is None and lua_ability is None:
                raise IllegalAction(f"Unknown activated ability: {action.ability_id}")
            source = self.resolve_permanent(action.source)
            cp_cost = (
                definition.cp_cost if definition is not None else lua_ability.cp_cost
            )
            special = bool(lua_ability and lua_ability.special_discard)
            excluded_backup = (
                action.source.index if action.source.zone == "backups" else None
            )
            return PaymentSpec(
                len(cp_cost),
                tuple(cp_cost),
                excluded_backup=excluded_backup,
                special_discard_name=source.card.name if special else None,
                sacrifice_backup=bool(lua_ability and lua_ability.sacrifice_backup),
            )
        return PaymentSpec(0)

    def payment_options_for_action(
        self, action: Action, player_index: int | None = None
    ) -> list[Payment]:
        return self.payment_options_for_spec(
            self.payment_spec_for_action(action),
            limit=256,
            player_index=player_index,
        )

    def ability_payments(
        self,
        cp_cost: Sequence[str],
        excluded_backup: int | None = None,
        special_discard_code: str | None = None,
        special_discard_name: str | None = None,
        sacrifice_backup: bool = False,
        player_index: int | None = None,
    ) -> list[Payment]:
        """Enumerate valid payments for a CP or same-name discard ability cost."""
        spec = PaymentSpec(
            len(cp_cost),
            tuple(cp_cost),
            excluded_backup=excluded_backup,
            special_discard_code=special_discard_code,
            special_discard_name=special_discard_name,
            sacrifice_backup=sacrifice_backup,
        )
        return self.payment_options_for_spec(spec, limit=256, player_index=player_index)

    def can_pay_ability(
        self,
        cp_cost: Sequence[str],
        payment: Payment,
        excluded_backup: int | None = None,
        special_discard_code: str | None = None,
        special_discard_name: str | None = None,
        sacrifice_backup: bool = False,
        player_index: int | None = None,
    ) -> bool:
        return self._can_pay_spec(
            PaymentSpec(
                len(cp_cost),
                tuple(cp_cost),
                excluded_backup=excluded_backup,
                special_discard_code=special_discard_code,
                special_discard_name=special_discard_name,
                sacrifice_backup=sacrifice_backup,
            ),
            payment,
            player_index,
        )

    def pay_ability(self, payment: Payment, player_index: int | None = None) -> None:
        """Apply the already validated CP and non-CP ability costs."""
        player = (
            self.active_player()
            if player_index is None
            else self.state.players[player_index]
        )
        for index in payment.backups:
            player.backups[index].dull = True
        indices = set(payment.discards)
        if payment.special_discard is not None:
            indices.add(payment.special_discard)
        for index in sorted(indices, reverse=True):
            card = player.hand.pop(index)
            player.break_zone.append(card)
            self.state.record(f"{card.code} is discarded to pay an ability cost")
        if payment.sacrifice_backup is not None:
            backup = player.backups.pop(payment.sacrifice_backup)
            player.break_zone.append(backup.card)
            self.state.record(
                f"{backup.card.code} is put in the Break Zone to pay an ability cost"
            )
            self._queue_leave_field(
                player, backup, "break_zone", False, was_backup=True
            )

    def resolve_permanent(self, reference: PermanentRef) -> Permanent:
        """Resolve a field reference produced by the ability action API."""
        try:
            player = self.state.players[reference.player]
            zone = getattr(player, reference.zone)
            return zone[reference.index]
        except (AttributeError, IndexError) as error:
            raise IllegalAction(
                "Ability source or target is no longer on the field"
            ) from error

    # ------------------------------------------------------------------
    # Legal actions
    # ------------------------------------------------------------------
    def legal_actions(self) -> list[GameAction]:
        if self.over:
            return []

        player = self.active_player()
        state = self.state

        if state.phase in (Phase.MAIN_1, Phase.MAIN_2):
            actions: list[GameAction] = []
            for index in range(len(player.hand)):
                card = player.hand[index]
                # CR 7.7.3/12.4.6: cannot deploy a duplicate non-generic name
                if self._duplicate_name_blocked(
                    player, card
                ) or not self._light_dark_play_allowed(player, card):
                    continue
                if (
                    self.rules.enforce_field_limits
                    and card.card_type == "Backup"
                    and len(player.backups) >= self.rules.max_backups
                ):
                    # CR 7.7.4 + official FAQ: normal Backup play cannot place
                    # a sixth Backup when five are already controlled. The
                    # controller must first reduce Backups. Effects/simultaneous
                    # placement still reach _enforce_field_limits (12.4.8).
                    continue
                spec = self.card_payment_spec(card, index)
                if self.payment_options_for_spec(spec, limit=1):
                    actions.append(PlayCard(index))
            if state.phase is Phase.MAIN_1:
                actions.extend(self._attack_actions())
                actions.extend(self._party_attack_actions())
            actions.extend(activated_actions(self))
            actions.append(EndTurn())
            return actions

        if state.phase is Phase.ATTACK and state.step is None:
            return [
                *self._attack_actions(),
                *self._party_attack_actions(),
                *activated_actions(self),
                Pass(),
            ]

        if state.step is Step.ATTACK_RESPONSE:
            return [
                *activated_actions(
                    self, self.state.turn_player, window="attack_declaration"
                ),
                Pass(),
            ]

        if state.step is Step.BLOCKER_DECLARATION:
            attacker = state.attacker
            if attacker is None:
                return [Pass()]
            actions = [
                Block(index)
                for index, forward in enumerate(self.opponent().forwards)
                if self._is_block_legal(attacker, forward)
            ]
            forced = [
                Block(index)
                for index, forward in enumerate(self.opponent().forwards)
                if forward.must_block_attacker is attacker
                and self._is_block_legal(attacker, forward)
            ]
            if forced:
                return forced
            defender = 1 - self.state.turn_player
            window_actions = activated_actions(
                self, defender, window="blocker_declaration"
            )
            actions.extend(window_actions)
            actions.append(Pass())
            return actions

        if state.step is Step.BLOCK_RESPONSE:
            controller = (
                state.block_response_player
                if state.block_response_player is not None
                else self.state.turn_player
            )
            return [
                *activated_actions(self, controller, window="block_response"),
                Pass(),
            ]

        return []

    def _attack_actions(self) -> list[Attack]:
        return [
            Attack(index)
            for index, forward in enumerate(self.active_player().forwards)
            if forward.is_forward and self._can_attack(forward)
        ]

    def _party_element_requirement_met(self, party: Sequence[Permanent]) -> bool:
        """CR 10.1.2.1 / 15.1.1.9.2, with printed any-Element exceptions."""
        if len(party) < 2:
            return True
        if self._field_script_flag(
            "party_any_element", controller=self.state.turn_player
        ):
            return True
        if any(self._script_flag(member, "party_any_element") for member in party):
            return True

        controlled = list(self.active_player().forwards)
        source_members = [*controlled, *party]
        if any(_printed_party_any_element(member) for member in source_members):
            return True

        restricted_scopes = [
            scope
            for member in source_members
            if (scope := _printed_party_restricted_any_element(member)) is not None
        ]
        for kind, value in restricted_scopes:
            if all(
                _member_matches_party_scope(member, kind, value) for member in party
            ):
                return True

        element_sets = [set(self.elements_of(member)) for member in party]
        shared_elements = element_sets[0].intersection(*element_sets[1:])
        return bool(shared_elements)

    def _attack_phase_start_can_change_elements(
        self, party: Sequence[Permanent]
    ) -> bool:
        if self.state.phase is Phase.ATTACK:
            return False
        source_members = [*self.active_player().forwards, *party]
        for member in source_members:
            if member.abilities_suppressed_turn == self.state.turn:
                continue
            script = self._script_for(member)
            if script is not None and script.handlers.get("attack_phase_start"):
                return True
        return False

    def _party_may_match_after_attack_phase_start(
        self, party: Sequence[Permanent]
    ) -> bool:
        if self._party_element_requirement_met(party):
            return True
        if (
            self.state.phase is Phase.ATTACK
            or not self._attack_phase_start_can_change_elements(party)
        ):
            return False

        # Shipped Mime (1-173C) names an Element at Attack Phase start.
        source_members = [*self.active_player().forwards, *party]
        mime = next(
            (member for member in source_members if member.card.code == "1-173C"),
            None,
        )
        if mime is None:
            return False
        candidates = ["Fire", "Ice", "Wind", "Earth", "Lightning", "Water"]
        selector = getattr(self, "element_selector", None)
        chosen = (
            selector(self, self.state.turn_player, mime, candidates)
            if selector is not None
            else candidates[0]
        )
        if chosen not in candidates:
            chosen = candidates[0]

        named_element = mime.named_element
        named_element_turn = mime.named_element_turn
        mime.named_element = chosen
        mime.named_element_turn = self.state.turn
        try:
            return self._party_element_requirement_met(party)
        finally:
            mime.named_element = named_element
            mime.named_element_turn = named_element_turn

    def _party_attack_actions(self) -> list[PartyAttack]:
        """Every party (2+ eligible Forwards) the turn player may declare."""
        eligible = [
            index
            for index, forward in enumerate(self.active_player().forwards)
            if forward.is_forward and self._can_attack(forward)
        ]
        actions: list[PartyAttack] = []
        forwards = self.active_player().forwards
        for size in range(2, len(eligible) + 1):
            for combination in itertools.combinations(eligible, size):
                party = [forwards[index] for index in combination]
                if self._party_may_match_after_attack_phase_start(party):
                    actions.append(PartyAttack(combination))
        return actions

    # ------------------------------------------------------------------
    # Applying actions
    # ------------------------------------------------------------------
    def apply(self, action: GameAction, player_index: int | None = None) -> None:
        if self.over:
            raise IllegalAction("The game is over")
        if player_index is not None and player_index != self.decision_player:
            raise IllegalAction("Action submitted by the wrong player")

        legal_actions = self.legal_actions()
        if isinstance(action, PlayCard):
            legal = any(
                isinstance(candidate, PlayCard)
                and candidate.hand_index == action.hand_index
                for candidate in legal_actions
            )
            if legal and action.payment is None:
                raise IllegalAction("Payment must be selected before playing the card")
        elif isinstance(action, ActivateAbility):
            legal = any(
                isinstance(candidate, ActivateAbility)
                and candidate.ability_id == action.ability_id
                and candidate.source == action.source
                and candidate.target == action.target
                for candidate in legal_actions
            )
            if legal and not action.payment:
                spec = self.payment_spec_for_action(action)
                if (
                    spec.required_total
                    or spec.special_discard_code
                    or spec.special_discard_name
                    or spec.sacrifice_backup
                ):
                    raise IllegalAction("Payment must be selected before activating")
        elif isinstance(action, PartyAttack):
            # `_declare_party_attack` performs full legality checks after
            # Attack Phase start triggers (e.g. Mime naming an Element).
            legal = True
        else:
            legal = action in legal_actions
        if not legal:
            raise IllegalAction(f"Illegal action: {action!r}")

        match action:
            case PlayCard():
                self._play_card(action)
            case Attack():
                self._declare_attack(action)
            case PartyAttack():
                self._declare_party_attack(action)
            case Block():
                self._declare_block(action)
            case Pass():
                self._pass()
            case EndTurn():
                self._end_turn()
            case ActivateAbility():
                resolve_activation(self, action)
            case _:
                raise IllegalAction(f"Unknown action: {action!r}")

        self._apply_rule_processes()

    def _play_card(self, action: PlayCard) -> None:
        player = self.active_player()
        if action.payment is None:
            raise IllegalAction("Payment must be selected before playing the card")
        card = player.hand[action.hand_index]
        if not self.can_pay(card, action.payment, action.hand_index):
            raise IllegalAction(f"Cannot pay for {card.code}")

        self._pay(player, action.payment)
        discarded_cards = [player.hand[index] for index in action.payment.discards]
        for index in sorted(
            {action.hand_index, *action.payment.discards}, reverse=True
        ):
            player.hand.pop(index)
        player.break_zone.extend(discarded_cards)

        self.state.record(f"{player.name} plays {card.code} {card.name}")

        if card.card_type == "Summon":
            self._resolve_summon(player, card)
            return

        permanent = Permanent(
            card,
            dull=card.card_type == "Backup"
            or (
                card.card_type == "Forward"
                and not self._script_flag(card, "enters_undulled")
                and self._field_script_flag("entry_dulls_other_forwards")
            ),
            entered_turn=self.state.turn,
        )
        if card.card_type == "Forward":
            player.forwards.append(permanent)
        elif card.card_type == "Backup":
            player.backups.append(permanent)
        elif card.card_type == "Monster":
            player.monsters.append(permanent)

        self._enforce_field_limits(player)
        if self._script_flag(card, "entry_dulls_other_forwards"):
            for field_player in self.state.players:
                for forward in field_player.forwards:
                    if forward is not permanent:
                        forward.dull = True
        if permanent in self._all_permanents(player):
            self.ability_resolver.collect(
                self, CardEnteredField(self.state.turn_player, permanent)
            )
            self.ability_resolver.resolve_all(self)

    def deploy_card(
        self,
        player: PlayerState,
        card: Card,
        *,
        dull: bool = False,
        suppress_auto: bool = False,
    ) -> Permanent:
        """Put a card onto the field without paying its cost.

        Used by effects that search and play a card. Entry triggers still run
        unless ``suppress_auto`` is set (Golbez's played Forwards).
        """
        permanent = Permanent(
            card,
            dull=dull
            or card.card_type == "Backup"
            or (
                card.card_type == "Forward"
                and not self._script_flag(card, "enters_undulled")
                and self._field_script_flag("entry_dulls_other_forwards")
            ),
            entered_turn=self.state.turn,
        )
        permanent.auto_abilities_suppressed = bool(suppress_auto)
        if card.card_type == "Forward":
            player.forwards.append(permanent)
        elif card.card_type == "Backup":
            player.backups.append(permanent)
        elif card.card_type == "Monster":
            player.monsters.append(permanent)
        self._enforce_field_limits(player)
        if self._script_flag(card, "entry_dulls_other_forwards"):
            for field_player in self.state.players:
                for forward in field_player.forwards:
                    if forward is not permanent:
                        forward.dull = True
        self.state.record(f"{card.code} is put onto the field")
        if permanent in self._all_permanents(player):
            self.ability_resolver.collect(
                self, CardEnteredField(self.state.turn_player, permanent)
            )
            self.ability_resolver.resolve_all(self)
        return permanent

    def _resolve_summon(self, player: PlayerState, card: Card) -> None:
        """Run a Summon's Lua effect, then put it in its owner's Break Zone.

        There is no priority window or stack response yet; the effect resolves
        immediately.
        """
        try:
            from .scripting import get_registry
        except ImportError:
            handler = None
        else:
            handler = get_registry().handler(card.code, "play")

        self.ability_resolver.collect(self, SummonCast(self.state.turn_player, card))
        self.ability_resolver.resolve_all(self)
        if handler is not None:
            run_lua_effect(self, handler, self.state.turn_player, card)
        player.break_zone.append(card)

    def _declare_attack(self, action: Attack) -> None:
        player = self.active_player()
        self._begin_attack_phase()
        forward = player.forwards[action.forward_index]

        if forward.attacked_turn != self.state.turn:
            forward.attacks_this_turn = 0
        forward.attacked_turn = self.state.turn
        forward.attacks_this_turn += 1
        if not has_keyword(forward, "Brave", self.state.turn, self):
            forward.dull = True
        self.state.attacker = forward
        self.state.record(f"{player.name} attacks with {forward.card.code}")
        self.ability_resolver.collect(
            self, CardAttacked(self.state.turn_player, forward)
        )
        self.ability_resolver.resolve_all(self)
        self._offer_attack_response()

    def _begin_attack_phase(self) -> None:
        """Enter the Attack Phase and fire its start triggers once (CR 9.4.1)."""
        if self.state.phase is Phase.ATTACK:
            return
        from .abilities import AttackPhaseStart

        self.state.phase = Phase.ATTACK
        self.ability_resolver.collect(self, AttackPhaseStart(self.state.turn_player))
        self.ability_resolver.resolve_all(self)

    def _declare_party_attack(self, action: PartyAttack) -> None:
        player = self.active_player()
        indices = tuple(action.forward_indices)
        if len(indices) < 2 or len(set(indices)) != len(indices):
            raise IllegalAction("A party attack needs two or more distinct Forwards")
        if any(
            not 0 <= index < len(player.forwards)
            or not player.forwards[index].is_forward
            or not self._can_attack(player.forwards[index])
            for index in indices
        ):
            raise IllegalAction("Every party member must be able to attack")

        party = [player.forwards[index] for index in indices]
        if not self._party_element_requirement_met(party):
            if not self._attack_phase_start_can_change_elements(party):
                raise IllegalAction(
                    "Party members must share the same Element "
                    "unless printed rules permit otherwise"
                )
        self._begin_attack_phase()
        if not self._party_element_requirement_met(party):
            raise IllegalAction(
                "Party members must share the same Element "
                "unless printed rules permit otherwise"
            )

        for member in party:
            if member.attacked_turn != self.state.turn:
                member.attacks_this_turn = 0
            member.attacked_turn = self.state.turn
            member.attacks_this_turn += 1
            if not has_keyword(member, "Brave", self.state.turn, self):
                member.dull = True
        self.state.attacker = party[0]
        self.state.party = party
        codes = ", ".join(member.card.code for member in party)
        self.state.record(f"{player.name} attacks with a party of {codes}")
        for member in party:
            self.ability_resolver.collect(
                self, CardAttacked(self.state.turn_player, member, party=True)
            )
        self.ability_resolver.resolve_all(self)
        self._offer_attack_response()

    def _offer_attack_response(self) -> None:
        """Enter the attacker's attack window when they have an ability there."""
        self.state.step = Step.BLOCKER_DECLARATION
        if activated_actions(self, self.state.turn_player, window="attack_declaration"):
            self.state.step = Step.ATTACK_RESPONSE

    def _declare_block(self, action: Block) -> None:
        attacker = self.state.attacker
        if attacker is None:
            raise IllegalAction("There is no attacking Forward to block")
        defender = self.opponent()
        blocker = defender.forwards[action.forward_index]
        if not self._is_block_legal(attacker, blocker):
            raise IllegalAction("Forward is not a legal blocker")

        self.state.blocker = blocker
        attacking = self._attacking_members()
        if len(attacking) == 1:
            blocked_label = _forward_label(attacking[0])
        elif attacking:
            blocked_label = "party attack by " + ", ".join(
                _forward_label(member) for member in attacking
            )
        else:
            blocked_label = "attacking Forward"
        self.state.record(f"{_forward_label(blocker)} blocks {blocked_label}")
        from .abilities import CardBlocked

        self.ability_resolver.collect(
            self, CardBlocked(1 - self.state.turn_player, blocker, attacker)
        )
        self.ability_resolver.resolve_all(self)

        first = self.state.turn_player
        second = 1 - self.state.turn_player
        available = [
            seat
            for seat in (first, second)
            if activated_actions(self, seat, window="block_response")
        ]
        if available:
            self.state.step = Step.BLOCK_RESPONSE
            self.state.block_response_passed = set()
            self.state.block_response_player = available[0]
        else:
            self._resolve_combat()

    def _pass(self) -> None:
        state = self.state
        if state.step is Step.ATTACK_RESPONSE:
            state.step = Step.BLOCKER_DECLARATION
        elif state.step is Step.BLOCKER_DECLARATION:
            self._resolve_unblocked()
        elif state.step is Step.BLOCK_RESPONSE:
            current = (
                state.block_response_player
                if state.block_response_player is not None
                else state.turn_player
            )
            state.block_response_passed.add(current)
            other = 1 - current
            if other not in state.block_response_passed and activated_actions(
                self, other, window="block_response"
            ):
                state.block_response_player = other
            else:
                self._resolve_combat()
        elif state.phase is Phase.ATTACK and state.step is None:
            state.phase = Phase.MAIN_2
            self.state.record("Attack phase ends")
        else:
            raise IllegalAction("Nothing to pass")

    def _end_turn(self) -> None:
        state = self.state
        player = self.active_player()

        # End phase: discard down to the hand limit, then remove damage from
        # all field cards (9.5.1). The controller chooses discards; this basic
        # engine discards the last cards in hand.
        while len(player.hand) > self.rules.hand_limit:
            player.hand.pop()
        for game_player in state.players:
            self._revert_end_of_turn_forwards(game_player)
            for permanent in self._all_permanents(game_player):
                permanent.damage = 0
                permanent.power_bonus = 0
                if permanent.attack_limit and permanent.attack_limit > 1:
                    permanent.attack_limit = 1
                permanent.must_block_attacker = None
                if permanent.power_override_until == state.turn:
                    permanent.power_override = None
                    permanent.power_override_until = None
                if permanent.named_element_turn == state.turn:
                    permanent.named_element = None
                    permanent.named_element_turn = None
                permanent.abilities_used_turn = None
                if permanent.abilities_suppressed_turn == state.turn:
                    permanent.abilities_suppressed_turn = None
                permanent.once_per_turn_used.clear()
                permanent.temporary_keywords = {
                    keyword: expires
                    for keyword, expires in permanent.temporary_keywords.items()
                    if expires > state.turn or expires == NO_EXPIRY
                }
        self.delayed_break_watches = [
            watch for watch in self.delayed_break_watches if watch[0] > state.turn
        ]

        state.phase = Phase.END
        if state.turn >= self.rules.max_turns:
            state.draw = True
            state.record("Turn limit reached")
            return
        state.turn_player = 1 - state.turn_player
        state.turn += 1
        self._start_turn()

    def _start_turn(self, first: bool = False) -> None:
        state = self.state
        player = self.active_player()

        state.phase = Phase.ACTIVE
        for permanent in self._all_permanents(player):
            if permanent.frozen:
                permanent.frozen = False
            else:
                permanent.dull = False

        state.phase = Phase.DRAW
        draw_amount = 2
        if first and self.rules.first_player_draws_one:
            draw_amount = 1
        for _ in range(draw_amount):
            if not player.deck:
                self._lose(state.turn_player)
                return
            player.draw()

        state.phase = Phase.MAIN_1
        state.step = None
        state.attacker = None
        state.blocker = None
        state.party = []
        state.block_response_player = None
        state.block_response_passed = set()
        state.record(f"Turn for {player.name}")

    # ------------------------------------------------------------------
    # Field limits
    # ------------------------------------------------------------------
    def _break(self, player: PlayerState, permanent: Permanent) -> None:
        if permanent.cannot_break_turn == self.state.turn:
            return
        was_backup = permanent in player.backups
        was_monster = permanent in player.monsters
        was_forward = permanent in player.forwards
        for permanents in (player.forwards, player.backups, player.monsters):
            for index, candidate in enumerate(permanents):
                if candidate is permanent:
                    permanents.pop(index)
                    break
        player.break_zone.append(permanent.card)
        self.state.record(f"{permanent.card.code} breaks")
        self._queue_leave_field(
            player,
            permanent,
            "break_zone",
            True,
            was_backup=was_backup,
            was_monster=was_monster,
            was_forward=was_forward,
        )

    def _queue_leave_field(
        self,
        player: PlayerState,
        permanent: Permanent,
        zone: str,
        broken: bool,
        was_backup: bool = False,
        was_monster: bool = False,
        was_forward: bool = False,
    ) -> None:
        """Emit CardLeftField after a permanent has left the field."""
        if zone == "break_zone" and permanent.card.card_type != "Summon":
            try:
                from .scripting import get_registry
            except ImportError:
                pass
            else:
                registry = get_registry()
                # "If a Character is put from the field into the Break Zone, you
                # may remove it from the game instead" is global: the source can
                # belong to either player, and that source's controller chooses.
                for source_player in self.state.players:
                    applies = any(
                        (script := registry.get(source.card.code)) is not None
                        and script.replace_break_zone_with_removal
                        for source in (
                            *source_player.forwards,
                            *source_player.backups,
                            *source_player.monsters,
                        )
                    )
                    if applies and self.optional_selector(
                        self, self.state.players.index(source_player), permanent
                    ):
                        player.break_zone.remove(permanent.card)
                        player.removed_from_game.append(permanent.card)
                        zone = "removed_from_game"
                        break
        try:
            from .abilities import CardLeftField
        except ImportError:
            return
        player_index = self.state.players.index(player)
        event = CardLeftField(
            player_index,
            permanent,
            permanent.card,
            zone=zone,
            broken=broken,
            was_backup=was_backup,
            was_monster=was_monster,
            was_forward=was_forward,
        )
        self.ability_resolver.collect(self, event)
        self.ability_resolver.resolve_all(self)
        self._resolve_break_watches(event)

    def break_permanent(self, player: PlayerState, permanent: Permanent) -> None:
        """Break a field permanent (public helper for card scripts)."""
        self._break(player, permanent)

    def _deal_forward_damage(
        self, permanent: Permanent, amount: int, source: str
    ) -> int:
        """Deal + log damage received by a Forward, including prevented attempts."""
        requested = int(amount)
        applied = self.deal_damage(permanent, requested)
        if permanent.is_forward:
            source_label = source or "unknown source"
            target_label = _forward_label(permanent)
            self.state.record(
                f"{target_label} takes {applied} damage from {source_label}"
                f" [{requested} requested; {applied} applied]"
            )
        return applied

    def deal_damage(self, permanent: Permanent, amount: int) -> int:
        """Deal effect damage after applying the per-turn prevention shield."""
        if amount <= 0:
            return 0
        if permanent.next_damage_zero_turn == self.state.turn:
            permanent.next_damage_zero_turn = None
            return 0
        # Knight (1-165C/1-166C): damage to another Forward forming a party
        # with Knight becomes 0 instead (CR 10.1.4.2.1 replacement effect).
        if (
            self.state.party
            and any(member is permanent for member in self.state.party)
            and any(
                other is not permanent and self._script_flag(other, "party_damage_zero")
                for other in self.state.party
            )
        ):
            return 0
        owner_index = self._owner_index(permanent)
        if (
            owner_index is not None
            and permanent in self.state.players[owner_index].forwards
            and self._field_script_flag(
                "prevent_damage_below_power", controller=owner_index
            )
            and amount < self.power_of(permanent)
        ):
            return 0
        permanent.damage += amount
        return amount

    def become_forward(
        self,
        permanent: Permanent,
        power: int | None = None,
        expire_end_of_turn: bool = False,
    ) -> None:
        """Turn a field permanent into a Forward (printed power if not given).

        The permanent keeps its identity, controller and dull state; if it was
        not already a Forward it is appended to its owner's Forward row. Name
        and one-Light/Dark limits are re-checked afterwards. By default the
        conversion lasts; `expire_end_of_turn=True` reverts at end of turn.
        """
        for player in self.state.players:
            for permanents in (player.forwards, player.backups, player.monsters):
                for index, candidate in enumerate(permanents):
                    if candidate is not permanent:
                        continue
                    if permanent.is_forward:
                        pass
                    else:
                        permanents.pop(index)
                        player.forwards.append(permanent)
                    permanent.power_bonus = 0
                    if power is not None:
                        permanent.power_bonus = int(power) - permanent.card.power
                    permanent.temporary_forward = True
                    permanent.forward_expires_end_of_turn = expire_end_of_turn
                    if permanent.card.card_type != "Forward":
                        permanent.forward_restore_zone = permanents
                    else:
                        permanent.forward_restore_zone = None
                    self.state.record(f"{permanent.card.code} becomes a Forward")
                    self._apply_rule_processes()
                    self._enforce_field_limits(player)
                    return

    def _duplicate_name_blocked(self, player: PlayerState, card: Card) -> bool:
        """CR 7.7.3/12.4.6: a non-generic CHARACTER name can't repeat.

        One non-generic Character (Forward/Backup/Monster) per name; generic
        exempt. **Summons are not Characters** (5.2.3.1.1) and aren't on the
        field, so a Summon doesn't count toward the limit nor is a Summon
        blocked by a same-name Character. e.g. Bahamut Forward + Bahamut
        Summon can coexist. (Pending Game Research verification.)
        """
        if not self.rules.enforce_field_limits or card.generic:
            return False
        if card.card_type == "Summon":
            return False
        return any(
            permanent.card.name == card.name and permanent.card.card_type != "Summon"
            for permanent in self._all_permanents(player)
        )

    def _light_dark_play_allowed(self, player: PlayerState, card: Card) -> bool:
        element = next((value for value in card.elements if value in LIGHT_DARK), None)
        if element is None or self._script_flag(card, "light_dark_exempt"):
            return True
        if any(
            self._script_flag(permanent, "light_dark_limit_exception")
            and element in permanent.card.elements
            for permanent in self._all_permanents(player)
        ):
            return True
        return not any(
            element in permanent.card.elements
            for permanent in self._all_permanents(player)
        )

    def _enforce_field_limits(self, player: PlayerState) -> None:
        if not self.rules.enforce_field_limits:
            return

        while len(player.backups) > self.rules.max_backups:
            player_index = next(
                index
                for index, candidate in enumerate(self.state.players)
                if candidate is player
            )
            breakable = [
                permanent
                for permanent in player.backups
                if permanent.cannot_break_turn != self.state.turn
            ]
            if not breakable:
                # No legal Backup can reduce the excess. Never spin forever;
                # callers/printed effects must respect their cannot-break
                # restrictions. The normal max-Backup case always has choices.
                break

            chosen = self.backup_overflow_selector(self, player_index, tuple(breakable))
            if chosen is None:
                chosen = breakable[0]
            if not any(chosen is candidate for candidate in breakable):
                raise IllegalAction(
                    "Backup overflow selection must choose an offered Backup "
                    "that is not protected from breaking"
                )
            self._break(player, chosen)

        all_permanents = [
            *player.forwards,
            *player.backups,
            *player.monsters,
        ]
        by_name: dict[str, list[Permanent]] = {}
        for permanent in all_permanents:
            if permanent.card.card_type == "Summon":
                continue  # Summons aren't Characters on the field (5.2.3.1.1)
            by_name.setdefault(permanent.card.name, []).append(permanent)
        for group in by_name.values():
            # Cards with the generic icon have no one-per-name limit (7.7.3.1).
            non_generic = [
                permanent for permanent in group if not permanent.card.generic
            ]
            if len(non_generic) > 1:
                for permanent in non_generic:
                    self._break(player, permanent)

        light_dark = [
            permanent
            for permanent in self._all_permanents(player)
            if set(permanent.card.elements) & LIGHT_DARK
            and not (self._script_flag(permanent, "light_dark_limit_exception"))
        ]
        if len(light_dark) > 1:
            for permanent in light_dark:
                self._break(player, permanent)

    # ------------------------------------------------------------------
    # Combat and damage
    # ------------------------------------------------------------------
    def _attacking_members(self) -> list[Permanent]:
        party = [member for member in self.state.party if self._is_on_field(member)]
        if party:
            return party
        attacker = self.state.attacker
        if attacker is not None and self._is_on_field(attacker):
            return [attacker]
        return []

    def _resolve_combat(self) -> None:
        blocker = self.state.blocker
        members = self._attacking_members()
        if not members:
            self._clear_combat()
            return
        if blocker is None or not self._is_on_field(blocker):
            self._resolve_unblocked()
            return

        atk_first = all(
            has_keyword(member, "First Strike", self.state.turn, self)
            for member in members
        )
        blk_first = has_keyword(blocker, "First Strike", self.state.turn, self)

        def attack_damage_details() -> list[tuple[Permanent, int]]:
            living = [
                member
                for member in members
                if self._is_on_field(member) and not self.is_broken(member)
            ]
            return [(member, self.power_of(member)) for member in living]

        def attack_damage() -> int:
            return sum(amount for _member, amount in attack_damage_details())

        def attack_damage_source() -> str:
            details = attack_damage_details()
            if not details:
                return "no remaining attacking Forward"
            if len(details) == 1:
                return _forward_label(details[0][0])
            contributions = ", ".join(
                f"{_forward_label(member)} ({amount} power)"
                for member, amount in details
            )
            return f"party attack by {contributions}"

        def blocker_target() -> Permanent | None:
            living = [
                member
                for member in members
                if self._is_on_field(member) and not self.is_broken(member)
            ]
            return living[0] if living else None

        def blocker_hits() -> None:
            target = blocker_target()
            if target is None or not self._is_on_field(blocker):
                return
            self._deal_forward_damage(
                target, self.power_of(blocker), _forward_label(blocker)
            )

        if atk_first and blk_first:
            self._deal_forward_damage(blocker, attack_damage(), attack_damage_source())
            blocker_hits()
        elif atk_first:
            self._deal_forward_damage(blocker, attack_damage(), attack_damage_source())
            if not self.is_broken(blocker):
                blocker_hits()
        elif blk_first:
            blocker_hits()
            if any(not self.is_broken(member) for member in members):
                self._deal_forward_damage(
                    blocker, attack_damage(), attack_damage_source()
                )
        else:
            self._deal_forward_damage(blocker, attack_damage(), attack_damage_source())
            blocker_hits()

        self._clear_combat()

    def _clear_combat(self) -> None:
        self.state.attacker = None
        self.state.blocker = None
        self.state.party = []
        self.state.step = None
        self.state.block_response_player = None
        self.state.block_response_passed = set()

    def _is_on_field(self, permanent: Permanent) -> bool:
        return any(
            any(candidate is permanent for candidate in self._all_permanents(player))
            for player in self.state.players
        )

    def _resolve_unblocked(self) -> None:
        defender = self.opponent()
        attacker = self.state.attacker
        party = [member for member in self.state.party if self._is_on_field(member)]
        if party:
            members = party
        elif attacker is not None and self._is_on_field(attacker):
            members = [attacker]
        else:
            self._clear_combat()
            return
        self.state.record(f"Unblocked attack on {defender.name}")
        # A party attack deals one point of damage, not one per member (CR 10.1.2).
        self._damage_player(1 - self.state.turn_player, 1, source=members[0])
        from .abilities import CardDamagedOpponent

        for member in members:
            if self._is_on_field(member):
                self.ability_resolver.collect(
                    self, CardDamagedOpponent(self.state.turn_player, member)
                )
                self.ability_resolver.resolve_all(self)
        self._clear_combat()

    def _damage_player(
        self,
        player_index: int,
        amount: int = 1,
        source: Permanent | None = None,
    ) -> None:
        player = self.state.players[player_index]
        burst_cards: list[Card] = []
        dealt = 0
        suppress_ex_burst = bool(
            source is not None
            and source.abilities_suppressed_turn != self.state.turn
            and self._script_flag(source, "suppress_ex_burst_damage")
        )
        for _ in range(amount):
            card = player.take_damage()
            if card is None:
                self._win(1 - player_index)
                return
            dealt += 1
            reaches_loss = player.damage >= self.rules.damage_to_lose
            if (
                card.ex_burst
                and not suppress_ex_burst
                and not (reaches_loss and not self.rules.ex_burst_on_lethal_damage)
            ):
                burst_cards.append(card)
            # CR 6.5.3 ends this damage resolution at the loss threshold.
            if reaches_loss:
                break
        # Place the whole damage batch first, then resolve its EX Bursts in
        # the order revealed. EX Bursts are optional and do not use the stack.
        for card in burst_cards:
            self._resolve_ex_burst(player_index, card)
        if dealt:
            from .abilities import PlayerReceivedDamage

            for _ in range(dealt):
                self.ability_resolver.collect(self, PlayerReceivedDamage(player_index))
                self.ability_resolver.resolve_all(self)
        self.state.record(f"{player.name} takes {dealt} damage ({player.damage})")
        if player.damage >= self.rules.damage_to_lose:
            self._win(1 - player_index)

    def _resolve_ex_burst(self, player_index: int, card: Card) -> bool:
        """Resolve an optional EX Burst immediately, outside the ability stack."""
        if not card.ex_burst or not self.ex_burst_selector(self, player_index, card):
            return False
        try:
            from .scripting import get_registry
        except ImportError:
            return False
        registry = get_registry()
        handler = (
            registry.handler(card.code, "play")
            if card.card_type == "Summon"
            else registry.handler(card.code, "ex_burst")
        )
        if handler is None:
            return False
        self.state.record(f"{card.code} EX Burst resolves")
        run_lua_effect(self, handler, player_index, card)
        return True

    def put_card_in_damage_zone(
        self, player_index: int, card: Card, *, by_damage: bool = False
    ) -> None:
        """Move a card to Damage Zone; only damage-caused placement checks EX.

        Effects that deal damage should pass ``by_damage=True``. A plain zone
        move must not produce an EX Burst.
        """
        self.put_cards_in_damage_zone(player_index, (card,), by_damage=by_damage)

    def put_cards_in_damage_zone(
        self,
        player_index: int,
        cards: Sequence[Card],
        *,
        by_damage: bool = False,
    ) -> None:
        """Place a batch in Damage Zone, then resolve eligible EX Bursts in order."""
        player = self.state.players[player_index]
        batch = tuple(cards)
        player.damage_zone.extend(batch)
        if by_damage:
            for card in batch:
                self._resolve_ex_burst(player_index, card)

    def _revert_end_of_turn_forwards(self, player: PlayerState) -> None:
        """Undo end-of-turn Forward conversions before end-phase cleanup."""
        for permanent in list(player.forwards):
            if not (
                permanent.temporary_forward and permanent.forward_expires_end_of_turn
            ):
                continue
            player.forwards.remove(permanent)
            permanent.temporary_forward = False
            permanent.power_bonus = 0
            permanent.forward_expires_end_of_turn = False
            restore_zone = permanent.forward_restore_zone
            permanent.forward_restore_zone = None
            if restore_zone is not None:
                restore_zone.append(permanent)

    def _apply_rule_processes(self) -> None:
        """Apply break checks and loss conditions before priority (12.3)."""
        if self.over:
            return

        for player in self.state.players:
            for permanent in list(self._all_permanents(player)):
                if (
                    self.is_broken(permanent)
                    and permanent.cannot_break_turn != self.state.turn
                ):
                    self._break(player, permanent)

        defeated = [
            index
            for index, player in enumerate(self.state.players)
            if player.damage >= self.rules.damage_to_lose
        ]
        if len(defeated) == 2:
            self.state.draw = True
            self.state.phase = Phase.END
            self.state.record("Both players are defeated; draw")
        elif defeated:
            self._win(1 - defeated[0])

    def _win(self, player_index: int) -> None:
        self.state.winner = player_index
        self.state.phase = Phase.END
        self.state.record(f"{self.state.players[player_index].name} wins")

    def _lose(self, player_index: int) -> None:
        self._win(1 - player_index)

    def play_out(self, agent, max_steps: int = 5000) -> int | None:
        """Play until the game ends; return the winning player index."""
        steps = 0
        while not self.over and steps < max_steps:
            actions = self.legal_actions()
            if not actions:
                break
            self.apply(agent.choose(self, actions))
            steps += 1
        return self.state.winner

    # ------------------------------------------------------------------
    # Debugging
    # ------------------------------------------------------------------
    def render(self) -> str:
        lines = []
        for index, player in enumerate(self.state.players):
            marker = "*" if index == self.state.turn_player else " "
            lines.append(
                f"{marker} {player.name}: hand={len(player.hand)} "
                f"deck={len(player.deck)} damage={player.damage} "
                f"forwards={len(player.forwards)} backups={len(player.backups)} "
                f"break={len(player.break_zone)}"
            )
        lines.append(
            f"  turn={self.state.turn} phase={self.state.phase.value}"
            + (f" step={self.state.step.value}" if self.state.step else "")
        )
        return "\n".join(lines)
