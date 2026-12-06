"""Basic 1v1 FFTCG rules engine.

Implements the core game loop from Comprehensive Rules v3.3: setup and
mulligan hook, turn phases, CP payment, playing characters, combat with
blockers, damage, field limits and the loss conditions.

Out of scope for this first version: Limit Break, party attacks, Warp/Priming,
and the priority/stack loop for Summon effects. Damage-revealed EX Bursts
resolve immediately; Summons played from hand still resolve without responses.
Brave, Haste, First Strike and Freeze affect the core loop.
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
    PermanentRef,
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
    ) -> None:
        if len(decks) != 2:
            raise ValueError("Exactly two decks are required")

        self.rules = rules or GameRules()
        self.ability_resolver = AbilityResolver(target_selector)
        self.ex_burst_selector = ex_burst_selector or (
            lambda _game, _player, _card: True
        )
        self.discard_selector = discard_selector or (lambda _game, _player, _hand: None)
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
            if "power greater than his" in clause and blocker.power > attacker.power:
                return False
            if "power greater than hers" in clause and blocker.power > attacker.power:
                return False
        for clause in self._text_clauses(blocker.card):
            if "cannot block a forward" not in clause:
                continue
            cost_limit = re.search(r"cost (\d+) or more", clause)
            if cost_limit and attacker.card.cost >= int(cost_limit.group(1)):
                return False
            if "power greater than his" in clause and attacker.power > blocker.power:
                return False
            if "power greater than hers" in clause and attacker.power > blocker.power:
                return False
        return True

    def _all_permanents(self, player: PlayerState) -> Iterable[Permanent]:
        yield from player.forwards
        yield from player.backups
        yield from player.monsters

    def _can_attack(self, permanent: Permanent) -> bool:
        if permanent.dull or permanent.attacked_turn == self.state.turn:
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
            if element not in player.backups[index].card.elements:
                raise IllegalAction(f"Backup {index} cannot produce {element} CP")
            cp.append(element)
        for index, element in zip(payment.discards, payment.discard_elements):
            if element not in player.hand[index].elements:
                raise IllegalAction(f"Discard {index} cannot produce {element} CP")
            cp.extend([element] * self.rules.cp_per_discard)
        return cp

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
            if element not in player.backups[index].card.elements:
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

    def _can_pay_spec(self, spec: PaymentSpec, payment: Payment) -> bool:
        player = self.active_player()
        try:
            self._validate_payment(player, payment, spec.excluded_hand)
        except IllegalAction:
            return False
        if (spec.special_discard_code is None) != (payment.special_discard is None):
            return False
        if payment.special_discard is not None:
            if player.hand[payment.special_discard].code != spec.special_discard_code:
                return False
        if spec.excluded_backup in payment.backups:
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

    def can_pay_action(self, action: Action, payment: Payment) -> bool:
        return self._can_pay_spec(self.payment_spec_for_action(action), payment)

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
        return PaymentSpec(required_total, requirements, excluded_hand=hand_index)

    def _pay(self, player: PlayerState, payment: Payment) -> None:
        for index in payment.backups:
            player.backups[index].dull = True

    def payment_options_for_spec(
        self,
        spec: PaymentSpec,
        *,
        include_extra_sources: bool = False,
        limit: int | None = None,
    ) -> list[Payment]:
        """Enumerate legal declared payments for agents and headless callers.

        Interactive callers can instead collect sources and spent CP separately,
        allowing deliberate over-generation. The default list keeps generated CP
        close to the exact cost to avoid noisy agent action spaces.
        """
        player = self.active_player()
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
                if card.code == spec.special_discard_code
                and index != spec.excluded_hand
            ]
            if spec.special_discard_code is not None
            else [None]
        )
        options: list[Payment] = []
        for backup_count in range(len(backups) + 1):
            for backup_indices in itertools.combinations(backups, backup_count):
                backup_elements_options = itertools.product(
                    *(player.backups[index].card.elements for index in backup_indices)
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
                                        payment = Payment(
                                            backups=backup_indices,
                                            discards=discard_indices,
                                            backup_elements=tuple(backup_elements),
                                            discard_elements=tuple(discard_elements),
                                            spent_cp=spent_cp,
                                            special_discard=special_discard,
                                        )
                                        if self._can_pay_spec(spec, payment):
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
                special_discard_code=source.card.code if special else None,
            )
        return PaymentSpec(0)

    def payment_options_for_action(self, action: Action) -> list[Payment]:
        return self.payment_options_for_spec(
            self.payment_spec_for_action(action), limit=256
        )

    def ability_payments(
        self,
        cp_cost: Sequence[str],
        excluded_backup: int | None = None,
        special_discard_code: str | None = None,
    ) -> list[Payment]:
        """Enumerate valid payments for a CP or same-name discard ability cost."""
        spec = PaymentSpec(
            len(cp_cost),
            tuple(cp_cost),
            excluded_backup=excluded_backup,
            special_discard_code=special_discard_code,
        )
        return self.payment_options_for_spec(spec, limit=256)

    def can_pay_ability(
        self,
        cp_cost: Sequence[str],
        payment: Payment,
        excluded_backup: int | None = None,
        special_discard_code: str | None = None,
    ) -> bool:
        return self._can_pay_spec(
            PaymentSpec(
                len(cp_cost),
                tuple(cp_cost),
                excluded_backup=excluded_backup,
                special_discard_code=special_discard_code,
            ),
            payment,
        )

    def pay_ability(self, payment: Payment) -> None:
        """Apply the already validated CP and non-CP ability costs."""
        player = self.active_player()
        for index in payment.backups:
            player.backups[index].dull = True
        indices = set(payment.discards)
        if payment.special_discard is not None:
            indices.add(payment.special_discard)
        for index in sorted(indices, reverse=True):
            card = player.hand.pop(index)
            player.break_zone.append(card)
            self.state.record(f"{card.code} is discarded to pay an ability cost")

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
                if self._duplicate_name_blocked(player, card):
                    continue
                spec = self.card_payment_spec(card, index)
                if self.payment_options_for_spec(spec, limit=1):
                    actions.append(PlayCard(index))
            if state.phase is Phase.MAIN_1:
                actions.extend(self._attack_actions())
            actions.extend(activated_actions(self))
            actions.append(EndTurn())
            return actions

        if state.phase is Phase.ATTACK and state.step is None:
            return [*self._attack_actions(), *activated_actions(self), Pass()]

        if state.step is Step.BLOCKER_DECLARATION:
            attacker = state.attacker
            if attacker is None:
                return [Pass()]
            actions = [
                Block(index)
                for index, forward in enumerate(self.opponent().forwards)
                if self._is_block_legal(attacker, forward)
            ]
            actions.append(Pass())
            return actions

        return []

    def _attack_actions(self) -> list[Attack]:
        return [
            Attack(index)
            for index, forward in enumerate(self.active_player().forwards)
            if forward.is_forward and self._can_attack(forward)
        ]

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
                if spec.required_total or spec.special_discard_code:
                    raise IllegalAction("Payment must be selected before activating")
        else:
            legal = action in legal_actions
        if not legal:
            raise IllegalAction(f"Illegal action: {action!r}")

        match action:
            case PlayCard():
                self._play_card(action)
            case Attack():
                self._declare_attack(action)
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
            dull=card.card_type == "Backup",
            entered_turn=self.state.turn,
        )
        if card.card_type == "Forward":
            player.forwards.append(permanent)
        elif card.card_type == "Backup":
            player.backups.append(permanent)
        elif card.card_type == "Monster":
            player.monsters.append(permanent)

        self._enforce_field_limits(player)
        if permanent in self._all_permanents(player):
            self.ability_resolver.collect(
                self, CardEnteredField(self.state.turn_player, permanent)
            )
            self.ability_resolver.resolve_all(self)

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

        if handler is not None:
            run_lua_effect(self, handler, self.state.turn_player, card)
        player.break_zone.append(card)

    def _declare_attack(self, action: Attack) -> None:
        player = self.active_player()
        forward = player.forwards[action.forward_index]

        forward.attacked_turn = self.state.turn
        if not has_keyword(forward, "Brave", self.state.turn, self):
            forward.dull = True
        self.state.attacker = forward
        self.state.step = Step.BLOCKER_DECLARATION
        self.state.phase = Phase.ATTACK
        self.state.record(f"{player.name} attacks with {forward.card.code}")
        self.ability_resolver.collect(
            self, CardAttacked(self.state.turn_player, forward)
        )
        self.ability_resolver.resolve_all(self)

    def _declare_block(self, action: Block) -> None:
        attacker = self.state.attacker
        if attacker is None:
            raise IllegalAction("There is no attacking Forward to block")
        defender = self.opponent()
        blocker = defender.forwards[action.forward_index]
        if not self._is_block_legal(attacker, blocker):
            raise IllegalAction("Forward is not a legal blocker")

        self.state.blocker = blocker
        self._resolve_combat()

    def _pass(self) -> None:
        state = self.state
        if state.step is Step.BLOCKER_DECLARATION:
            self._resolve_unblocked()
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
                permanent.abilities_used_turn = None
                permanent.temporary_keywords = {
                    keyword: expires
                    for keyword, expires in permanent.temporary_keywords.items()
                    if expires > state.turn or expires == NO_EXPIRY
                }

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
        state.record(f"Turn for {player.name}")

    # ------------------------------------------------------------------
    # Field limits
    # ------------------------------------------------------------------
    def _break(self, player: PlayerState, permanent: Permanent) -> None:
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

    def break_permanent(self, player: PlayerState, permanent: Permanent) -> None:
        """Break a field permanent (public helper for card scripts)."""
        self._break(player, permanent)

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
            permanent.card.name == card.name
            and permanent.card.card_type != "Summon"
            for permanent in self._all_permanents(player)
        )

    def _enforce_field_limits(self, player: PlayerState) -> None:
        if not self.rules.enforce_field_limits:
            return

        while len(player.backups) > self.rules.max_backups:
            self._break(player, player.backups[-1])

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
        ]
        if len(light_dark) > 1:
            for permanent in light_dark:
                self._break(player, permanent)

    # ------------------------------------------------------------------
    # Combat and damage
    # ------------------------------------------------------------------
    def _resolve_combat(self) -> None:
        attacker = self.state.attacker
        blocker = self.state.blocker
        assert attacker is not None and blocker is not None

        atk_first = has_keyword(attacker, "First Strike", self.state.turn, self)
        blk_first = has_keyword(blocker, "First Strike", self.state.turn, self)

        if atk_first and blk_first:
            attacker.damage += blocker.power
            blocker.damage += attacker.power
        elif atk_first:
            blocker.damage += attacker.power
            if not blocker.broken:
                attacker.damage += blocker.power
        elif blk_first:
            attacker.damage += blocker.power
            if not attacker.broken:
                blocker.damage += attacker.power
        else:
            attacker.damage += blocker.power
            blocker.damage += attacker.power

        self.state.attacker = None
        self.state.blocker = None
        self.state.step = None

    def _resolve_unblocked(self) -> None:
        defender = self.opponent()
        self.state.record(f"Unblocked attack on {defender.name}")
        self._damage_player(1 - self.state.turn_player, 1)
        self.state.attacker = None
        self.state.blocker = None
        self.state.step = None

    def _damage_player(self, player_index: int, amount: int = 1) -> None:
        player = self.state.players[player_index]
        burst_cards: list[Card] = []
        dealt = 0
        for _ in range(amount):
            card = player.take_damage()
            if card is None:
                self._win(1 - player_index)
                return
            dealt += 1
            reaches_loss = player.damage >= self.rules.damage_to_lose
            if card.ex_burst and not (
                reaches_loss and not self.rules.ex_burst_on_lethal_damage
            ):
                burst_cards.append(card)
            # CR 6.5.3 ends this damage resolution at the loss threshold.
            if reaches_loss:
                break
        # Place the whole damage batch first, then resolve its EX Bursts in
        # the order revealed. EX Bursts are optional and do not use the stack.
        for card in burst_cards:
            self._resolve_ex_burst(player_index, card)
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
                if permanent.broken:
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
