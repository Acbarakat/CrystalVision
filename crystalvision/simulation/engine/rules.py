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
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from .actions import Action, Attack, Block, EndTurn, Pass, Payment, PlayCard
from .abilities import (
    AbilityResolver,
    ActivateAbility,
    CardAttacked,
    CardEnteredField,
    PermanentRef,
    TargetSelector,
    NO_EXPIRY,
    activated_actions,
    has_keyword,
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
    @staticmethod
    def _declare_element(card: Card, needed: list[str]) -> str:
        if not card.elements:
            return "Colorless"
        for element in card.elements:
            if element in needed:
                return element
        return card.elements[0]

    def _cp_from_payment(
        self, player: PlayerState, payment: Payment, card: Card
    ) -> list[str]:
        needed = list(card.elements)
        cp: list[str] = []
        for index in payment.backups:
            element = self._declare_element(player.backups[index].card, needed)
            if element in needed:
                needed.remove(element)
            cp.append(element)
        for index in payment.discards:
            element = self._declare_element(player.hand[index], needed)
            if element in needed:
                needed.remove(element)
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

    def can_pay(
        self, card: Card, payment: Payment, hand_index: int | None = None
    ) -> bool:
        player = self.active_player()
        try:
            self._validate_payment(player, payment, hand_index)
        except IllegalAction:
            return False

        # no CP generated: only payable if the total cost is 0;
        # if the cost is reduced to zero, pay nothing (CR 11.2.2.1)
        if not payment.backups and not payment.discards:
            return card.cost == 0

        cp = self._cp_from_payment(player, payment, card)
        # exact total; a multi-element card needs one CP of every element,
        # so the minimum total is max(cost, number of elements) (CR 11.2.2.1)
        required_total = max(card.cost, len(card.elements))
        if len(cp) != required_total:
            return False

        if (
            required_total
            and self.rules.require_matching_element
            and card.elements
            and not set(card.elements) & LIGHT_DARK
            and not _is_light_or_dark(card)  # CR 11.2.2 / 11.2.1.1
        ):
            # element coverage uses the element on each generated CP token,
            # not the sources' full element lists; one CP satisfies exactly
            # one requirement (CR 11.2.2, 11.2.2.1). `cp` already reflects
            # the declared element chosen per source.
            if not all(element in cp for element in card.elements):
                return False
        return True

    def _pay(self, player: PlayerState, payment: Payment) -> None:
        for index in payment.backups:
            player.backups[index].dull = True

    def ability_payments(
        self,
        cp_cost: Sequence[str],
        excluded_backup: int | None = None,
        special_discard_code: str | None = None,
    ) -> list[Payment]:
        """Enumerate Backup-only CP payments for an activated ability."""
        player = self.active_player()
        available = [
            index
            for index, backup in enumerate(player.backups)
            if not backup.dull and index != excluded_backup
        ]
        if len(cp_cost) > len(available):
            return []

        payments = []
        for indices in itertools.permutations(available, len(cp_cost)):
            if all(
                required == "any" or required in player.backups[index].card.elements
                for required, index in zip(cp_cost, indices)
            ):
                if special_discard_code is not None:
                    for hand_index, card in enumerate(player.hand):
                        if card.code == special_discard_code:
                            payment = Payment(
                                backups=indices, special_discard=hand_index
                            )
                            if payment not in payments:
                                payments.append(payment)
                else:
                    payment = Payment(backups=indices)
                    if payment not in payments:
                        payments.append(payment)
        if not cp_cost:
            if special_discard_code is None:
                return [Payment()]
            return [
                Payment(special_discard=hand_index)
                for hand_index, card in enumerate(player.hand)
                if card.code == special_discard_code
            ]
        return payments

    def can_pay_ability(
        self,
        cp_cost: Sequence[str],
        payment: Payment,
        excluded_backup: int | None = None,
        special_discard_code: str | None = None,
    ) -> bool:
        if payment.discards or len(payment.backups) != len(cp_cost):
            return False
        if (payment.special_discard is None) != (special_discard_code is None):
            return False
        if len(set(payment.backups)) != len(payment.backups):
            return False
        player = self.active_player()
        for required, index in zip(cp_cost, payment.backups):
            if not 0 <= index < len(player.backups) or index == excluded_backup:
                return False
            backup = player.backups[index]
            if backup.dull:
                return False
            if required != "any" and required not in backup.card.elements:
                return False
        if special_discard_code is not None:
            index = payment.special_discard
            if index is None or not 0 <= index < len(player.hand):
                return False
            if player.hand[index].code != special_discard_code:
                return False
        return True

    def pay_ability(self, payment: Payment) -> None:
        """Pay Backup CP for an ability."""
        player = self.active_player()
        for index in payment.backups:
            player.backups[index].dull = True
        if payment.special_discard is not None:
            card = player.hand.pop(payment.special_discard)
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

    def canonical_payment(self, hand_index: int) -> Payment | None:
        """Find a legal payment, preferring no discards and matching Backups."""
        player = self.active_player()
        card = player.hand[hand_index]
        if card.cost == 0 and len(card.elements) <= 1:
            return Payment()

        # minimum total is max(cost, number of printed elements) (CR 11.2.2.1)
        required_total = max(card.cost, len(card.elements))

        active_backups = [
            index for index, backup in enumerate(player.backups) if not backup.dull
        ]
        active_backups.sort(
            key=lambda index: player.backups[index].card.element not in card.elements
        )
        discard_candidates = [
            index
            for index in range(len(player.hand))
            if index != hand_index and not set(player.hand[index].elements) & LIGHT_DARK
        ]

        max_discards = min(
            len(discard_candidates), required_total // self.rules.cp_per_discard
        )
        for discard_count in range(max_discards + 1):
            backup_count = required_total - discard_count * self.rules.cp_per_discard
            if backup_count < 0 or backup_count > len(active_backups):
                continue
            for backups in itertools.combinations(active_backups, backup_count):
                for discards in itertools.combinations(
                    discard_candidates, discard_count
                ):
                    payment = Payment(tuple(backups), tuple(discards))
                    if self.can_pay(card, payment, hand_index):
                        return payment
        return None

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
                payment = self.canonical_payment(index)
                if payment is not None:
                    actions.append(PlayCard(index, payment))
            if state.phase is Phase.MAIN_1:
                actions.extend(self._attack_actions())
            actions.extend(activated_actions(self))
            actions.append(EndTurn())
            return actions

        if state.phase is Phase.ATTACK and state.step is None:
            return [*self._attack_actions(), *activated_actions(self), Pass()]

        if state.step is Step.BLOCKER_DECLARATION:
            actions = [
                Block(index)
                for index, forward in enumerate(self.opponent().forwards)
                if not forward.dull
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
    def apply(self, action: GameAction) -> None:
        if self.over:
            raise IllegalAction("The game is over")

        if action not in self.legal_actions():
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
        card = player.hand[action.hand_index]
        if not self.can_pay(card, action.payment, action.hand_index):
            raise IllegalAction(f"Cannot pay for {card.code}")

        self._pay(player, action.payment)
        for index in sorted(
            {action.hand_index, *action.payment.discards}, reverse=True
        ):
            player.hand.pop(index)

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
        defender = self.opponent()
        blocker = defender.forwards[action.forward_index]
        if blocker.dull:
            raise IllegalAction("Blocker is dull")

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
